import gc
import io
import json
import os
import secrets
import sys
import tempfile
import unittest
from unittest.mock import patch

import chromadb
import fitz
from PIL import Image

NIELIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if NIELIT_DIR not in sys.path:
    sys.path.insert(0, NIELIT_DIR)

import api
import auth_db
import drawing_analyzer
from retrieval_engine import HybridRetriever, JsonCacheStore


def _make_pdf_bytes(pages_text):
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def _make_drawing_pdf_bytes():
    doc = fitz.open()
    page = doc.new_page(width=1000, height=700)
    page.draw_rect(fitz.Rect(80, 100, 700, 420), width=1)
    page.draw_line((80, 260), (700, 260), width=1)
    page.draw_circle((820, 250), 90, width=1)
    page.insert_text((100, 80), "Lathe sample component drawing with dimensions in millimeters", fontsize=14)
    page.insert_text((100, 470), "SECTION A-A   TITLE BLOCK   Stainless steel material", fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def _make_png_bytes(color=(30, 80, 120)):
    img = Image.new("RGB", (320, 240), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class DrawingAnalyzerGroundingTests(unittest.TestCase):
    def test_single_component_title_does_not_infer_machine_or_function(self):
        structured = drawing_analyzer.validate_and_enrich_structured(
            {
                "drawing_type": "2D CAD component drawing",
                "machine_name": "CNC Lathe",
                "manufacturing_machine": "CNC Lathe",
                "manufacturing_process": ["Lathe turning"],
                "component_function": "Turns material into a finished part",
                "component_name": "A, B, C",
                "visible_features": ["Stepped cylindrical body with two flanges and a central bore"],
            },
            "The part has a cylindrical profile.",
            "",
            {
                "summary_text": "Xometry lathe sample component drawing",
                "token_count": 5,
                "average_confidence": 90,
            },
            "cad_sheet",
            {},
        )

        self.assertTrue(structured["machine_name"].startswith("Not present in drawing"))
        self.assertEqual(structured["manufacturing_machine"], "Not present in drawing")
        self.assertEqual(structured["manufacturing_process"], [])
        self.assertEqual(structured["component_function"], "Not stated in drawing")
        self.assertEqual(structured["component_name"], "Requires additional visual inspection")
        self.assertEqual(
            structured["visible_features"],
            ["Stepped cylindrical body with two flanges and a central bore"],
        )

        unlabeled_name = drawing_analyzer.validate_and_enrich_structured(
            {"component_name": "Cylindrical Part"},
            "",
            "",
            {"summary_text": "Xometry lathe sample", "token_count": 3, "average_confidence": 90},
            "cad_sheet",
            {},
        )
        self.assertEqual(unlabeled_name["component_name"], "Requires additional visual inspection")

    def test_explicit_ocr_function_is_preserved(self):
        structured = drawing_analyzer.validate_and_enrich_structured(
            {"component_function": "Transfers power to wheel"},
            "",
            "",
            {
                "summary_text": "Purpose: transfers power to wheel",
                "token_count": 6,
                "average_confidence": 95,
            },
            "other",
            {},
        )

        self.assertEqual(structured["component_function"], "Transfers power to wheel")

    def test_numeric_visual_claims_need_ocr_support(self):
        structured = drawing_analyzer.validate_and_enrich_structured(
            {
                "dimensions": ["Ø30 mm", "Ø16.45°"],
                "visible_features": [
                    {"feature": "Two holes at positions Φ16.45° from each other", "position": "Circular face"},
                    {"feature": "Circular bore with a diameter of Ø30 mm", "position": "Circular face"},
                    {"feature": "Circular edges with radii R0.3", "position": "Section view"},
                    "Visible numerical dimensions with units, material, tolerances, surface finish, scale, and annotations: None readable",
                ],
            },
            "The circular bore is Ø30 mm and another feature may be Ø16.45.",
            "Magnified view confirms Ø30 mm and may show Ø16.45.",
            {
                "summary_text": "Diameter Ø30 mm",
                "token_count": 3,
                "average_confidence": 90,
            },
            "cad_sheet",
            {},
        )

        self.assertEqual(structured["dimensions"], ["Ø30 mm"])
        self.assertEqual(structured["visible_features"], ["holes", "Circular bore", "Circular edges"])

    def test_annotation_object_uses_only_readable_text(self):
        structured = drawing_analyzer.validate_and_enrich_structured(
            {
                "technical_annotations": [
                    {"text": "General tolerance DIN ISO 2768 - medium.", "type": "Not present in drawing"}
                ]
            },
            "",
            "",
            {
                "summary_text": "General tolerance DIN ISO 2768 medium",
                "token_count": 5,
                "average_confidence": 80,
            },
            "cad_sheet",
            {},
        )

        self.assertIn("General tolerance DIN ISO 2768 - medium", structured["technical_annotations"])

    def test_visual_answers_use_geometry_and_exclude_same_pdf_ocr_noise(self):
        evidence = [{
            "page": 1,
            "structured_analysis": {
                "drawing_type": "2D CAD component drawing",
                "machine_name": "Not present in drawing (single component drawing)",
                "component_name": "A, B, C",
                "visible_features": ["Stepped cylindrical body with two flanges and a central bore"],
                "supporting_evidence": [
                    "Diameter of hole: Ø30 mm",
                    "Tolerance: Not stated in drawing",
                ],
            },
        }]
        items = [
            {"document": "garbled OCR from drawing", "metadata": {"source": "drawing.pdf", "page": 1}},
            {"document": "The assembly is used to transfer power.", "metadata": {"source": "manual.pdf", "page": 3}},
        ]

        identity = api._format_visual_answer(
            "Which type of machine or component is shown?",
            evidence,
            items,
            drawing_source="drawing.pdf",
            display_name_map={"manual.pdf": "Maintenance manual"},
        )
        dimensions = api._format_visual_answer(
            "Which dimensions or specifications are readable?",
            evidence,
            items,
            drawing_source="drawing.pdf",
            display_name_map={"manual.pdf": "Maintenance manual"},
        )

        self.assertIn("Stepped cylindrical body", identity)
        self.assertNotIn("A, B, C", identity)
        self.assertNotIn("garbled OCR", identity)
        self.assertIn("Maintenance manual, p. 3", identity)
        self.assertIn("Ø30 mm", dimensions)
        self.assertNotIn("Not stated in drawing", dimensions)


class MultiDocApiIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "multidoc_auth.db")
        self.docs_dir = os.path.join(self.tmpdir.name, "documents")
        self.imgs_dir = os.path.join(self.tmpdir.name, "images")
        self.chroma_dir = os.path.join(self.tmpdir.name, "chroma_tmp")
        os.makedirs(self.docs_dir, exist_ok=True)
        os.makedirs(self.imgs_dir, exist_ok=True)
        os.makedirs(self.chroma_dir, exist_ok=True)

        self.secret = secrets.token_hex(32)
        auth_db.init_auth_db(self.db_path)

        self.chroma_client = chromadb.PersistentClient(path=self.chroma_dir)
        self.collection = self.chroma_client.get_or_create_collection(name="multidoc_test_collection")
        self.retriever = HybridRetriever(self.collection)
        self.doc_cache = JsonCacheStore(os.path.join(self.tmpdir.name, "doc_cache.json"))
        self.img_cache = JsonCacheStore(os.path.join(self.tmpdir.name, "img_cache.json"))

        self.orig_testing = api.app.config.get("TESTING")
        self.orig_db = api.app.config.get("AUTH_DB_PATH")
        self.orig_secret = api.app.config.get("JWT_SECRET_KEY")

        api.app.config["TESTING"] = True
        api.app.config["AUTH_DB_PATH"] = self.db_path
        api.app.config["JWT_SECRET_KEY"] = self.secret

        self.patcher = patch.multiple(
            api,
            DOCUMENTS_DIR=self.docs_dir,
            IMAGES_DIR=self.imgs_dir,
            collection=self.collection,
            retriever=self.retriever,
            doc_cache=self.doc_cache,
            image_cache=self.img_cache,
            summary_jobs={},
        )
        self.patcher.start()

        self.pw = f"TestPass!{secrets.token_hex(4)}Aa1"
        self.adm = auth_db.create_user(self.db_path, "adm_m", self.pw, "admin", department="Security")
        self.eng_mech = auth_db.create_user(self.db_path, "eng_mech", self.pw, "engineer", department="Mechanical")
        self.eng_elec = auth_db.create_user(self.db_path, "eng_elec", self.pw, "engineer", department="Electrical")
        self.op_mech = auth_db.create_user(self.db_path, "op_mech", self.pw, "operator", department="Mechanical")

        self.client = api.app.test_client()
        self.tok_adm = self._login("adm_m")
        self.tok_mech = self._login("eng_mech")
        self.tok_elec = self._login("eng_elec")
        self.tok_op = self._login("op_mech")

    def tearDown(self):
        self.patcher.stop()
        if self.chroma_client is not None:
            self.chroma_client.close()
        self.retriever = None
        self.collection = None
        self.chroma_client = None
        gc.collect()
        api.app.config["TESTING"] = self.orig_testing
        if self.orig_db is not None:
            api.app.config["AUTH_DB_PATH"] = self.orig_db
        if self.orig_secret is not None:
            api.app.config["JWT_SECRET_KEY"] = self.orig_secret
        else:
            api.app.config.pop("JWT_SECRET_KEY", None)
        self.tmpdir.cleanup()

    def _login(self, username):
        r = self.client.post(
            "/auth/login",
            json={"username": username, "password": self.pw},
            headers={"Host": "127.0.0.1:5000"},
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        self.assertEqual(r.status_code, 200)
        return r.get_json()["token"]

    def _hdr(self, token):
        return {"Authorization": f"Bearer {token}", "Host": "127.0.0.1:5000"}

    def _upload_pdf(self, token, filename, pages_text, visibility):
        r = self.client.post(
            "/upload-pdf",
            data={
                "file": (io.BytesIO(_make_pdf_bytes(pages_text)), filename),
                "visibility": visibility,
            },
            content_type="multipart/form-data",
            headers=self._hdr(token),
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        self.assertEqual(r.status_code, 200, r.get_json())
        return r.get_json()

    def test_01_company_wide_multi_doc_retrieval_acl_dedup_and_future_uploads(self):
        # Doc 1 (org): Refinery throughput on page 2
        d_org = self._upload_pdf(
            self.tok_adm,
            "refinery_overview.pdf",
            ["Cover page for MRPL facility overview.", "MRPL refinery processes 300,000 barrels per day at CDU-1."],
            "organization",
        )
        # Doc 2 (org, identical copy to verify deduplication without bypassing ACL)
        d_org_dup = self._upload_pdf(
            self.tok_mech,
            "refinery_overview_copy.pdf",
            ["Cover page for MRPL facility overview.", "MRPL refinery processes 300,000 barrels per day at CDU-1."],
            "organization",
        )
        # Doc 3 (department=Mechanical): Boiler safety pressure
        d_mech = self._upload_pdf(
            self.tok_mech,
            "boiler_mech_spec.pdf",
            ["Mechanical team boiler K-202 relief pressure limit is 45 kg/cm2g."],
            "department",
        )
        # Doc 4 (private=eng_elec): Restricted electrical secret that eng_mech, adm_m, op_mech MUST NEVER see
        d_priv_elec = self._upload_pdf(
            self.tok_elec,
            "secret_substation.pdf",
            ["PRIVATE-ZETA-999 CDU-1 boiler substation override code is 998877."],
            "private",
        )

        seen_prompts = []

        def _fake_chat(model, messages, options, response_format=None):
            if response_format == "json":
                return {
                    "message": {
                        "content": (
                            '{"drawing_title":"GEAR-01","drawing_type":"2D CAD","machine_name":"Lathe",'
                            '"manufacturing_machine":"CNC","component_name":"Gear","part_number":"G-1",'
                            '"drawing_number":"GEAR-01","material":"Steel","units":"mm","scale":"1:1",'
                            '"sheet_format":"A4","overall_dimensions":"50x50","dimensions":["Ø50 mm"],'
                            '"tolerances":[],"gdt":[],"surface_finish":"Ra 1.6","manufacturing_symbols":[],'
                            '"welding_symbols":"Not present in drawing","thread_specs":[],"hole_specs":[],'
                            '"section_views":[],"orthographic_views":["Front"],"manufacturing_process":[],'
                            '"technical_annotations":[],"title_block":{},"component_function":"Drive",'
                            '"supporting_evidence":["fixture"]}'
                        )
                    }
                }
            seen_prompts.append(messages[-1]["content"])
            return {"message": {"content": "MRPL CDU-1 capacity is 300,000 barrels per day [refinery_overview.pdf, p. 2] and boiler K-202 limit is 45 kg/cm2g [boiler_mech_spec.pdf, p. 1]."}}

        with patch.object(api, "_call_ollama_chat", side_effect=_fake_chat):
            # 1) Multi-doc question spans refinery_overview.pdf AND boiler_mech_spec.pdf for Mechanical operator
            r_op = self.client.post(
                "/ask",
                json={"question": "What is the MRPL CDU-1 barrels per day capacity and boiler K-202 relief pressure limit?"},
                headers=self._hdr(self.tok_op),
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
            )
            self.assertEqual(r_op.status_code, 200)
            body = r_op.get_json()
            self.assertEqual(body["search_scope"], "company_wide")
            returned_displays = {s["display_name"] for s in body["sources"]}
            returned_sources = {s["source"] for s in body["sources"]}
            self.assertIn("refinery_overview.pdf", {d if "refinery" in d else "" for d in returned_displays} | returned_displays)
            self.assertIn(d_mech["filename"], returned_sources)
            self.assertNotIn(d_priv_elec["filename"], returned_sources)
            # Duplicate identical chunk must not appear twice
            self.assertEqual(
                sum(1 for s in body["sources"] if "300,000 barrels" in s["text"]),
                1,
            )
            # Evidence passed to LLM uses friendly display_name + page
            self.assertIn("SOURCE:", seen_prompts[-1])
            self.assertNotIn("PRIVATE-ZETA-999", seen_prompts[-1])

            # Highlighted PDF page click-through works for cited page
            ref_page_item = [s for s in body["sources"] if "300,000 barrels" in s["text"]][0]
            with self.client.get(
                f"/pdf-page/{ref_page_item['source']}/{ref_page_item['page']}?chunk_id={ref_page_item['chunk_id']}",
                headers=self._hdr(self.tok_op),
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
            ) as r_pdf_page:
                self.assertEqual(r_pdf_page.status_code, 200)
                self.assertEqual(r_pdf_page.headers.get("X-Highlight"), "hit")

            # 2) Unauthorized isolation: Electrical engineer asking about boiler K-202 / Mechanical dept must not receive Mechanical doc
            r_elec = self.client.post(
                "/ask",
                json={"question": "What is the Mechanical boiler K-202 relief pressure limit and PRIVATE-ZETA-999?"},
                headers=self._hdr(self.tok_elec),
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
            )
            self.assertEqual(r_elec.status_code, 200)
            elec_sources = {s["source"] for s in r_elec.get_json()["sources"]}
            self.assertNotIn(d_mech["filename"], elec_sources)
            self.assertIn(d_priv_elec["filename"], elec_sources)

            # 3) Future uploaded document automatically searchable without restart/code changes
            d_future = self._upload_pdf(
                self.tok_adm,
                "future_flare_sop.pdf",
                ["Flare KO drum P-505 high-level trip setpoint is 85 percent."],
                "organization",
            )
            r_future = self.client.post(
                "/ask",
                json={"question": "What is the P-505 flare drum trip setpoint?"},
                headers=self._hdr(self.tok_op),
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
            )
            self.assertEqual(r_future.status_code, 200)
            future_body = r_future.get_json()
            self.assertTrue(any(s["source"] == d_future["filename"] and s["page"] == 1 for s in future_body["sources"]))

            # 4) Single-document mode still works explicitly
            r_single = self.client.post(
                "/ask",
                json={"question": "What is the P-505 flare drum trip setpoint?", "scope": "single", "source": d_future["filename"]},
                headers=self._hdr(self.tok_op),
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
            )
            self.assertEqual(r_single.status_code, 200)
            self.assertEqual(r_single.get_json()["search_scope"], "single_document")
            self.assertEqual(r_single.get_json()["source"], d_future["filename"])

            # 5) Preserved drawing analysis upload works
            r_draw = self.client.post(
                "/upload",
                data={"file": (io.BytesIO(_make_png_bytes()), "gear.png"), "visibility": "organization"},
                content_type="multipart/form-data",
                headers=self._hdr(self.tok_mech),
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
            )
            self.assertEqual(r_draw.status_code, 200)

        # Avoid unused warning on d_org / d_org_dup
        self.assertTrue(d_org["filename"] and d_org_dup["filename"])

    def test_02_streaming_ndjson_timings_and_off_topic_guard(self):
        self._upload_pdf(
            self.tok_adm,
            "pump_manual.pdf",
            ["Centrifugal pump P-101 maximum discharge pressure is 18.5 bar."],
            "organization",
        )

        # Off-topic query with high vector distance must clearly say not found without hitting Ollama
        with patch.object(api.retriever, "retrieve_multi", return_value=([], {
            "embedding_generation": 0.01,
            "vector_retrieval": 0.01,
            "bm25_retrieval": 0.001,
            "rrf_fusion": 0.0,
            "chromadb_retrieval": 0.021,
            "relevance_passed": False,
        })):
            r_none = self.client.post(
                "/ask",
                json={"question": "What is the weather in Tokyo tomorrow?"},
                headers=self._hdr(self.tok_op),
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
            )
            self.assertEqual(r_none.status_code, 200)
            none_data = r_none.get_json()
            self.assertEqual(none_data["retrieved_chunks"], 0)
            self.assertIn("not found", none_data["answer"].lower())

        # Streaming NDJSON response measures ttft_seconds and text_llm_inference separately
        def _fake_stream(model, messages, options):
            yield "Pump P-101 "
            yield "max pressure is 18.5 bar [pump_manual.pdf, p. 1]."

        with patch.object(api, "_stream_ollama_chat", side_effect=_fake_stream):
            r_stream = self.client.post(
                "/ask",
                json={"question": "What is the max pressure of pump P-101?", "stream": True},
                headers=self._hdr(self.tok_op),
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
            )
            self.assertEqual(r_stream.status_code, 200)
            lines = [json.loads(line) for line in r_stream.get_data(as_text=True).strip().splitlines() if line.strip()]
            types = [ev["type"] for ev in lines]
            self.assertEqual(types[0], "metadata")
            self.assertIn("token", types)
            self.assertEqual(types[-1], "done")
            done_ev = lines[-1]
            self.assertIn("18.5 bar", done_ev["answer"])
            self.assertIn("ttft_seconds", done_ev["timings_seconds"])
            self.assertIn("text_llm_inference", done_ev["timings_seconds"])

    def test_visual_pdf_question_runs_authorized_drawing_analysis_when_rag_misses(self):
        uploaded = self.client.post(
            "/upload-pdf",
            data={
                "file": (io.BytesIO(_make_drawing_pdf_bytes()), "engineering_drawing.pdf"),
                "visibility": "private",
            },
            content_type="multipart/form-data",
            headers=self._hdr(self.tok_mech),
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        self.assertEqual(uploaded.status_code, 200, uploaded.get_json())
        source = uploaded.get_json()["filename"]
        retrieval_timings = {
            "embedding_generation": 0.01,
            "vector_retrieval": 0.01,
            "bm25_retrieval": 0.01,
            "rrf_fusion": 0.0,
            "chromadb_retrieval": 0.03,
            "relevance_passed": False,
        }
        analysis = {
            "analysis": "2D CAD component drawing. Machine name and purpose are not stated. "
            "Side, end, and section views are visible. OCR title-block label: SECTION A-A.",
            "structured_analysis": {
                "drawing_type": "2D CAD component drawing",
                "machine_name": "Not present in drawing (single machined component drawing)",
                "component_name": "Requires additional visual inspection",
                "component_function": "Not stated in drawing",
                "orthographic_views": ["Side view", "End view"],
                "section_views": ["Section A-A"],
                "dimensions": ["25 mm"],
                "units": "mm",
            },
            "layout_kind": "cad_sheet",
            "timings": {"vision_inference": 1.2, "ocr_processing": 0.2},
        }

        with patch.object(api.retriever, "retrieve_multi", return_value=([], retrieval_timings)):
            with patch.object(api, "analyze_engineering_drawing", return_value=analysis) as drawing_analyzer:
                with patch.object(api, "_call_ollama_chat") as final_model:
                    response = self.client.post(
                        "/ask",
                        json={
                            "question": "Which type of machine or component is shown in this drawing?",
                            "scope": "all",
                        },
                        headers=self._hdr(self.tok_mech),
                        environ_base={"REMOTE_ADDR": "127.0.0.1"},
                    )

        self.assertEqual(response.status_code, 200, response.get_json())
        payload = response.get_json()
        self.assertTrue(payload["visual_analysis"])
        self.assertEqual(payload["pipeline_mode"], "direct_hybrid_rag_visual")
        self.assertEqual(payload["retrieved_chunks"], 0)
        self.assertEqual(payload["visual_analysis_pages"], [1])
        self.assertEqual(payload["source"], source)
        self.assertEqual(payload["sources"][0]["evidence_type"], "drawing_analysis")
        self.assertIn("depicts a component, not a complete machine", payload["answer"])
        drawing_analyzer.assert_called_once()
        self.assertEqual(drawing_analyzer.call_args.kwargs["vision_model"], api.VISION_MODEL)
        self.assertEqual(drawing_analyzer.call_args.kwargs["text_model"], api.TEXT_MODEL)
        final_model.assert_not_called()

        visual_questions = (
            ("What is its purpose?", "does not explicitly state"),
            ("What important components are visible?", "Side view, End view, Section A-A"),
            ("Which dimensions or specifications are readable?", "25 mm"),
        )
        for question, expected_answer in visual_questions:
            is_streaming = "components" in question.lower()
            answer_response = self.client.post(
                "/ask",
                json={"question": question, "scope": "all", "stream": is_streaming},
                headers=self._hdr(self.tok_mech),
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
            )
            self.assertEqual(answer_response.status_code, 200, answer_response.get_json())
            if is_streaming:
                events = [
                    json.loads(line)
                    for line in answer_response.get_data(as_text=True).splitlines()
                    if line.strip()
                ]
                self.assertEqual(events[0]["type"], "metadata")
                self.assertIn("token", [event["type"] for event in events])
                answer = events[-1]["answer"]
            else:
                answer = answer_response.get_json()["answer"]
            self.assertIn(expected_answer, answer)
        drawing_analyzer.assert_called_once()

        with patch.object(api, "analyze_engineering_drawing") as denied_analyzer:
            denied = self.client.post(
                "/ask",
                json={"question": "What dimensions are visible?", "scope": "single", "source": source},
                headers=self._hdr(self.tok_elec),
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
            )
        self.assertEqual(denied.status_code, 403)
        denied_analyzer.assert_not_called()

    def test_normal_text_pdf_question_keeps_rag_without_drawing_analysis(self):
        uploaded = self._upload_pdf(
            self.tok_adm,
            "validity_terms.pdf",
            ["The proposal validity period is 90 days from the submission deadline."],
            "organization",
        )
        source = uploaded["filename"]
        item = {
            "id": "validity_chunk",
            "document": "The proposal validity period is 90 days from the submission deadline.",
            "metadata": {"source": source, "page": 1, "document_type": "pdf"},
            "score": 1.0,
        }
        retrieval_timings = {
            "embedding_generation": 0.01,
            "vector_retrieval": 0.01,
            "bm25_retrieval": 0.01,
            "rrf_fusion": 0.0,
            "chromadb_retrieval": 0.03,
            "relevance_passed": True,
        }
        with patch.object(api.retriever, "retrieve_multi", return_value=([item], retrieval_timings)):
            with patch.object(api, "analyze_engineering_drawing") as drawing_analyzer:
                with patch.object(
                    api,
                    "_call_ollama_chat",
                    return_value={"message": {"content": "The validity period is 90 days [validity_terms.pdf, p. 1]."}},
                ):
                    response = self.client.post(
                        "/ask",
                        json={"question": "What is the proposal validity period?"},
                        headers=self._hdr(self.tok_op),
                        environ_base={"REMOTE_ADDR": "127.0.0.1"},
                    )

        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertFalse(response.get_json()["visual_analysis"])
        self.assertEqual(response.get_json()["pipeline_mode"], "direct_hybrid_rag")
        self.assertEqual(response.get_json()["retrieved_chunks"], 1)
        drawing_analyzer.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
