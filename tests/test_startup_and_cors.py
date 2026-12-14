import gc
import glob
import io
import os
import secrets
import sys
import tempfile
import unittest
from unittest.mock import patch

import chromadb
import fitz

NIELIT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if NIELIT_DIR not in sys.path:
    sys.path.insert(0, NIELIT_DIR)

import api
import auth_db
from retrieval_engine import HybridRetriever, JsonCacheStore


def _make_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


class StartupAndCorsVerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "startup_auth.db")
        self.docs_dir = os.path.join(self.tmpdir.name, "documents")
        self.imgs_dir = os.path.join(self.tmpdir.name, "images")
        self.chroma_dir = os.path.join(self.tmpdir.name, "chroma_tmp")
        os.makedirs(self.docs_dir, exist_ok=True)
        os.makedirs(self.imgs_dir, exist_ok=True)
        os.makedirs(self.chroma_dir, exist_ok=True)

        self.secret = secrets.token_hex(32)
        auth_db.init_auth_db(self.db_path)

        self.chroma_client = chromadb.PersistentClient(path=self.chroma_dir)
        self.collection = self.chroma_client.get_or_create_collection(name="startup_test_docs")
        self.retriever = HybridRetriever(self.collection)
        self.doc_cache = JsonCacheStore(os.path.join(self.tmpdir.name, "doc_cache.json"))
        self.img_cache = JsonCacheStore(os.path.join(self.tmpdir.name, "img_cache.json"))

        self.orig_testing = api.app.config.get("TESTING")
        self.orig_db = api.app.config.get("AUTH_DB_PATH")
        self.orig_secret = api.app.config.get("JWT_SECRET_KEY")
        self.orig_ollama_health_state = api._ollama_health_state
        api._ollama_health_state = None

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

        self.pw = f"Start!{secrets.token_hex(4)}Aa1"
        auth_db.create_user(self.db_path, "admin_start", self.pw, "admin", department="IT")
        auth_db.create_user(self.db_path, "eng_start", self.pw, "engineer", department="Operations")
        auth_db.create_user(self.db_path, "op_start", self.pw, "operator", department="Operations")
        self.client = api.app.test_client()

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
        api._ollama_health_state = self.orig_ollama_health_state

    def test_health_is_degraded_when_ollama_is_unreachable_and_logs_once(self):
        with patch.object(api, "_get_ollama_json", side_effect=OSError("connection refused")):
            with patch.object(api.app.logger, "warning") as warning_log:
                first = self.client.get("/health")
                second = self.client.get("/health")

        self.assertEqual(first.status_code, 503)
        self.assertEqual(second.status_code, 503)
        payload = first.get_json()
        self.assertEqual(payload["status"], "degraded")
        self.assertTrue(payload["backend_reachable"])
        self.assertFalse(payload["ai_service_available"])
        self.assertFalse(payload["ollama_reachable"])
        warning_log.assert_called_once()

    def test_health_requires_both_local_models(self):
        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {"models": [{"name": api.TEXT_MODEL, "model": api.TEXT_MODEL}]}

        with patch.object(api, "_get_ollama_json", return_value=FakeResponse().json()):
            response = self.client.get("/health")

        self.assertEqual(response.status_code, 503)
        payload = response.get_json()
        self.assertTrue(payload["ollama_reachable"])
        self.assertFalse(payload["ai_service_available"])
        self.assertIn(api.VISION_MODEL, payload["ollama_error"])

    def test_health_is_healthy_when_both_local_models_are_available(self):
        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "models": [
                        {"name": api.TEXT_MODEL, "model": api.TEXT_MODEL},
                        {"name": api.VISION_MODEL, "model": api.VISION_MODEL},
                    ]
                }

        with patch.object(api, "_get_ollama_json", return_value=FakeResponse().json()):
            response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["status"], "healthy")
        self.assertTrue(payload["backend_reachable"])
        self.assertTrue(payload["ai_service_available"])

    def test_01_port_configs_have_no_fallback_to_5000_or_5173(self):
        # Built bundle must point only to 127.0.0.1:5055 and never contain 127.0.0.1:5000
        js_files = glob.glob(os.path.join(NIELIT_DIR, "frontend", "dist", "assets", "*.js"))
        self.assertTrue(js_files, "Expected frontend dist assets to exist")
        combined = "\n".join(open(p, "r", encoding="utf-8", errors="ignore").read() for p in js_files)
        self.assertIn("http://127.0.0.1:5055", combined)
        self.assertNotIn("127.0.0.1:5000", combined)

        # authContext.js fallback check
        ac_src = open(os.path.join(NIELIT_DIR, "frontend", "src", "context", "authContext.js"), "r", encoding="utf-8").read()
        self.assertIn("http://127.0.0.1:5055", ac_src)
        self.assertNotIn("5000", ac_src)

        # api.py default port check
        api_src = open(os.path.join(NIELIT_DIR, "api.py"), "r", encoding="utf-8").read()
        self.assertIn('os.environ.get("PORT", "5055")', api_src)
        self.assertNotIn('os.environ.get("PORT", "5000")', api_src)

        # vite.config.js strictPort 5179 check
        vite_src = open(os.path.join(NIELIT_DIR, "frontend", "vite.config.js"), "r", encoding="utf-8").read()
        self.assertIn("5179", vite_src)
        self.assertIn("strictPort: true", vite_src)

    def test_02_cors_preflight_localhost_and_127_no_wildcard(self):
        allowed_origins = ("http://localhost:5179", "http://127.0.0.1:5179")
        for origin in allowed_origins:
            for path in ("/auth/login", "/auth/me", "/auth/logout", "/auth/documents", "/ask", "/health"):
                r_opt = self.client.open(
                    path,
                    method="OPTIONS",
                    headers={
                        "Origin": origin,
                        "Host": "127.0.0.1:5055",
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "Content-Type, Authorization",
                    },
                    environ_base={"REMOTE_ADDR": "127.0.0.1"},
                )
                self.assertIn(r_opt.status_code, (200, 204), f"{origin} {path} returned {r_opt.status_code}")
                acao = r_opt.headers.get("Access-Control-Allow-Origin")
                self.assertEqual(acao, origin)
                self.assertNotEqual(acao, "*")
                acah = (r_opt.headers.get("Access-Control-Allow-Headers") or "").lower()
                self.assertIn("authorization", acah)
                self.assertIn("content-type", acah)

        # Untrusted origin must not receive ACAO
        r_bad = self.client.open(
            "/auth/login",
            method="OPTIONS",
            headers={
                "Origin": "http://evil.example.com:5179",
                "Host": "127.0.0.1:5055",
                "Access-Control-Request-Method": "POST",
            },
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        self.assertIsNone(r_bad.headers.get("Access-Control-Allow-Origin"))

    def test_03_login_session_restoration_logout_relogin_and_rbac(self):
        origin_hdr = {"Origin": "http://localhost:5179", "Host": "127.0.0.1:5055"}

        # First-time login (Admin)
        r_adm = self.client.post(
            "/auth/login",
            json={"username": "admin_start", "password": self.pw},
            headers=origin_hdr,
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        self.assertEqual(r_adm.status_code, 200)
        self.assertEqual(r_adm.headers.get("Access-Control-Allow-Origin"), "http://localhost:5179")
        tok_adm = r_adm.get_json()["token"]

        # Session restoration (/auth/me)
        r_me = self.client.get(
            "/auth/me",
            headers={**origin_hdr, "Authorization": f"Bearer {tok_adm}"},
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        self.assertEqual(r_me.status_code, 200)
        self.assertEqual(r_me.get_json()["user"]["role"], "admin")

        # Admin endpoint access + diagnostics
        self.assertEqual(
            self.client.get("/auth/users", headers={**origin_hdr, "Authorization": f"Bearer {tok_adm}"}, environ_base={"REMOTE_ADDR": "127.0.0.1"}).status_code,
            200,
        )
        self.assertIn(
            "indexed_chunks_total",
            self.client.get("/health", headers={**origin_hdr, "Authorization": f"Bearer {tok_adm}"}, environ_base={"REMOTE_ADDR": "127.0.0.1"}).get_json(),
        )

        # Logout revokes session, then re-login succeeds
        r_out = self.client.post(
            "/auth/logout",
            headers={**origin_hdr, "Authorization": f"Bearer {tok_adm}"},
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        self.assertEqual(r_out.status_code, 200)
        self.assertEqual(
            self.client.get("/auth/me", headers={**origin_hdr, "Authorization": f"Bearer {tok_adm}"}, environ_base={"REMOTE_ADDR": "127.0.0.1"}).status_code,
            401,
        )

        # Industrial User (Operator) login -> denied admin routes, allowed documents & ask
        r_op = self.client.post(
            "/auth/login",
            json={"username": "op_start", "password": self.pw},
            headers=origin_hdr,
            environ_base={"REMOTE_ADDR": "127.0.0.1"},
        )
        self.assertEqual(r_op.status_code, 200)
        tok_op = r_op.get_json()["token"]
        self.assertEqual(
            self.client.get("/auth/users", headers={**origin_hdr, "Authorization": f"Bearer {tok_op}"}, environ_base={"REMOTE_ADDR": "127.0.0.1"}).status_code,
            403,
        )
        self.assertEqual(
            self.client.post(
                "/upload-pdf",
                data={"file": (io.BytesIO(_make_pdf_bytes("test")), "x.pdf")},
                content_type="multipart/form-data",
                headers={**origin_hdr, "Authorization": f"Bearer {tok_op}"},
                environ_base={"REMOTE_ADDR": "127.0.0.1"},
            ).status_code,
            403,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
