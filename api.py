import asyncio
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import chromadb
import fitz
import httpx
import ollama
import pytesseract
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.ollama import OllamaChatCompletionClient
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image, ImageOps

from drawing_analyzer import ANALYZER_VERSION, analyze_engineering_drawing
from retrieval_engine import HybridRetriever, JsonCacheStore, compute_file_sha256

# --------------------------------------------------
# Configuration & Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENTS_DIR = os.path.join(BASE_DIR, "documents")
IMAGES_DIR = os.path.join(BASE_DIR, "images")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
ACTIVE_DOCUMENT_FILE = os.path.join(BASE_DIR, "active_document.json")
DOC_CACHE_FILE = os.path.join(BASE_DIR, "document_cache.json")
IMAGE_CACHE_FILE = os.path.join(BASE_DIR, "image_analysis_cache.json")

os.makedirs(DOCUMENTS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

app = Flask(__name__)
CORS(app, expose_headers=["X-Highlight", "X-Pdf-Page"])

# Keep existing ChromaDB collection and default 384-dim ONNX embedding function intact.
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = chroma_client.get_or_create_collection(name="industrial_documents")
retriever = HybridRetriever(collection)

doc_cache = JsonCacheStore(DOC_CACHE_FILE)
image_cache = JsonCacheStore(IMAGE_CACHE_FILE)

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_TIMEOUT_SECONDS = float(os.environ.get("OLLAMA_TIMEOUT_SECONDS", "300"))
TEXT_MODEL = "qwen2.5:3b"
VISION_MODEL = "qwen2.5vl:3b"
MODEL_KEEP_ALIVE = "15m"
VISION_PROMPT_VERSION = ANALYZER_VERSION
CHUNK_VERSION = "v2_1000_150"
MAX_DRAWING_DIMENSION = 1120  # 40 * 28px patches for Qwen2.5-VL; bounds CPU visual tokens.

ollama_client = ollama.Client(host=OLLAMA_HOST, timeout=OLLAMA_TIMEOUT_SECONDS)

# On-demand summary cache/executor (no longer blocks CPU automatically on PDF upload).
summary_executor = ThreadPoolExecutor(max_workers=1)
summary_jobs = {}
state_lock = threading.Lock()

current_document = None
if os.path.exists(ACTIVE_DOCUMENT_FILE):
    try:
        with open(ACTIVE_DOCUMENT_FILE, "r", encoding="utf-8") as f:
            current_document = json.load(f).get("filename")
    except (OSError, json.JSONDecodeError):
        current_document = None


class OllamaServiceError(RuntimeError):
    """Raised when local Ollama inference or connectivity fails."""

    def __init__(self, message: str, status_code: int = 503):
        super().__init__(message)
        self.status_code = status_code


def set_active_document(filename: str) -> None:
    global current_document
    with state_lock:
        current_document = filename
        temp_path = ACTIVE_DOCUMENT_FILE + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump({"filename": filename}, f)
        os.replace(temp_path, ACTIVE_DOCUMENT_FILE)


def delete_existing_source(source: str) -> None:
    """Remove old chunks for this exact source before re-indexing it."""
    try:
        collection.delete(where={"source": source})
        retriever.invalidate_source(source)
    except Exception:
        app.logger.exception("Could not remove previous source chunks for %s", source)
        raise


def log_stage_timings(pipeline_name: str, timings: dict) -> None:
    parts = [f"{k}={v:.3f}s" for k, v in timings.items()]
    app.logger.info("%s timings | %s", pipeline_name, " | ".join(parts))


# --------------------------------------------------
# Chunking, PDF extraction, and parallel OCR
# --------------------------------------------------

def _find_split_point(text: str, start: int, target_end: int) -> int:
    """Prefer paragraph, newline, or sentence boundaries near target_end."""
    if target_end >= len(text):
        return len(text)
    min_cut = start + int((target_end - start) * 0.6)
    window = text[min_cut:target_end]
    for sep in ("\n\n", "\n", ". ", "; ", " "):
        idx = window.rfind(sep)
        if idx != -1:
            return min_cut + idx + len(sep)
    return target_end


def split_text_into_chunks(
    text: str,
    source: str,
    document_type: str,
    page_number=None,
    chunk_size: int = 1000,
    overlap: int = 150,
):
    chunks, metadatas, ids = [], [], []
    clean_text = re.sub(r"[ \t]+\n", "\n", text).strip()
    start = 0
    chunk_number = 0
    text_len = len(clean_text)

    while start < text_len:
        target_end = min(text_len, start + chunk_size)
        end = _find_split_point(clean_text, start, target_end)
        if end <= start:
            end = target_end
        chunk = clean_text[start:end].strip()
        if chunk:
            metadata = {
                "source": source,
                "document_type": document_type,
                "chunk": chunk_number,
            }
            if page_number is not None:
                metadata["page"] = int(page_number)
            chunks.append(chunk)
            metadatas.append(metadata)
            if page_number is None:
                ids.append(f"{source}_chunk_{chunk_number}")
            else:
                ids.append(f"{source}_page_{page_number}_chunk_{chunk_number}")
            chunk_number += 1

        if end >= text_len:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start

    return chunks, metadatas, ids


def _ocr_pil_image(image: Image.Image) -> str:
    gray = ImageOps.grayscale(image)
    enhanced = ImageOps.autocontrast(gray, cutoff=1)
    return pytesseract.image_to_string(enhanced, lang="eng").strip()


def extract_text_from_pdf(pdf_path: str):
    """Extract native PDF text first; run parallel OCR only on scanned/low-text pages."""
    native_start = time.perf_counter()
    page_texts = {}
    ocr_jobs = []

    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if len(text) >= 30:
                page_texts[page_number] = text
            else:
                # Render pixmap on main thread (PyMuPDF Page objects are not thread-safe).
                scale = 2.0 if page.rect.width < 500 else 1.75
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                ocr_jobs.append((page_number, img))
    pdf_extraction_time = time.perf_counter() - native_start

    ocr_start = time.perf_counter()
    if ocr_jobs:
        workers = min(len(ocr_jobs), max(1, min(4, os.cpu_count() or 2)))
        if workers == 1:
            page_num, img = ocr_jobs[0]
            ocr_text = _ocr_pil_image(img)
            if ocr_text:
                page_texts[page_num] = ocr_text
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    (page_num, pool.submit(_ocr_pil_image, img))
                    for page_num, img in ocr_jobs
                ]
                for page_num, fut in futures:
                    ocr_text = fut.result()
                    if ocr_text:
                        page_texts[page_num] = ocr_text
    ocr_time = (time.perf_counter() - ocr_start) if ocr_jobs else 0.0

    pages = [
        {"page": page_num, "text": page_texts[page_num]}
        for page_num in sorted(page_texts.keys())
        if page_texts[page_num]
    ]
    return pages, pdf_extraction_time, ocr_time, len(ocr_jobs)


def make_pdf_chunks(pages, source: str):
    all_chunks, all_metadatas, all_ids = [], [], []
    for page_data in pages:
        chunks, metadatas, ids = split_text_into_chunks(
            page_data["text"], source, "pdf", page_number=page_data["page"]
        )
        all_chunks.extend(chunks)
        all_metadatas.extend(metadatas)
        all_ids.extend(ids)
    return all_chunks, all_metadatas, all_ids


def build_extractive_summary(pages_or_text, filename: str) -> str:
    """Instant offline structural summary requiring zero LLM CPU time."""
    if isinstance(pages_or_text, list):
        snippet = "\n".join(p["text"][:350].strip() for p in pages_or_text[:3])
        return (
            f"Indexed '{filename}' ({len(pages_or_text)} pages). "
            f"Opening preview:\n{snippet[:900]}"
        )
    return f"Indexed '{filename}'. Preview:\n{str(pages_or_text)[:900]}"


def _optional_int(value):
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _chunk_sort_key(item):
    return (
        item.get("page") is None,
        item.get("page") if item.get("page") is not None else 0,
        item.get("chunk") if item.get("chunk") is not None else 0,
        item.get("chunk_id") or "",
    )


def _public_chunk(doc_id, document, metadata, fallback_source):
    metadata = metadata or {}
    return {
        "chunk_id": doc_id or "",
        "source": metadata.get("source") or fallback_source,
        "page": _optional_int(metadata.get("page")),
        "chunk": _optional_int(metadata.get("chunk")),
        "document_type": metadata.get("document_type") or "",
        "text": document or "",
    }


def chunks_from_batch(chunks, metadatas, ids, source):
    items = [
        _public_chunk(doc_id, document, metadata, source)
        for document, metadata, doc_id in zip(chunks, metadatas, ids)
    ]
    items.sort(key=_chunk_sort_key)
    return items


def load_indexed_chunks(source: str):
    """Read chunks already stored for one file. Does not embed or write."""
    try:
        stored = collection.get(
            where={"source": source},
            include=["documents", "metadatas"],
        )
    except Exception:
        app.logger.exception("Could not read indexed chunks for %s", source)
        return []

    ids = stored.get("ids") or []
    documents = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []
    items = [
        _public_chunk(
            doc_id,
            documents[index] if index < len(documents) else "",
            metadatas[index] if index < len(metadatas) else {},
            source,
        )
        for index, doc_id in enumerate(ids)
    ]
    items.sort(key=_chunk_sort_key)
    return items


def page_texts_from_upload(pages):
    """Use text already extracted during this upload. Does not run OCR again."""
    results = []
    for page_data in pages or []:
        text = (page_data.get("text") or "").strip()
        if not text:
            continue
        results.append({
            "page": int(page_data["page"]),
            "text": text,
            "text_origin": "extracted_text",
        })
    return results


def read_pdf_page_texts(pdf_path: str, indexed_chunks):
    """Native PDF text when present. Scanned pages reuse indexed chunk text. No OCR."""
    grouped = {}
    for item in indexed_chunks or []:
        page = item.get("page")
        text = (item.get("text") or "").strip()
        if page is None or not text:
            continue
        grouped.setdefault(page, []).append(text)

    def from_index():
        return [
            {
                "page": page,
                "text": "\n\n".join(grouped[page]),
                "text_origin": "indexed_chunks",
            }
            for page in sorted(grouped)
        ]

    if not pdf_path or not os.path.exists(pdf_path):
        return from_index()

    page_texts = []
    try:
        with fitz.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                native = page.get_text("text").strip()
                if len(native) >= 30:
                    page_texts.append({
                        "page": page_number,
                        "text": native,
                        "text_origin": "pdf_text_layer",
                    })
                    continue
                recovered = "\n\n".join(grouped.get(page_number, []))
                if recovered:
                    page_texts.append({
                        "page": page_number,
                        "text": recovered,
                        "text_origin": "indexed_chunks",
                    })
                elif native:
                    page_texts.append({
                        "page": page_number,
                        "text": native,
                        "text_origin": "pdf_text_layer",
                    })
    except Exception:
        app.logger.exception("Could not read PDF text layer for display: %s", pdf_path)
        return from_index()
    return page_texts


def sources_from_items(items, fallback_source):
    sources = []
    for item in items or []:
        public = _public_chunk(
            item.get("id"),
            item.get("document"),
            item.get("metadata"),
            fallback_source,
        )
        public["score"] = item.get("score")
        sources.append(public)
    return sources


def _highlight_needles(text: str):
    needles = []
    for raw in re.split(r"[\r\n]+", text or ""):
        line = " ".join(raw.split())
        if len(line) >= 24:
            needles.append(line[:160])
        if len(needles) >= 5:
            break
    if not needles:
        compact = " ".join((text or "").split())
        if len(compact) >= 24:
            needles.append(compact[:160])
    unique = []
    for needle in needles:
        if needle not in unique:
            unique.append(needle)
    return unique


def highlight_chunk_on_page(page, text: str) -> bool:
    """Best-effort highlight on a PDF text layer. Leaves the file unchanged."""
    matched = False
    for needle in _highlight_needles(text):
        try:
            rects = page.search_for(needle)
        except Exception:
            rects = []
        if not rects and len(needle) > 70:
            try:
                rects = page.search_for(needle[:70])
            except Exception:
                rects = []
        for rect in rects[:6]:
            try:
                annot = page.add_highlight_annot(rect)
                if annot is not None:
                    annot.update()
                matched = True
            except Exception:
                try:
                    page.draw_rect(rect, color=(0.85, 0.62, 0.05), width=1.2)
                    matched = True
                except Exception:
                    app.logger.exception("Could not draw a highlight rectangle")
    return matched


# --------------------------------------------------
# Local Ollama Helpers & Error Handling
# --------------------------------------------------

def _call_ollama_chat(model: str, messages: list, options: dict, response_format=None):
    try:
        kwargs = {
            "model": model,
            "keep_alive": MODEL_KEEP_ALIVE,
            "messages": messages,
            "options": options,
        }
        if response_format is not None:
            kwargs["format"] = response_format
        return ollama_client.chat(**kwargs)
    except httpx.TimeoutException as exc:
        app.logger.error("Ollama request timed out for model %s: %s", model, exc)
        raise OllamaServiceError(
            f"Local model '{model}' timed out after {OLLAMA_TIMEOUT_SECONDS:.0f}s.",
            status_code=504,
        ) from exc
    except (httpx.ConnectError, ConnectionError, OSError) as exc:
        app.logger.error("Cannot reach local Ollama service at %s: %s", OLLAMA_HOST, exc)
        raise OllamaServiceError(
            f"Cannot connect to local Ollama service at {OLLAMA_HOST}. Ensure 'ollama serve' is running.",
            status_code=503,
        ) from exc
    except ollama.ResponseError as exc:
        app.logger.error("Ollama returned error for model %s: %s", model, exc)
        raise OllamaServiceError(
            f"Local model '{model}' failed to process this request: {exc}",
            status_code=502,
        ) from exc


def summarize_document(text: str) -> str:
    response = _call_ollama_chat(
        model=TEXT_MODEL,
        messages=[{
            "role": "user",
            "content": (
                "Summarize this industrial document concisely. State its purpose, "
                "key equipment/processes, and critical specifications using only the text.\n\n"
                + text[:4500]
            ),
        }],
        options={"temperature": 0.1, "num_predict": 240, "num_ctx": 2048, "repeat_penalty": 1.1},
    )
    return response["message"]["content"].strip()


def run_summary_job(filename: str, text: str) -> None:
    try:
        summary = summarize_document(text)
        summary_jobs[filename] = {"status": "completed", "summary": summary}
    except Exception as exc:
        app.logger.exception("On-demand summary failed for %s", filename)
        summary_jobs[filename] = {"status": "failed", "summary": str(exc)}


def answer_question(question: str, context: str) -> str:
    prompt = (
        "Answer the user's question using ONLY the supplied industrial document context.\n"
        "Be precise and concise. Do not invent facts.\n"
        "Cite a page number only when that page appears as 'Page: N' in the document context. "
        "Do not invent page numbers.\n"
        "If the answer is not in the context, reply: "
        "\"I could not find this information in the uploaded document.\"\n\n"
        f"DOCUMENT CONTEXT:\n{context}\n\n"
        f"USER QUESTION:\n{question}"
    )
    response = _call_ollama_chat(
        model=TEXT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": 0.1,
            "num_predict": 320,
            "num_ctx": 2048,
            "repeat_penalty": 1.1,
            "repeat_last_n": 64,
        },
    )
    return response["message"]["content"].strip()


def should_use_multi_agent(question: str, requested_mode: str) -> bool:
    mode = (requested_mode or "auto").strip().lower()
    if mode in ("agent", "multi_agent", "autogen"):
        return True
    if mode in ("fast", "direct", "single"):
        return False
    # Auto mode: escalate only genuinely multi-step / comparative / troubleshooting questions.
    q_lower = question.lower()
    complex_markers = (
        "step-by-step",
        "step by step",
        "troubleshoot",
        "root cause",
        "compare ",
        "comparison",
        "analyze and recommend",
        "summarize all",
    )
    return len(question) > 180 or any(marker in q_lower for marker in complex_markers)


async def _run_autogen_qa_async(question: str, context: str) -> str:
    model_client = OllamaChatCompletionClient(
        model=TEXT_MODEL,
        host=OLLAMA_HOST,
        timeout=OLLAMA_TIMEOUT_SECONDS,
        options={
            "temperature": 0.1,
            "num_predict": 280,
            "num_ctx": 2048,
            "repeat_penalty": 1.1,
            "repeat_last_n": 64,
        },
    )
    try:
        analyst = AssistantAgent(
            name="technical_analyst",
            model_client=model_client,
            system_message=(
                "You are an industrial technical analyst. Extract exact facts, numbers, "
                "and safety steps from the provided document context only. "
                "Mention a page number only when the context labels that page. Do not invent information."
            ),
        )
        finalizer = AssistantAgent(
            name="finalizer",
            model_client=model_client,
            system_message=(
                "You are the final industrial response synthesizer. Using ONLY the analyst's "
                "findings and the supplied context, give a clear, accurate, concise answer. "
                "Cite a page only when the context contains that page label. Do not invent page numbers. "
                "If missing, say: I could not find this information in the uploaded document."
            ),
        )
        team = RoundRobinGroupChat(
            [analyst, finalizer],
            termination_condition=MaxMessageTermination(3),
        )
        task = (
            f"DOCUMENT CONTEXT:\n{context}\n\n"
            f"USER QUESTION:\n{question}\n\n"
            "Answer accurately using ONLY the context."
        )
        result = await team.run(task=task)
        return result.messages[-1].content.strip()
    finally:
        await model_client.close()


def answer_question_with_autogen(question: str, context: str) -> str:
    try:
        return asyncio.run(_run_autogen_qa_async(question, context))
    except OllamaServiceError:
        raise
    except (httpx.TimeoutException,) as exc:
        raise OllamaServiceError(f"AutoGen local inference timed out: {exc}", status_code=504) from exc
    except (httpx.ConnectError, ConnectionError, OSError) as exc:
        raise OllamaServiceError(
            f"AutoGen cannot connect to local Ollama at {OLLAMA_HOST}: {exc}",
            status_code=503,
        ) from exc
    except Exception as exc:
        app.logger.exception("AutoGen execution failed")
        raise OllamaServiceError(f"AutoGen agent execution failed: {exc}", status_code=502) from exc


def analyze_drawing(image_path: str) -> str:
    prompt = (
        "Analyze this industrial engineering drawing carefully and concisely. "
        "Do NOT repeat any line or dimension. Extract:\n"
        "1. Drawing Title Block\n"
        "2. Component / Part Names\n"
        "3. Machine or Manufacturing Process\n"
        "4. Material Specifications\n"
        "5. Visible Dimensions with Units (list each unique feature once)\n"
        "6. Technical Labels, Tolerances & Annotations\n"
        "7. Views / Holes & Other Details\n"
        "Write 'Unclear' for unreadable items. Separate visible facts from unclear values."
    )
    response = _call_ollama_chat(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": prompt,
            "images": [image_path],
        }],
        options={
            "temperature": 0.1,
            "num_predict": 380,
            "num_ctx": 2048,
            "repeat_penalty": 1.15,
            "repeat_last_n": 64,
        },
    )
    return response["message"]["content"].strip()


# --------------------------------------------------
# PDF Upload and Indexing
# --------------------------------------------------

@app.route("/upload-pdf", methods=["POST"])
def upload_pdf():
    total_start = time.perf_counter()
    if "file" not in request.files:
        return jsonify({"error": "No PDF uploaded"}), 400

    uploaded = request.files["file"]
    if not uploaded.filename or not uploaded.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Please select a valid PDF file."}), 400

    filename = os.path.basename(uploaded.filename)
    pdf_path = os.path.join(DOCUMENTS_DIR, filename)

    try:
        upload_start = time.perf_counter()
        uploaded.save(pdf_path)
        file_sha = compute_file_sha256(pdf_path)
        upload_time = time.perf_counter() - upload_start

        # Check cache: avoid re-extracting, OCRing, and re-embedding unchanged PDFs.
        cached = doc_cache.get(filename)
        existing_count = 0
        if cached and cached.get("sha256") == file_sha and cached.get("chunk_version") == CHUNK_VERSION:
            existing = collection.get(where={"source": filename}, include=[])
            existing_count = len(existing.get("ids") or [])

        if existing_count > 0:
            set_active_document(filename)
            retriever._ensure_source_index(filename)
            summary_text = cached.get("extractive_summary", f"Cached index reused for {filename}.")
            summary_jobs[filename] = {"status": "completed", "summary": summary_text}
            indexed_chunks = load_indexed_chunks(filename)
            page_texts = read_pdf_page_texts(pdf_path, indexed_chunks)
            total_time = time.perf_counter() - total_start
            timings = {
                "file_upload": round(upload_time, 3),
                "pdf_extraction": 0.0,
                "ocr_processing": 0.0,
                "embedding_generation": 0.0,
                "chromadb_insertion": 0.0,
                "total_processing_time": round(total_time, 3),
            }
            log_stage_timings(f"PDF_CACHE_HIT[{filename}]", timings)
            return jsonify({
                "message": "PDF unchanged; reused existing indexed embeddings",
                "filename": filename,
                "pages": cached.get("pages", 0) or len(page_texts),
                "chunks": existing_count,
                "cache_hit": True,
                "summary": summary_text,
                "summary_status": "completed",
                "page_texts": page_texts,
                "indexed_chunks": indexed_chunks,
                "processing_time_seconds": timings["total_processing_time"],
                "analysis": (
                    f"PDF ready (cached embeddings reused)!\n"
                    f"Filename: {filename}\nPages: {cached.get('pages', 0)}\n"
                    f"Chunks: {existing_count}\n"
                    f"Total time: {total_time:.2f}s"
                ),
                "timings_seconds": timings,
            })

        pages, pdf_extraction_time, ocr_time, ocr_pages = extract_text_from_pdf(pdf_path)
        if not pages:
            return jsonify({"error": "No readable text found in this PDF."}), 400

        chunk_start = time.perf_counter()
        chunks, metadatas, ids = make_pdf_chunks(pages, filename)
        chunking_time = time.perf_counter() - chunk_start
        if not chunks:
            return jsonify({"error": "No document chunks were created."}), 400

        emb_start = time.perf_counter()
        embeddings = retriever.embed_texts(chunks)
        embedding_time = time.perf_counter() - emb_start

        ins_start = time.perf_counter()
        delete_existing_source(filename)
        if embeddings is not None:
            collection.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        else:
            collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
        retriever.warm_source_bm25(filename, ids, chunks, metadatas)
        insertion_time = time.perf_counter() - ins_start

        full_text = "\n\n".join(f"[Page {p['page']}]\n{p['text']}" for p in pages)
        extractive_summary = build_extractive_summary(pages, filename)
        summary_jobs[filename] = {"status": "completed", "summary": extractive_summary}
        indexed_chunks = load_indexed_chunks(filename)
        if not indexed_chunks:
            indexed_chunks = chunks_from_batch(chunks, metadatas, ids, filename)
        page_texts = page_texts_from_upload(pages)
        doc_cache.set(filename, {
            "sha256": file_sha,
            "chunk_version": CHUNK_VERSION,
            "pages": len(pages),
            "chunks": len(chunks),
            "extractive_summary": extractive_summary,
        })
        set_active_document(filename)

        total_time = time.perf_counter() - total_start
        timings = {
            "file_upload": round(upload_time, 3),
            "pdf_extraction": round(pdf_extraction_time, 3),
            "ocr_processing": round(ocr_time, 3),
            "chunking": round(chunking_time, 3),
            "embedding_generation": round(embedding_time, 3),
            "chromadb_insertion": round(insertion_time, 3),
            "total_processing_time": round(total_time, 3),
        }
        log_stage_timings(f"PDF_UPLOAD[{filename} ocr_pages={ocr_pages}]", timings)

        return jsonify({
            "message": "PDF uploaded and indexed successfully",
            "filename": filename,
            "pages": len(pages),
            "ocr_pages": ocr_pages,
            "chunks": len(chunks),
            "cache_hit": False,
            "summary": extractive_summary,
            "summary_status": "completed",
            "extracted_text": full_text[:3000],
            "page_texts": page_texts,
            "indexed_chunks": indexed_chunks,
            "processing_time_seconds": round(total_time, 3),
            "analysis": (
                f"PDF uploaded and indexed successfully!\n"
                f"Filename: {filename}\nPages: {len(pages)} (OCR pages: {ocr_pages})\n"
                f"Chunks: {len(chunks)}\n"
                f"Total processing time: {total_time:.2f}s"
            ),
            "timings_seconds": timings,
        })
    except Exception as exc:
        app.logger.exception("PDF processing failed")
        return jsonify({"error": f"PDF processing failed: {str(exc)}"}), 500


@app.route("/summary/<path:filename>", methods=["GET"])
def get_summary(filename):
    filename = os.path.basename(filename)
    mode = (request.args.get("mode") or "fast").lower()

    if mode == "llm":
        pdf_path = os.path.join(DOCUMENTS_DIR, filename)
        if not os.path.exists(pdf_path):
            return jsonify({"status": "not_found", "summary": "Source file not found."}), 404
        job = summary_jobs.get(filename)
        if job and job.get("llm_generated"):
            return jsonify(job)
        pages, _, _, _ = extract_text_from_pdf(pdf_path)
        full_text = "\n\n".join(f"[Page {p['page']}]\n{p['text']}" for p in pages)
        summary_jobs[filename] = {"status": "processing", "summary": "Generating LLM summary locally.", "llm_generated": True}
        summary_executor.submit(run_summary_job, filename, full_text)
        return jsonify(summary_jobs[filename])

    job = summary_jobs.get(filename)
    if job is not None:
        return jsonify(job)
    cached = doc_cache.get(filename)
    if cached and cached.get("extractive_summary"):
        return jsonify({"status": "completed", "summary": cached["extractive_summary"]})
    return jsonify({"status": "not_found", "summary": "No summary job found."}), 404


# --------------------------------------------------
# Text Upload and Indexing
# --------------------------------------------------

@app.route("/upload-text", methods=["POST"])
def upload_text():
    total_start = time.perf_counter()
    if "file" not in request.files:
        return jsonify({"error": "No text file uploaded"}), 400

    uploaded = request.files["file"]
    if not uploaded.filename or not uploaded.filename.lower().endswith(".txt"):
        return jsonify({"error": "Please select a .txt file."}), 400

    filename = os.path.basename(uploaded.filename)
    text_path = os.path.join(DOCUMENTS_DIR, filename)
    try:
        upload_start = time.perf_counter()
        uploaded.save(text_path)
        file_sha = compute_file_sha256(text_path)
        upload_time = time.perf_counter() - upload_start

        cached = doc_cache.get(filename)
        if cached and cached.get("sha256") == file_sha and cached.get("chunk_version") == CHUNK_VERSION:
            existing = collection.get(where={"source": filename}, include=[])
            existing_count = len(existing.get("ids") or [])
            if existing_count > 0:
                set_active_document(filename)
                retriever._ensure_source_index(filename)
                total_time = time.perf_counter() - total_start
                timings = {
                    "file_upload": round(upload_time, 3),
                    "embedding_generation": 0.0,
                    "chromadb_insertion": 0.0,
                    "total_processing_time": round(total_time, 3),
                }
                log_stage_timings(f"TEXT_CACHE_HIT[{filename}]", timings)
                return jsonify({
                    "message": "Text file unchanged; reused cached embeddings",
                    "filename": filename,
                    "chunks": existing_count,
                    "cache_hit": True,
                    "analysis": (
                        f"Text file ready (cached embeddings reused).\n"
                        f"Filename: {filename}\nChunks: {existing_count}\n"
                        f"Total time: {total_time:.2f}s"
                    ),
                    "timings_seconds": timings,
                })

        with open(text_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        if not content.strip():
            return jsonify({"error": "The text file is empty."}), 400

        chunk_start = time.perf_counter()
        chunks, metadatas, ids = split_text_into_chunks(content, filename, "text")
        chunking_time = time.perf_counter() - chunk_start

        emb_start = time.perf_counter()
        embeddings = retriever.embed_texts(chunks)
        embedding_time = time.perf_counter() - emb_start

        ins_start = time.perf_counter()
        delete_existing_source(filename)
        if embeddings is not None:
            collection.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        else:
            collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
        retriever.warm_source_bm25(filename, ids, chunks, metadatas)
        insertion_time = time.perf_counter() - ins_start

        doc_cache.set(filename, {
            "sha256": file_sha,
            "chunk_version": CHUNK_VERSION,
            "chunks": len(chunks),
            "extractive_summary": build_extractive_summary(content, filename),
        })
        set_active_document(filename)

        total_time = time.perf_counter() - total_start
        timings = {
            "file_upload": round(upload_time, 3),
            "chunking": round(chunking_time, 3),
            "embedding_generation": round(embedding_time, 3),
            "chromadb_insertion": round(insertion_time, 3),
            "total_processing_time": round(total_time, 3),
        }
        log_stage_timings(f"TEXT_UPLOAD[{filename}]", timings)
        return jsonify({
            "message": "Text file uploaded and indexed successfully",
            "filename": filename,
            "chunks": len(chunks),
            "cache_hit": False,
            "analysis": (
                f"Text file indexed successfully.\nFilename: {filename}\n"
                f"Chunks: {len(chunks)}\nTotal time: {total_time:.2f}s"
            ),
            "timings_seconds": timings,
        })
    except Exception as exc:
        app.logger.exception("Text upload failed")
        return jsonify({"error": f"Text processing failed: {str(exc)}"}), 500


# --------------------------------------------------
# Image Upload and Engineering Drawing Analysis
# --------------------------------------------------

@app.route("/image/<path:filename>", methods=["GET"])
def serve_image(filename):
    safe_name = os.path.basename(filename)
    target = os.path.join(IMAGES_DIR, safe_name)
    if not os.path.exists(target):
        return jsonify({"error": "Image not found"}), 404
    return send_from_directory(IMAGES_DIR, safe_name)


@app.route("/upload", methods=["POST"])
def upload_image():
    total_start = time.perf_counter()
    if "file" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    uploaded = request.files["file"]
    if not uploaded.filename:
        return jsonify({"error": "No file selected"}), 400

    filename = os.path.basename(uploaded.filename)
    extension = os.path.splitext(filename)[1].lower()
    if extension not in {".jpg", ".jpeg", ".png", ".webp"}:
        return jsonify({"error": "Only JPG, JPEG, PNG and WEBP images are supported."}), 400

    stem = os.path.splitext(filename)[0]
    original_image_path = os.path.join(IMAGES_DIR, filename)
    overview_png_path = os.path.join(IMAGES_DIR, f"{stem}_overview.png")
    regions_png_path = os.path.join(IMAGES_DIR, f"{stem}_regions.png")

    try:
        upload_start = time.perf_counter()
        uploaded.save(original_image_path)
        image_sha = compute_file_sha256(original_image_path)
        upload_time = time.perf_counter() - upload_start

        cache_key = f"{image_sha}:{VISION_MODEL}:{TEXT_MODEL}:{VISION_PROMPT_VERSION}"
        cached_img = image_cache.get(cache_key)

        if cached_img and cached_img.get("analysis") and cached_img.get("structured_analysis"):
            analysis = cached_img["analysis"]
            structured_analysis = cached_img["structured_analysis"]

            emb_start = time.perf_counter()
            embeddings = retriever.embed_texts([analysis])
            embedding_time = time.perf_counter() - emb_start

            ins_start = time.perf_counter()
            delete_existing_source(filename)
            doc_id = f"image_{filename}"
            meta = [{"source": filename, "document_type": "drawing_image", "page": 1, "chunk": 0}]
            if embeddings is not None:
                collection.upsert(ids=[doc_id], embeddings=embeddings, documents=[analysis], metadatas=meta)
            else:
                collection.upsert(ids=[doc_id], documents=[analysis], metadatas=meta)
            retriever.warm_source_bm25(filename, [doc_id], [analysis], meta)
            insertion_time = time.perf_counter() - ins_start
            set_active_document(filename)

            total_time = time.perf_counter() - total_start
            timings = {
                "file_upload": round(upload_time, 3),
                "image_preprocessing": 0.0,
                "ocr_processing": 0.0,
                "vision_inference": 0.0,
                "structured_synthesis": 0.0,
                "embedding_generation": round(embedding_time, 3),
                "chromadb_insertion": round(insertion_time, 3),
                "total_processing_time": round(total_time, 3),
            }
            log_stage_timings(f"IMAGE_CACHE_HIT[{filename}]", timings)
            return jsonify({
                "message": "Drawing loaded from local analysis cache",
                "filename": filename,
                "cache_hit": True,
                "analysis": analysis,
                "structured_analysis": structured_analysis,
                "preview_image_url": f"/image/{filename}",
                "timings_seconds": timings,
            })

        result = analyze_engineering_drawing(
            original_image_path=original_image_path,
            overview_png_path=overview_png_path,
            regions_png_path=regions_png_path,
            call_ollama_fn=_call_ollama_chat,
            vision_model=VISION_MODEL,
            text_model=TEXT_MODEL,
        )
        analysis = result["analysis"]
        structured_analysis = result["structured_analysis"]
        stage_timings = result["timings"]

        emb_start = time.perf_counter()
        embeddings = retriever.embed_texts([analysis])
        embedding_time = time.perf_counter() - emb_start

        ins_start = time.perf_counter()
        delete_existing_source(filename)
        doc_id = f"image_{filename}"
        meta = [{"source": filename, "document_type": "drawing_image", "page": 1, "chunk": 0}]
        if embeddings is not None:
            collection.upsert(ids=[doc_id], embeddings=embeddings, documents=[analysis], metadatas=meta)
        else:
            collection.upsert(ids=[doc_id], documents=[analysis], metadatas=meta)
        retriever.warm_source_bm25(filename, [doc_id], [analysis], meta)
        insertion_time = time.perf_counter() - ins_start

        image_cache.set(cache_key, {
            "filename": filename,
            "model": VISION_MODEL,
            "text_model": TEXT_MODEL,
            "analysis": analysis,
            "structured_analysis": structured_analysis,
        })
        set_active_document(filename)

        total_time = time.perf_counter() - total_start
        timings = {
            "file_upload": round(upload_time, 3),
            **stage_timings,
            "embedding_generation": round(embedding_time, 3),
            "chromadb_insertion": round(insertion_time, 3),
            "total_processing_time": round(total_time, 3),
        }
        log_stage_timings(f"IMAGE_UPLOAD[{filename}]", timings)
        return jsonify({
            "message": "Drawing analyzed and indexed successfully",
            "filename": filename,
            "cache_hit": False,
            "analysis": analysis,
            "structured_analysis": structured_analysis,
            "preview_image_url": f"/image/{filename}",
            "timings_seconds": timings,
        })
    except OllamaServiceError as exc:
        return jsonify({"error": str(exc)}), exc.status_code
    except Exception as exc:
        app.logger.exception("Drawing analysis failed")
        return jsonify({"error": f"Drawing analysis failed: {str(exc)}"}), 500


# --------------------------------------------------
# Ask Questions (Hybrid BM25+Vector RAG + Adaptive AutoGen)
# --------------------------------------------------

@app.route("/ask", methods=["POST"])
def ask():
    total_start = time.perf_counter()
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    requested_mode = (data.get("mode") or ("agent" if data.get("use_agents") else "auto"))

    if not question:
        return jsonify({"error": "Question is required"}), 400

    target_document = (data.get("source") or current_document or "").strip()
    if not target_document:
        return jsonify({"error": "Please upload a PDF, text file or image before asking a question."}), 400

    try:
        items, retrieval_timings = retriever.retrieve(
            query=question,
            source=target_document,
            top_k=4,
            candidate_k=12,
            max_context_chars=4200,
        )
        if not items:
            return jsonify({
                "question": question,
                "answer": "No indexed content was found for the active upload. Please upload it again.",
            }), 404

        context_parts = []
        for item in items:
            metadata = item.get("metadata") or {}
            page = metadata.get("page")
            label = f"Page: {page}" if page is not None else "Text/Image source"
            context_parts.append(
                f"Source: {metadata.get('source', target_document)}\n{label}\n{item['document']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        use_agents = should_use_multi_agent(question, requested_mode)
        text_llm_time = 0.0
        autogen_time = 0.0

        if use_agents:
            ag_start = time.perf_counter()
            answer = answer_question_with_autogen(question, context)
            autogen_time = time.perf_counter() - ag_start
            pipeline_mode = "autogen_multi_agent"
        else:
            llm_start = time.perf_counter()
            answer = answer_question(question, context)
            text_llm_time = time.perf_counter() - llm_start
            pipeline_mode = "direct_hybrid_rag"

        total_time = time.perf_counter() - total_start
        timings = {
            "embedding_generation": round(retrieval_timings["embedding_generation"], 3),
            "vector_retrieval": round(retrieval_timings["vector_retrieval"], 3),
            "bm25_retrieval": round(retrieval_timings["bm25_retrieval"], 3),
            "rrf_fusion": round(retrieval_timings["rrf_fusion"], 3),
            "chromadb_retrieval": round(retrieval_timings["chromadb_retrieval"], 3),
            "text_llm_inference": round(text_llm_time, 3),
            "autogen_agent_execution": round(autogen_time, 3),
            "total_processing_time": round(total_time, 3),
        }
        log_stage_timings(f"ASK[{pipeline_mode}]", timings)

        return jsonify({
            "question": question,
            "answer": answer,
            "source": target_document,
            "pipeline_mode": pipeline_mode,
            "retrieved_chunks": len(items),
            "sources": sources_from_items(items, target_document),
            "timings_seconds": timings,
        })
    except OllamaServiceError as exc:
        return jsonify({"error": str(exc)}), exc.status_code
    except Exception as exc:
        app.logger.exception("Ask API failed")
        return jsonify({"error": f"Question answering failed: {str(exc)}"}), 500


# --------------------------------------------------
# Original PDF page preview (read-only, no OCR, no re-index)
# --------------------------------------------------

@app.route("/pdf-page/<path:filename>/<int:page>", methods=["GET"])
def pdf_page(filename, page):
    safe_name = os.path.basename(filename)
    if page < 1 or not safe_name.lower().endswith(".pdf"):
        return jsonify({"error": "A valid PDF page was not requested."}), 400

    pdf_path = os.path.join(DOCUMENTS_DIR, safe_name)
    if not os.path.isfile(pdf_path):
        return jsonify({"error": "The original PDF was not found on this computer."}), 404

    chunk_id = (request.args.get("chunk_id") or "").strip()
    highlight_text = ""
    if chunk_id:
        try:
            stored = collection.get(ids=[chunk_id], include=["documents", "metadatas"])
            documents = stored.get("documents") or []
            metadatas = stored.get("metadatas") or []
            metadata = metadatas[0] if metadatas else {}
            stored_source = (metadata or {}).get("source")
            if documents and documents[0] and stored_source == safe_name:
                highlight_text = documents[0]
        except Exception:
            app.logger.exception("Could not load chunk %s for highlighting", chunk_id)

    highlight_status = "none"
    try:
        with fitz.open(pdf_path) as pdf:
            if page > pdf.page_count:
                return jsonify({"error": "That page is not in the original PDF."}), 404
            target = pdf[page - 1]
            if highlight_text:
                matched = highlight_chunk_on_page(target, highlight_text)
                highlight_status = "hit" if matched else "miss"
            pixmap = target.get_pixmap(matrix=fitz.Matrix(1.7, 1.7), alpha=False)
            image_bytes = pixmap.tobytes("png")
    except Exception as exc:
        app.logger.exception("PDF page render failed")
        return jsonify({"error": f"Could not open PDF page {page}: {exc}"}), 500

    response = app.response_class(image_bytes, mimetype="image/png")
    response.headers["X-Highlight"] = highlight_status
    response.headers["X-Pdf-Page"] = str(page)
    response.headers["Cache-Control"] = "no-store"
    return response


# --------------------------------------------------
# Health Check
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    ollama_reachable = False
    available_models = []
    loaded_models = []
    ollama_error = None

    try:
        listed = ollama_client.list()
        ollama_reachable = True
        available_models = [
            getattr(m, "model", None) or m.get("model") or m.get("name")
            for m in (getattr(listed, "models", None) or listed.get("models") or [])
        ]
        ps_info = ollama_client.ps()
        loaded_models = [
            getattr(m, "model", None) or m.get("model") or m.get("name")
            for m in (getattr(ps_info, "models", None) or ps_info.get("models") or [])
        ]
    except Exception as exc:
        ollama_error = str(exc)

    return jsonify({
        "status": "online",
        "mode": "local",
        "model": TEXT_MODEL,
        "vision_model": VISION_MODEL,
        "active_document": current_document,
        "ollama_reachable": ollama_reachable,
        "ollama_error": ollama_error,
        "available_models": available_models,
        "loaded_models": loaded_models,
        "indexed_chunks_total": collection.count(),
        "cached_documents": doc_cache.count(),
        "cached_images": image_cache.count(),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print("FLASK STARTING...")
    print(f"Active document: {current_document}")
    print("Optimized local mode: Hybrid BM25+HNSW RAG, parallel OCR, Vision cache, Adaptive AutoGen")
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False, threaded=True)
