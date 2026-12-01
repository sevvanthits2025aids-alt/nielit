from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image, ImageOps
import fitz
import pytesseract
import os
import json
import time
from concurrent.futures import ThreadPoolExecutor
import ollama
import chromadb

# --------------------------------------------------
# Configuration
# --------------------------------------------------

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENTS_DIR = os.path.join(BASE_DIR, "documents")
IMAGES_DIR = os.path.join(BASE_DIR, "images")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
ACTIVE_DOCUMENT_FILE = os.path.join(BASE_DIR, "active_document.json")

os.makedirs(DOCUMENTS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

app = Flask(__name__)
CORS(app)

# Keep the existing collection configuration. Changing its embedding function
# on an existing database can cause incompatible embeddings.
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = chroma_client.get_or_create_collection(name="industrial_documents")

# Keep local models loaded between requests to reduce repeated model startup.
TEXT_MODEL = "qwen2.5:3b"
VISION_MODEL = "qwen2.5vl:3b"
MODEL_KEEP_ALIVE = "10m"

# Summaries run in the background so PDF indexing does not wait for another LLM call.
summary_executor = ThreadPoolExecutor(max_workers=1)
summary_jobs = {}

current_document = None
if os.path.exists(ACTIVE_DOCUMENT_FILE):
    try:
        with open(ACTIVE_DOCUMENT_FILE, "r", encoding="utf-8") as f:
            current_document = json.load(f).get("filename")
    except (OSError, json.JSONDecodeError):
        current_document = None


def set_active_document(filename):
    global current_document
    current_document = filename
    temp_path = ACTIVE_DOCUMENT_FILE + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump({"filename": filename}, f)
    os.replace(temp_path, ACTIVE_DOCUMENT_FILE)


def delete_existing_source(source):
    """Remove old chunks for this exact source before re-indexing it."""
    try:
        collection.delete(where={"source": source})
    except Exception:
        app.logger.exception("Could not remove previous source chunks")
        raise


# --------------------------------------------------
# Chunking and document indexing
# --------------------------------------------------

def split_text_into_chunks(text, source, document_type, page_number=None,
                            chunk_size=1800, overlap=200):
    chunks, metadatas, ids = [], [], []
    step = max(1, chunk_size - overlap)
    start = 0
    chunk_number = 0

    while start < len(text):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            metadata = {
                "source": source,
                "document_type": document_type,
                "chunk": chunk_number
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
        start += step

    return chunks, metadatas, ids


def extract_text_from_pdf(pdf_path):
    pages = []
    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            # OCR only pages with little/no selectable text.
            if len(text) < 30:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                text = pytesseract.image_to_string(image, lang="eng").strip()

            if text:
                pages.append({"page": page_number, "text": text})
    return pages


def make_pdf_chunks(pages, source):
    all_chunks, all_metadatas, all_ids = [], [], []
    for page_data in pages:
        chunks, metadatas, ids = split_text_into_chunks(
            page_data["text"], source, "pdf", page_number=page_data["page"]
        )
        all_chunks.extend(chunks)
        all_metadatas.extend(metadatas)
        all_ids.extend(ids)
    return all_chunks, all_metadatas, all_ids


# --------------------------------------------------
# Local LLM helpers
# --------------------------------------------------

def summarize_document(text):
    # Summary is background work; bound its input and output size.
    response = ollama.chat(
        model=TEXT_MODEL,
        keep_alive=MODEL_KEEP_ALIVE,
        messages=[{
            "role": "user",
            "content": (
                "Summarize this industrial document. State its purpose, main "
                "sections and important technical facts. Use only the text; "
                "do not guess. Keep the summary concise.\n\n" + text[:8000]
            )
        }],
        options={"temperature": 0.1, "num_predict": 350}
    )
    return response["message"]["content"].strip()


def run_summary_job(filename, text):
    try:
        summary = summarize_document(text)
        summary_jobs[filename] = {"status": "completed", "summary": summary}
    except Exception as exc:
        app.logger.exception("Background summary failed")
        summary_jobs[filename] = {"status": "failed", "summary": str(exc)}


def answer_question(question, context):
    prompt = f"""Answer the user's question using ONLY the supplied industrial document context.
Be precise and concise. Include page numbers when provided. Do not invent facts.
If the answer is not present, say: I could not find this information in the uploaded document.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}
"""
    response = ollama.chat(
        model=TEXT_MODEL,
        keep_alive=MODEL_KEEP_ALIVE,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1, "num_predict": 450}
    )
    return response["message"]["content"].strip()


def analyze_drawing(image_path):
    response = ollama.chat(
        model=VISION_MODEL,
        keep_alive=MODEL_KEEP_ALIVE,
        messages=[{
            "role": "user",
            "content": """Analyze this engineering drawing carefully. Extract the drawing title,
part names, visible dimensions with units, labels, views, holes and hole dimensions,
and other technical details. Do not guess or repeat dimensions. If unreadable, write
'Unclear'. Separate visible facts from unclear values. Return a structured answer.""",
            "images": [image_path]
        }],
        options={"temperature": 0.1, "num_predict": 650}
    )
    return response["message"]["content"].strip()


# --------------------------------------------------
# PDF upload and indexing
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
        uploaded.save(pdf_path)

        start = time.perf_counter()
        pages = extract_text_from_pdf(pdf_path)
        extraction_time = time.perf_counter() - start
        if not pages:
            return jsonify({"error": "No readable text found in this PDF."}), 400

        start = time.perf_counter()
        chunks, metadatas, ids = make_pdf_chunks(pages, filename)
        chunking_time = time.perf_counter() - start
        if not chunks:
            return jsonify({"error": "No document chunks were created."}), 400

        start = time.perf_counter()
        delete_existing_source(filename)
        collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
        indexing_time = time.perf_counter() - start

        full_text = "\n\n".join(
            f"[Page {p['page']}]\n{p['text']}" for p in pages
        )
        set_active_document(filename)

        # Return immediately; summary generation no longer blocks PDF indexing.
        summary_jobs[filename] = {"status": "processing", "summary": "Summary is being generated locally."}
        summary_executor.submit(run_summary_job, filename, full_text)

        total_time = time.perf_counter() - total_start
        app.logger.info(
            "PDF timings | extraction=%.2fs | chunking=%.2fs | indexing=%.2fs | total=%.2fs",
            extraction_time, chunking_time, indexing_time, total_time
        )

        return jsonify({
            "message": "PDF uploaded and indexed successfully",
            "filename": filename,
            "pages": len(pages),
            "chunks": len(chunks),
            "summary": "Summary is being generated locally. Upload and indexing are complete.",
            "summary_status": "processing",
            "extracted_text": full_text[:3000],
            "analysis": (
                f"PDF uploaded and indexed successfully!\n"
                f"Filename: {filename}\nPages: {len(pages)}\n"
                f"Chunks: {len(chunks)}\n"
                "Summary is being generated in the background."
            ),
            "timings_seconds": {
                "extraction": round(extraction_time, 2),
                "chunking": round(chunking_time, 2),
                "indexing": round(indexing_time, 2),
                "total": round(total_time, 2)
            }
        })
    except Exception as exc:
        app.logger.exception("PDF processing failed")
        return jsonify({"error": f"PDF processing failed: {str(exc)}"}), 500


@app.route("/summary/<path:filename>", methods=["GET"])
def get_summary(filename):
    filename = os.path.basename(filename)
    job = summary_jobs.get(filename)
    if job is None:
        return jsonify({"status": "not_found", "summary": "No summary job found."}), 404
    return jsonify(job)


# --------------------------------------------------
# Text upload and indexing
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
        uploaded.save(text_path)
        with open(text_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        if not content.strip():
            return jsonify({"error": "The text file is empty."}), 400

        start = time.perf_counter()
        chunks, metadatas, ids = split_text_into_chunks(content, filename, "text")
        chunking_time = time.perf_counter() - start

        start = time.perf_counter()
        delete_existing_source(filename)
        collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
        indexing_time = time.perf_counter() - start
        set_active_document(filename)

        total_time = time.perf_counter() - total_start
        return jsonify({
            "message": "Text file uploaded and indexed successfully",
            "filename": filename,
            "chunks": len(chunks),
            "analysis": f"Text file indexed successfully. Filename: {filename}. Chunks: {len(chunks)}.",
            "timings_seconds": {
                "chunking": round(chunking_time, 2),
                "indexing": round(indexing_time, 2),
                "total": round(total_time, 2)
            }
        })
    except Exception as exc:
        app.logger.exception("Text upload failed")
        return jsonify({"error": f"Text processing failed: {str(exc)}"}), 500


# --------------------------------------------------
# Image upload and engineering drawing analysis
# --------------------------------------------------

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

    original_image_path = os.path.join(IMAGES_DIR, filename)
    processed_image_path = os.path.join(
        IMAGES_DIR, f"{os.path.splitext(filename)[0]}_processed.jpg"
    )
    try:
        uploaded.save(original_image_path)

        start = time.perf_counter()
        with Image.open(original_image_path) as source_image:
            image = ImageOps.exif_transpose(source_image).convert("RGB")
            # Retain sufficient resolution for small drawing labels/dimensions.
            image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            image.save(processed_image_path, format="JPEG", quality=92, optimize=True)
        preprocessing_time = time.perf_counter() - start

        start = time.perf_counter()
        analysis = analyze_drawing(processed_image_path)
        vision_time = time.perf_counter() - start

        start = time.perf_counter()
        delete_existing_source(filename)
        collection.upsert(
            ids=[f"image_{filename}"],
            documents=[analysis],
            metadatas=[{"source": filename, "document_type": "drawing_image", "page": 1, "chunk": 0}]
        )
        indexing_time = time.perf_counter() - start
        set_active_document(filename)

        total_time = time.perf_counter() - total_start
        app.logger.info(
            "IMAGE timings | preprocessing=%.2fs | vision=%.2fs | indexing=%.2fs | total=%.2fs",
            preprocessing_time, vision_time, indexing_time, total_time
        )
        return jsonify({
            "message": "Drawing analyzed and indexed successfully",
            "filename": filename,
            "analysis": analysis,
            "timings_seconds": {
                "preprocessing": round(preprocessing_time, 2),
                "vision_analysis": round(vision_time, 2),
                "indexing": round(indexing_time, 2),
                "total": round(total_time, 2)
            }
        })
    except Exception as exc:
        app.logger.exception("Drawing analysis failed")
        return jsonify({"error": f"Drawing analysis failed: {str(exc)}"}), 500


# --------------------------------------------------
# Ask questions using RAG + one local LLM call
# --------------------------------------------------

@app.route("/ask", methods=["POST"])
def ask():
    total_start = time.perf_counter()
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Question is required"}), 400
    if not current_document:
        return jsonify({"error": "Please upload a PDF, text file or image before asking a question."}), 400

    try:
        start = time.perf_counter()
        results = collection.query(
            query_texts=[question],
            n_results=6,
            where={"source": current_document}
        )
        retrieval_time = time.perf_counter() - start

        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        if not documents:
            return jsonify({
                "question": question,
                "answer": "No indexed content was found for the active upload. Please upload it again."
            }), 404

        context_parts = []
        for document, metadata in zip(documents, metadatas):
            page = metadata.get("page")
            label = f"Page: {page}" if page is not None else "Text/Image source"
            context_parts.append(f"Source: {metadata.get('source', current_document)}\n{label}\n{document}")
        context = "\n\n---\n\n".join(context_parts)

        start = time.perf_counter()
        answer = answer_question(question, context)
        llm_time = time.perf_counter() - start
        total_time = time.perf_counter() - total_start

        app.logger.info(
            "ASK timings | retrieval=%.2fs | llm=%.2fs | total=%.2fs",
            retrieval_time, llm_time, total_time
        )
        return jsonify({
            "question": question,
            "answer": answer,
            "source": current_document,
            "timings_seconds": {
                "retrieval": round(retrieval_time, 2),
                "llm_answer": round(llm_time, 2),
                "total": round(total_time, 2)
            }
        })
    except Exception as exc:
        app.logger.exception("Ask API failed")
        return jsonify({"error": f"Question answering failed: {str(exc)}"}), 500


# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "online",
        "model": TEXT_MODEL,
        "vision_model": VISION_MODEL,
        "mode": "local",
        "active_document": current_document
    })


if __name__ == "__main__":
    print("FLASK STARTING...")
    print(f"Active document: {current_document}")
    print("Optimized local mode: PDF, TXT, image and RAG Q&A")
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False, threaded=True)
