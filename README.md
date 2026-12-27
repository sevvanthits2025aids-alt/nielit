# NexaForge
### Sovereign On-Premise Agentic AI for Confidential Industrial Work

<p align="center">
  <b>Private. Intelligent. Autonomous. On-Premise.</b>
</p>

---

## 🚀 Overview

**NexaForge** is a sovereign, on-premise Agentic AI workbench designed to intelligently process, analyze, and retrieve information from confidential industrial documents without depending on cloud-based AI services.

Industrial organizations frequently handle sensitive technical documents such as:
- Engineering drawings
- Piping and Instrumentation Diagrams (P&IDs)
- Inspection reports
- Technical specifications
- Industrial tenders
- Maintenance and operational documents

Traditional document search systems often struggle to understand complex technical content and provide context-aware answers.

NexaForge addresses this challenge through locally hosted Open-Weight Large Language Models, hybrid document retrieval, and multi-agent AI orchestration.

**The primary objective is to ensure data sovereignty while delivering intelligent, document-grounded industrial assistance.**

## 🎯 Problem Statement

Industrial organizations work with confidential technical information that cannot always be shared with external cloud-based AI platforms.

Existing solutions face challenges such as:

- Data privacy and confidentiality risks.
- Difficulty searching large technical PDF collections.
- Limited understanding of scanned documents.
- Inaccurate answers without document references.
- Lack of explainability in AI-generated responses.
- Dependence on external AI infrastructure.

## 💡 Our Solution

NexaForge provides a completely locally operated AI environment where documents are processed, indexed, retrieved, and analyzed within the organization's infrastructure.

The system combines:

1. Local LLM inference using Ollama.
2. Hybrid search using BM25 and vector retrieval.
3. Reciprocal Rank Fusion (RRF) for retrieval result combination.
4. Multi-agent collaboration using AutoGen.
5. PDF text extraction and OCR.
6. Document-grounded question answering.
7. Source-page references for answer verification.
8. Role-Based Access Control (RBAC).

## 🏗️ System Architecture

```text
             USER
               |
               v
       React Frontend
               |
               v
        Flask Backend
               |
       Authentication
          & RBAC
               |
               v
       Document Processing
               |
       +-------+-------+
       |               |
       v               v
   PyMuPDF          Tesseract
   PDF Text           OCR
   Extraction
       |               |
       +-------+-------+
               |
               v
       Document Chunking
               |
               v
       Hybrid Retrieval
       +---------------+
       | BM25 Search   |
       | Vector Search |
       +---------------+
               |
               v
       Reciprocal Rank
          Fusion
               |
               v
        AutoGen Agents
       +---------------+
       | Analyst Agent |
       | Finalizer     |
       +---------------+
               |
               v
        Local Ollama LLM
               |
               v
      Grounded AI Response
               |
               v
       Source PDF Reference
```

## 🧠 Core Technologies

| Component | Technology |
|---|---|
| Frontend | React |
| Frontend Build Tool | Vite |
| Backend | Python, Flask |
| Language Model | Qwen 2.5 3B |
| Vision Model | Qwen 2.5 VL 3B |
| Local Model Runtime | Ollama |
| PDF Processing | PyMuPDF |
| OCR | Tesseract |
| Vector Database | ChromaDB |
| Vector Search | HNSW |
| Keyword Search | BM25 |
| Retrieval Optimization | Reciprocal Rank Fusion |
| Agent Orchestration | Microsoft AutoGen |
| Authentication | Argon2id |
| Database | SQLite |
| Embeddings | ONNX-based Embedding Model |

## ⚙️ Key Features

### 1. Sovereign On-Premise AI
- Runs AI models locally using Ollama.
- Keeps document processing within the local environment.
- Avoids sending confidential documents to external cloud AI APIs.

### 2. Intelligent Document Understanding
- Extracts information from industrial PDF documents.
- Supports scanned documents through OCR.
- Processes technical and engineering documentation.

### 3. Hybrid Retrieval System
Combines multiple retrieval techniques:

- BM25 for keyword-based retrieval.
- HNSW-based vector search for semantic retrieval.
- Reciprocal Rank Fusion for combining search results.

This helps retrieve relevant information using both exact keywords and semantic similarity.

### 4. Multi-Agent AI System

Uses Microsoft AutoGen for agent-based collaboration.

**Analyst Agent**
- Examines retrieved document information.
- Analyzes relevant technical context.

**Finalizer Agent**
- Consolidates the analysis.
- Produces the final response based on available document evidence.

### 5. Document-Grounded Question Answering
- Answers questions using indexed document content.
- Connects responses to supporting document references.
- Helps users verify answers against original PDF pages.

### 6. Drawing Analysis
Uses a locally hosted vision-language model to support the analysis of technical drawings and visual document content.

### 7. Authentication and Role-Based Access Control

Supports four user roles:

| Role | Access Level |
|---|---|
| Admin | Administrative access |
| Engineer | Engineering operations |
| Operator | Operator-level access |
| Auditor | Audit-related access |

Additional security mechanisms include:
- Argon2id password hashing.
- Session-based authentication.
- Audit logging.
- Hash-chain-based audit integrity.

## 🔐 Security and Privacy

NexaForge follows a local-first architecture.

- No dependency on external cloud LLM inference.
- Local document storage and processing.
- Password hashing using Argon2id.
- Role-based access restrictions.
- Audit trail mechanisms.

**Data sovereignty is a core design principle of NexaForge.**

Note: Local deployment reduces external data exposure, but overall security also depends on operating-system security, network configuration, access controls, and deployment practices.

## 🖥️ Hardware Environment

Developed and optimized for a resource-conscious local computing environment.

Development environment:

- Processor: Intel Core Ultra 5
- Memory: 16 GB DDR5 RAM
- Graphics: Integrated Intel Graphics
- AI Acceleration: Intel AI Boost NPU

The application is designed to leverage local model inference rather than requiring cloud GPU infrastructure.

## 📂 Project Structure

```text
NexaForge/
│
├── api.py
├── auth_db.py
├── auth_routes.py
├── auth_cli.py
├── rbac.py
├── drawing_analyzer.py
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.js
│
├── industrial_documents/
│
├── tests/
│   └── test_authentication.py
│
├── start_app.ps1
└── README.md
```

*Note: This is a representative structure. Update it to match the actual repository folders before publishing.*

## 🚀 Getting Started

### Prerequisites

Install the following:

- Python
- Node.js and npm
- Ollama
- Tesseract OCR

### Step 1: Clone the Repository

```bash
git clone https://github.com/sevvanthits2025aids-alt/nielit.git
```

```bash
cd nielit
```

### Step 2: Install Frontend Dependencies

```bash
cd frontend
npm install
```

### Step 3: Configure Local AI Models

Install Ollama and download the required models.

```bash
ollama pull qwen2.5:3b
```

For vision capabilities:

```bash
ollama pull qwen2.5vl:3b
```

Ensure Ollama is running locally.

### Step 4: Configure Backend

Install the Python dependencies using the repository's dependency file.

```bash
pip install -r requirements.txt
```

### Step 5: Launch NexaForge

From the project root, execute:

```powershell
.\start_app.ps1
```

Frontend development server:

```bash
npm run dev
```

Frontend: `http://localhost:5179`

Backend: `http://127.0.0.1:5055`

*Ensure the configured environment variables, model availability, and dependency files match your local installation.*

## 🔬 Applications

NexaForge can support document-intensive industrial workflows such as:

- Industrial inspection report analysis.
- Technical specification retrieval.
- Tender document understanding.
- Engineering drawing analysis.
- Maintenance documentation search.
- Industrial knowledge assistance.

## 🌟 What Makes NexaForge Different?

| Traditional AI Systems | NexaForge |
|---|---|
| Cloud-dependent inference | Local AI inference |
| External document processing | On-premise processing |
| Keyword-only search | Hybrid retrieval |
| Single-model workflow | Multi-agent architecture |
| Generic AI responses | Document-grounded responses |
| Limited access separation | Role-Based Access Control |

## 🔮 Future Enhancements

- Advanced industrial drawing interpretation.
- Improved multilingual document understanding.
- Faster local inference optimization.
- Expanded industrial knowledge graph integration.
- Advanced document relationship discovery.
- More comprehensive role-based workflows.

## 👩‍💻 Project Information

**Project Name:** NexaForge

**Category:** Artificial Intelligence / Agentic AI / Industrial AI

**Architecture:** Sovereign On-Premise AI

**Primary Focus:** Confidential Industrial Document Intelligence

**Developer:** Sevvanthi TS

**Institution:** Sri Eshwar College of Engineering

**Department:** Artificial Intelligence and Data Science

---

## 📜 License

Choose an appropriate open-source license before distributing this project.

---

<p align="center">
  <b>NexaForge — Intelligence Without Compromising Data Sovereignty.</b>
</p>