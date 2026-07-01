# RAG POC Application — Architecture (One-Page)

**Author:** Siri Chandana  
**Project:** PDF Question-Answering with Retrieval-Augmented Generation (RAG)  
**Stack:** Python · Streamlit · FAISS · Sentence Transformers · Ollama  
**Note:** Built from scratch — no LangChain, no LlamaIndex

---

## 1. Purpose

This application lets a user **upload a PDF**, **ask questions in plain English**, and receive **answers grounded in that document**. Instead of relying on the LLM’s general memory, the system **searches the uploaded file first**, finds the most relevant passages, and only then asks the LLM to answer using that evidence.

---

## 2. High-Level Architecture

```mermaid
flowchart LR
    subgraph ingest [Ingestion Pipeline]
        A[PDF Upload] --> B[Text Extract]
        B --> C[Chunk 500/50]
        C --> D[Embed MiniLM]
        D --> E[(FAISS Index)]
        D --> F[(chunks.json)]
    end

    subgraph query [Query Pipeline]
        G[User Question] --> H[Embed Question]
        H --> I[FAISS Top-5]
        E --> I
        F --> I
        I --> J[RAG Prompt]
        J --> K[Ollama LLM]
        K --> L[Answer + Sources]
    end
```

| Layer | Component | Role |
|-------|-----------|------|
| **UI** | Streamlit (`app.py`) | Upload PDF, ask questions, display answers and source chunks |
| **Ingestion** | `ingest.py` + `utils.py` | PDF → text → chunks → embeddings → persist |
| **Retrieval** | `retrieve.py` + FAISS | Semantic search — find top 5 relevant chunks |
| **Generation** | `llm.py` + Ollama | Build RAG prompt and generate the final answer |
| **Storage** | Local filesystem | PDFs, vector index, chunk metadata (no cloud DB) |

---

## 3. End-to-End Data Flow

### Phase A — Document Ingestion (one-time per PDF)

| Step | Action | Tool / File |
|------|--------|-------------|
| 1 | User uploads PDF via Streamlit sidebar | `app.py` |
| 2 | PDF saved locally | `data/` |
| 3 | Text extracted page-by-page | `pypdf` → `PDFProcessor` in `utils.py` |
| 4 | Text split into **500-char chunks**, **50-char overlap** | `TextChunker` in `utils.py` |
| 5 | Each chunk converted to a **384-dim embedding** | `all-MiniLM-L6-v2` (Sentence Transformers) |
| 6 | Embeddings appended to vector index | **FAISS** `IndexFlatIP` → `faiss_index/index.faiss` |
| 7 | Chunk text + metadata saved | `metadata/chunks.json` |

### Phase B — Question Answering (each user query)

| Step | Action | Tool / File |
|------|--------|-------------|
| 1 | User enters a question | `app.py` |
| 2 | Question converted to same embedding space | Sentence Transformers |
| 3 | FAISS returns **top 5** most similar chunks | `retrieve.py` |
| 4 | Retrieved text + question sent to Ollama | `llm.py` |
| 5 | LLM returns answer using context only | Ollama (local, e.g. `llama3.2`) |
| 6 | Answer and source chunks shown in UI | Streamlit `session_state` |

---

## 4. Project Structure

```
RAG without LangChain/
├── app.py              # Streamlit UI — orchestrates ingest + query
├── ingest.py           # DocumentIngester — PDF → FAISS + metadata
├── retrieve.py         # Retriever — question → top-5 chunks
├── llm.py              # OllamaClient — RAG prompt + LLM call
├── utils.py            # Config, PDF/chunk helpers, FAISS cache, paths
├── requirements.txt    # Python dependencies
├── .env.example        # Ollama model and performance settings
├── data/               # Uploaded PDF files
├── faiss_index/        # index.faiss — vector embeddings
└── metadata/           # chunks.json — chunk text aligned to FAISS rows
```

---

## 5. Key Design Decisions

| Decision | Choice | Why |
|----------|--------|-----|
| Vector search | **FAISS** (`faiss-cpu`) | Fast local similarity search; no server required |
| Index type | `IndexFlatIP` + normalized embeddings | Inner product ≈ cosine similarity |
| Embedding model | `all-MiniLM-L6-v2` | Small, fast, 384 dimensions — good for POC |
| LLM | **Ollama** (local) | Free, private, runs on developer machine |
| Chunk strategy | 500 chars / 50 overlap | Balances context size and retrieval precision |
| Retrieval | Top **K = 5** chunks | Enough context without overloading the LLM |
| Frameworks | No LangChain / LlamaIndex | Full control over each pipeline stage |
| Storage | Local files only | Simple deployment; all data stays on disk |

---

## 6. Local Storage Layout

| Path | Contents |
|------|----------|
| `data/*.pdf` | Original uploaded documents |
| `faiss_index/index.faiss` | Numeric embedding vectors (search index) |
| `metadata/chunks.json` | Chunk text, source file, chunk index, FAISS row mapping |

FAISS stores **vectors only**. JSON stores the **human-readable text** mapped to each vector row.

---

## 7. Configuration (`.env`)

| Variable | Default | Purpose |
|----------|---------|---------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server |
| `OLLAMA_MODEL` | `llama3.2` | LLM model name |
| `OLLAMA_NUM_PREDICT` | `256` | Max answer length (tokens) |
| `OLLAMA_NUM_CTX` | `2048` | Context window size |

---

## 8. Resume Summary (copy-paste)

> Built an end-to-end **RAG POC** in Python: ingests PDFs, chunks and embeds text with **Sentence Transformers** (`all-MiniLM-L6-v2`), stores vectors in a local **FAISS** index, retrieves top-5 semantic matches, and generates **context-grounded answers** via **Ollama** through a **Streamlit** UI — implemented without LangChain or LlamaIndex.

**Skills:** Python · RAG · Embeddings · FAISS · Vector Search · Ollama · LLM · Streamlit · PDF Processing

---

## 9. How to Run

```powershell
cd "RAG without LangChain"
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

Requires **Ollama** installed locally and a pulled model (e.g. `ollama pull llama3.2`).

---

## 10. Export as PDF (optional)

- **GitHub:** Push this file — it renders with Mermaid in supported viewers.
- **VS Code / Cursor:** Open `ARCHITECTURE.md` → Print / Export to PDF.
- **Online:** Paste into any Markdown-to-PDF converter (e.g. markdowntopdf.com).

---

*Document version: 1.0 · RAG POC Application*
