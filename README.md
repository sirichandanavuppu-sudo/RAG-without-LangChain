# RAG POC Application

A production-ready Retrieval-Augmented Generation (RAG) application built in Python without LangChain or LlamaIndex. Upload PDF documents, store embeddings locally in FAISS, and ask questions answered by a local Ollama model.

**Architecture overview:** See [ARCHITECTURE.md](ARCHITECTURE.md) for a one-page end-to-end diagram, data flow, and resume summary.

## Features

- PDF upload through a Streamlit UI
- Text extraction and chunking (500 characters, 50-character overlap)
- Embeddings with `all-MiniLM-L6-v2` via Sentence Transformers
- Local FAISS vector search (top 5 chunks)
- Ollama LLM responses using retrieved context
- Local-only storage for PDFs, FAISS index, and metadata

## Tech Stack

- Python 3.14 (3.12+ also supported if 3.14 wheels are unavailable)
- FAISS (`faiss-cpu`)
- Sentence Transformers (`all-MiniLM-L6-v2`)
- Ollama (local LLM)
- Streamlit UI
- pypdf for PDF text extraction

## Project Structure

```
.
├── app.py              # Streamlit UI
├── ingest.py           # PDF ingestion pipeline
├── retrieve.py         # FAISS retrieval
├── llm.py              # Ollama client
├── utils.py            # Shared helpers, config, PDF/chunk utilities
├── ARCHITECTURE.md     # One-page architecture document (resume / GitHub)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── data/               # Uploaded PDFs (local)
├── faiss_index/        # Persisted FAISS index
└── metadata/           # Chunk metadata JSON
```

## Prerequisites

- Python 3.14 recommended (or 3.12/3.13 if package wheels are not yet available)
- [Ollama](https://ollama.com/) installed and running locally

## Setup

### 1. Install and start Ollama

Download Ollama from [https://ollama.com/](https://ollama.com/) and install it.

Pull a model (default used by this app):

```bash
ollama pull llama3.2
```

Verify Ollama is running:

```bash
ollama list
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
cd "C:\Sample Projects\AI\RAG without LangChain"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The first run downloads the `all-MiniLM-L6-v2` embedding model (~90 MB).

### 4. Configure environment variables (optional)

Copy the example file if you want to customize the Ollama model or URL:

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

Edit `.env`:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

No API key is required for local Ollama.

## Run the Application

```bash
streamlit run app.py
```

Streamlit opens in your browser (default: [http://localhost:8501](http://localhost:8501)).

## Usage

1. Upload a PDF in the sidebar.
2. Click **Ingest Document** to extract text, chunk it, embed it, and store it in FAISS.
3. Enter a question in the main panel.
4. Click **Ask Ollama** to retrieve the top 5 relevant chunks and generate an answer.
5. Review the answer and expand retrieved chunks to inspect sources.

## How It Works

1. **Ingestion**
   - PDF text is extracted with `pypdf`.
   - Text is split into 500-character chunks with 50-character overlap.
   - Chunks are embedded with `all-MiniLM-L6-v2`.
   - Embeddings are appended to a local FAISS `IndexFlatIP`.
   - Chunk metadata is saved to `metadata/chunks.json`.

2. **Retrieval**
   - The user question is embedded with the same model.
   - FAISS returns the top 5 most similar chunks.

3. **Generation**
   - Retrieved chunks are sent as context to the local Ollama server.
   - Ollama returns an answer grounded in the uploaded documents.

## Local Storage

All data stays on your machine:

| Path | Purpose |
|------|---------|
| `data/` | Uploaded PDF files |
| `faiss_index/index.faiss` | FAISS vector index |
| `metadata/chunks.json` | Chunk text and source metadata |

To reset the knowledge base, delete the contents of `faiss_index/` and `metadata/` (keep the folders).

## Troubleshooting

### Ollama connection errors

```
Ollama request failed: ... Ensure Ollama is running and the model 'llama3.2' is pulled.
```

- Start Ollama (it usually runs in the background after install).
- Pull the model: `ollama pull llama3.2`
- Confirm the URL in `.env` matches your Ollama server.

### No ingested documents

Upload a PDF and click **Ingest Document** before asking questions.

### Empty PDF extraction

Scanned or image-only PDFs may not contain extractable text. Use a text-based PDF or OCR preprocessing.

### Python 3.14 package issues

If a dependency lacks a Python 3.14 wheel, use Python 3.12 or 3.13 in your virtual environment.

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OLLAMA_BASE_URL` | No | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | No | `llama3.2` | Ollama model name |

## License

Use and modify this project for learning and development purposes.
