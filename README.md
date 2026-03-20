# ConstructIQ — Mini RAG Pipeline

> A **Retrieval-Augmented Generation** chatbot for a construction marketplace.  
> Answers questions strictly from your internal documents — no hallucinations, full transparency.

---

## 🏗️ Architecture Overview

```
User Query
    │
    ▼
┌─────────────────────────────────────────┐
│         Frontend (index.html)           │
│  Industrial-themed chat interface       │
│  Shows retrieved chunks + final answer  │
└───────────────┬─────────────────────────┘
                │  POST /query
                ▼
┌─────────────────────────────────────────┐
│         FastAPI Backend (api.py)        │
│                                         │
│  1. Embed query (sentence-transformers) │
│  2. FAISS semantic search → top-k chunks│
│  3. OpenRouter LLM → grounded answer    │
└─────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Node.js (optional, only if you want a dev server for the frontend)

### 1. Clone & Install

```bash
git clone https://github.com/your-username/mini-rag.git
cd mini-rag

# Install Python dependencies
pip install -r backend/requirements.txt
```

### 2. Add Your Documents

Place your `.txt` or `.pdf` documents inside:

```
backend/data/documents/
```

These can be the provided Google Drive files (download and save them here).

### 3. Build the FAISS Index

```bash
cd backend
python rag_pipeline.py --build
```

Expected output:
```
✓ document1.pdf: 34 chunks
✓ document2.pdf: 52 chunks
✓ document3.pdf: 41 chunks
Embedding 127 chunks ...
Saved index (127 vectors) → data/faiss.index
Done! 127 total chunks indexed.
```

### 4. Set Your OpenRouter API Key

```bash
export OPENROUTER_API_KEY="sk-or-v1-your-key-here"
```

Get a free key at [openrouter.ai](https://openrouter.ai).

### 5. Start the Backend

```bash
cd backend
uvicorn api:app --reload --port 8000
```

### 6. Open the Frontend

Simply open `frontend/index.html` in your browser, or serve it:

```bash
# Python one-liner
python -m http.server 3000 --directory frontend
# Then visit http://localhost:3000
```

---

## 📁 Project Structure

```
mini-rag/
├── backend/
│   ├── rag_pipeline.py      # Core RAG logic (chunking, embedding, FAISS, LLM)
│   ├── api.py               # FastAPI server exposing /query, /build, /health
│   ├── requirements.txt     # Python dependencies
│   └── data/
│       ├── documents/       # ← PUT YOUR DOCUMENTS HERE (.txt or .pdf)
│       ├── faiss.index      # Generated after --build
│       └── chunks_metadata.json
├── frontend/
│   └── index.html           # Chatbot UI (single file, no build step)
├── rag_notebook.ipynb       # Jupyter walkthrough + quality evaluation
└── README.md
```

---

## 🤖 Models Used

### Embedding Model — `all-MiniLM-L6-v2`

**Why this model?**
- **Fast and lightweight** — 22M parameters, runs on CPU in seconds
- **High quality** — consistently strong benchmark scores on semantic similarity tasks (SBERT leaderboard)
- **384-dimensional vectors** — compact enough for FAISS without sacrificing quality
- **No API key needed** — runs fully offline via `sentence-transformers`
- Ideal for chunked document retrieval where speed matters as much as accuracy

### LLM — `mistralai/mistral-7b-instruct` (via OpenRouter free tier)

**Why this model?**
- **Free tier** on OpenRouter — no cost for evaluation and development
- **Instruction-tuned** — responds reliably to explicit "answer only from context" constraints
- **Strong reasoning** — Mistral 7B outperforms many larger models on instruction-following benchmarks
- **Grounding compliance** — reliably refuses to answer when context doesn't contain the information

---

## 📐 How Chunking & Retrieval Work

### Document Chunking

Documents are split into **overlapping character-level chunks**:

| Parameter     | Value | Rationale |
|---------------|-------|-----------|
| Chunk size    | 400 chars | Small enough for focused embeddings; large enough for context |
| Overlap       | 80 chars  | Prevents information loss at chunk boundaries |

Each chunk stores its source filename and character offset for full traceability.

### Vector Indexing (FAISS)

- Embeddings are **L2-normalized** so inner-product search equals cosine similarity
- Uses `IndexFlatIP` (exact nearest-neighbor, no approximation)
- Index and metadata are persisted to disk as `faiss.index` + `chunks_metadata.json`

### Semantic Retrieval

For each query:
1. Query is embedded with the same `all-MiniLM-L6-v2` model
2. FAISS returns **top-4 most similar chunks** (configurable in the UI)
3. Similarity score (0–1) is shown in the frontend per chunk

---

## 🔒 How Grounding is Enforced

The LLM is given this **system prompt**:

> *"You MUST answer questions ONLY using the provided document context below. Do NOT use any outside knowledge or make up information. If the context does not contain enough information, say: 'I could not find relevant information in the provided documents.'"*

The user prompt wraps retrieved chunks with `[Source: filename | Chunk ID]` labels, making it clear to the model what's available. Temperature is set to `0.2` to reduce creativity and improve faithfulness.

---

## 📊 Quality Evaluation (Bonus)

The notebook `rag_notebook.ipynb` includes a quality evaluation section:

**10 test questions** derived from the source documents, scored on:

| Metric | Method |
|--------|--------|
| Retrieval relevance | Average cosine similarity score of top-k chunks |
| Hallucination check | Manual check for "could not find" vs fabricated claims |
| Answer completeness | Answer length + presence of key expected terms |

Run the notebook to reproduce the evaluation table.

---

## 🧩 Optional: Local LLM (Bonus)

To run a local LLM instead of OpenRouter:

### Using Ollama

```bash
# Install Ollama: https://ollama.com
ollama pull mistral:latest

# Start Ollama server (runs on localhost:11434)
ollama serve
```

Then in `rag_pipeline.py`, change the `generate_answer` function to call:
```
http://localhost:11434/api/chat
```
with the same messages format.

### Using HuggingFace Transformers

```python
from transformers import pipeline
pipe = pipeline("text-generation", model="mistralai/Mistral-7B-Instruct-v0.3", device_map="auto")
```

---

## 🌐 API Reference

### `POST /query`
Ask a question.
```json
{ "query": "What factors affect construction delays?", "top_k": 4 }
```
Returns: `{ query, retrieved_chunks: [{id, source, text, score}], answer }`

### `POST /build`
Rebuild the FAISS index from documents.
```json
{ "docs_dir": "data/documents" }
```

### `GET /health`
Check backend + index status.

---

## 📝 License

MIT — free to use, modify, and submit.