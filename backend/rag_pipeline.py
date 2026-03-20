"""
Mini RAG Pipeline — Construction Marketplace AI Assistant
Uses sentence-transformers for embeddings + FAISS for vector search + OpenRouter for LLM
"""

import os
import json
import re
import numpy as np
from pathlib import Path
from typing import Optional
import faiss
from sentence_transformers import SentenceTransformer
import requests

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "meta-llama/llama-3.3-70b-instruct:free" # Free tier model

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # lightweight, fast, good quality
CHUNK_SIZE = 400          # characters per chunk
CHUNK_OVERLAP = 80        # overlap between consecutive chunks
TOP_K = 4                 # number of chunks to retrieve per query
INDEX_PATH = Path("data/faiss.index")
METADATA_PATH = Path("data/chunks_metadata.json")


# ─────────────────────────────────────────────
# 1. Document Chunking
# ─────────────────────────────────────────────
def chunk_text(text: str, source: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Split a document into overlapping character-level chunks."""
    text = re.sub(r'\s+', ' ', text).strip()
    chunks = []
    start = 0
    chunk_id = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append({
                "id": f"{source}_{chunk_id}",
                "source": source,
                "text": chunk_text,
                "start_char": start,
            })
            chunk_id += 1
        start += chunk_size - overlap
    return chunks


def load_documents(docs_dir: str = "data/documents") -> list[dict]:
    """Load all .txt and .pdf documents from the docs directory."""
    docs_path = Path(docs_dir)
    all_chunks = []

    for filepath in sorted(docs_path.glob("*")):
        text = ""
        if filepath.suffix == ".txt":
            text = filepath.read_text(encoding="utf-8", errors="ignore")
        elif filepath.suffix == ".pdf":
            try:
                from pypdf import PdfReader
                reader = PdfReader(str(filepath))
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
            except Exception as e:
                print(f"  [warn] Could not read {filepath.name}: {e}")
                continue
        else:
            continue

        if text.strip():
            chunks = chunk_text(text, source=filepath.stem)
            all_chunks.extend(chunks)
            print(f"  ✓ {filepath.name}: {len(chunks)} chunks")

    return all_chunks


# ─────────────────────────────────────────────
# 2. Embedding + FAISS Index
# ─────────────────────────────────────────────
_embedder: Optional[SentenceTransformer] = None

def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        print(f"Loading embedding model: {EMBEDDING_MODEL_NAME} ...")
        _embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedder


def build_index(chunks: list[dict]) -> tuple[faiss.Index, list[dict]]:
    """Embed all chunks and build a FAISS flat-L2 index."""
    embedder = get_embedder()
    texts = [c["text"] for c in chunks]
    print(f"Embedding {len(texts)} chunks ...")
    embeddings = embedder.encode(texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True)
    
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # inner-product = cosine sim on normalized vectors
    index.add(embeddings.astype("float32"))
    return index, chunks


def save_index(index: faiss.Index, chunks: list[dict]):
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    METADATA_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"Saved index ({index.ntotal} vectors) → {INDEX_PATH}")


def load_index() -> tuple[faiss.Index, list[dict]]:
    if not INDEX_PATH.exists():
        raise FileNotFoundError("No FAISS index found. Run `python rag_pipeline.py --build` first.")
    index = faiss.read_index(str(INDEX_PATH))
    chunks = json.loads(METADATA_PATH.read_text(encoding='utf-8'))
    print(f"Loaded index: {index.ntotal} vectors, {len(chunks)} chunks")
    return index, chunks


# ─────────────────────────────────────────────
# 3. Semantic Retrieval
# ─────────────────────────────────────────────
def retrieve(query: str, index: faiss.Index, chunks: list[dict], top_k: int = TOP_K) -> list[dict]:
    """Return top-k chunks most semantically similar to the query."""
    embedder = get_embedder()
    q_vec = embedder.encode([query], normalize_embeddings=True).astype("float32")
    scores, indices = index.search(q_vec, top_k)
    
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        chunk = dict(chunks[idx])
        chunk["score"] = float(score)
        results.append(chunk)
    return results


# ─────────────────────────────────────────────
# 4. LLM Answer Generation (OpenRouter)
# ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert AI assistant for a construction marketplace.
You MUST answer questions ONLY using the provided document context below.
Do NOT use any outside knowledge or make up information.
If the context does not contain enough information to answer the question, say:
"I could not find relevant information in the provided documents."

Be concise, accurate, and professional."""


def generate_answer(query: str, context_chunks: list[dict], api_key: str = OPENROUTER_API_KEY) -> str:
    """Generate a grounded answer using the LLM with retrieved context."""
    if not api_key:
        return "[Error] OPENROUTER_API_KEY is not set. Please set it in your environment."

    context_text = "\n\n---\n\n".join(
        f"[Source: {c['source']} | Chunk {c['id']}]\n{c['text']}"
        for c in context_chunks
    )

    user_message = f"""Context Documents:
{context_text}

---
Question: {query}

Answer strictly based on the context above:"""

    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        "temperature": 0.2,
        "max_tokens": 600,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/your-repo/mini-rag",
    }

    try:
        resp = requests.post(OPENROUTER_BASE_URL, json=payload, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except requests.exceptions.HTTPError as e:
        return f"[LLM Error] HTTP {resp.status_code}: {resp.text}"
    except Exception as e:
        return f"[LLM Error] {str(e)}"


# ─────────────────────────────────────────────
# 5. Full RAG Query
# ─────────────────────────────────────────────
def rag_query(query: str, index: faiss.Index, chunks: list[dict], top_k: int = TOP_K) -> dict:
    """End-to-end RAG: retrieve + generate. Returns full transparent output."""
    retrieved = retrieve(query, index, chunks, top_k=top_k)
    answer = generate_answer(query, retrieved)
    return {
        "query": query,
        "retrieved_chunks": retrieved,
        "answer": answer,
    }


# ─────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Mini RAG Pipeline")
    parser.add_argument("--build", action="store_true", help="Build FAISS index from documents in data/documents/")
    parser.add_argument("--query", type=str, help="Ask a question")
    args = parser.parse_args()

    if args.build:
        print("\n=== Building Index ===")
        chunks = load_documents()
        if not chunks:
            print("No documents found in data/documents/. Add .txt or .pdf files there.")
        else:
            index, chunks = build_index(chunks)
            save_index(index, chunks)
            print(f"\nDone! {len(chunks)} total chunks indexed.")

    elif args.query:
        print("\n=== RAG Query ===")
        index, chunks = load_index()
        result = rag_query(args.query, index, chunks)

        print(f"\nQuery: {result['query']}\n")
        print("─" * 60)
        print("Retrieved Context:")
        for i, chunk in enumerate(result["retrieved_chunks"], 1):
            print(f"\n[Chunk {i} | Source: {chunk['source']} | Score: {chunk['score']:.4f}]")
            print(chunk["text"][:300] + ("..." if len(chunk["text"]) > 300 else ""))
        print("\n" + "─" * 60)
        print("Answer:\n")
        print(result["answer"])
    else:
        parser.print_help()