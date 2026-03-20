"""
FastAPI server — exposes the RAG pipeline over HTTP for the frontend chatbot.
Run: uvicorn api:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import threading
from rag_pipeline import load_index, rag_query, build_index, load_documents, save_index, TOP_K

app = FastAPI(title="Mini RAG API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load index once at startup
_index = None
_chunks = None
_lock = threading.Lock()


@app.on_event("startup")
def startup():
    global _index, _chunks
    try:
        _index, _chunks = load_index()
        print(f"Index loaded: {_index.ntotal} vectors")
    except FileNotFoundError:
        print("No index found — POST /build to create one, or run --build from CLI first.")


class QueryRequest(BaseModel):
    query: str
    top_k: int = TOP_K


class BuildRequest(BaseModel):
    docs_dir: str = "data/documents"


@app.post("/query")
def query_endpoint(req: QueryRequest):
    global _index, _chunks
    if _index is None:
        raise HTTPException(status_code=503, detail="Index not loaded. POST /build first.")
    with _lock:
        result = rag_query(req.query, _index, _chunks, top_k=req.top_k)
    return result


@app.post("/build")
def build_endpoint(req: BuildRequest):
    global _index, _chunks
    chunks = load_documents(req.docs_dir)
    if not chunks:
        raise HTTPException(status_code=400, detail=f"No documents found in {req.docs_dir}")
    with _lock:
        index, chunks = build_index(chunks)
        save_index(index, chunks)
        _index, _chunks = index, chunks
    return {"status": "ok", "chunks_indexed": len(chunks), "vectors": index.ntotal}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "index_loaded": _index is not None,
        "total_chunks": len(_chunks) if _chunks else 0,
    }