"""
FastAPI server — serves RAG API + frontend static files
Run: uvicorn api:app --host 0.0.0.0 --port 7860
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import threading
import os
from pathlib import Path
from rag_pipeline import load_index, rag_query, build_index, load_documents, save_index, TOP_K

app = FastAPI(title="Mini RAG API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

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
        print("No index found — attempting to build from documents...")
        try:
            chunks = load_documents()
            if chunks:
                index, chunks = build_index(chunks)
                save_index(index, chunks)
                _index, _chunks = index, chunks
                print(f"Index built: {_index.ntotal} vectors")
            else:
                print("No documents found in data/documents/")
        except Exception as e:
            print(f"Could not build index: {e}")


class QueryRequest(BaseModel):
    query: str
    top_k: int = TOP_K


class BuildRequest(BaseModel):
    docs_dir: str = "data/documents"


@app.post("/query")
def query_endpoint(req: QueryRequest):
    global _index, _chunks
    if _index is None:
        raise HTTPException(status_code=503, detail="Index not loaded.")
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
    return {"status": "ok", "chunks_indexed": len(chunks)}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "index_loaded": _index is not None,
        "total_chunks": len(_chunks) if _chunks else 0,
    }


# ── Serve frontend static files ──────────────────────
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")

    @app.get("/")
    def serve_frontend():
        return FileResponse(str(frontend_path / "index.html"))