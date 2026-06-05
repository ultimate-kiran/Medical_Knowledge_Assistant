"""FastAPI routes for Medical RAG Assistant."""

import os
import uuid
import logging
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import get_settings
from app.models import QueryRequest, QueryResponse, SourceDoc, IngestResponse, HealthResponse
from agents.orchestrator import run_query
from chains.ingestion import ingest_files
from tools.vectorstore import get_doc_count

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["Medical RAG"])


@router.post("/query", response_model=QueryResponse)
async def ask_question(req: QueryRequest):
    """Ask a medical knowledge question."""
    try:
        result = run_query(req.question, req.session_id)
        sources = [SourceDoc(content=s["content"], source=s["source"], relevance=s["relevance"])
                   for s in result.get("sources", [])]
        return QueryResponse(
            answer=result.get("answer", ""),
            sources=sources,
            intent=result.get("intent", ""),
            strategy=result.get("strategy", ""),
            is_grounded=result.get("is_grounded", True),
            sub_queries=result.get("sub_queries", []),
            time_ms=result.get("time_ms", 0),
        )
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(500, str(e))


@router.post("/ingest", response_model=IngestResponse)
async def ingest_documents(files: list[UploadFile] = File(...)):
    """Upload medical documents to the knowledge base."""
    settings = get_settings()
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for f in files:
        ext = Path(f.filename).suffix.lower()
        if ext not in {".pdf", ".txt", ".md"}:
            raise HTTPException(400, f"Unsupported: {f.filename}. Use PDF or TXT.")
        path = upload_dir / f"{uuid.uuid4()}{ext}"
        content = await f.read()
        with open(path, "wb") as fh:
            fh.write(content)
        saved.append(str(path))

    try:
        docs, chunks = ingest_files(saved)
        return IngestResponse(message=f"Ingested {docs} document(s)", docs_processed=docs, chunks_created=chunks)
    finally:
        for p in saved:
            try: os.remove(p)
            except: pass


@router.get("/health", response_model=HealthResponse)
async def health():
    s = get_settings()
    return HealthResponse(
        status="healthy", version="1.0.0",
        llm=f"{s.llm_provider}/{s.model_name}",
        documents_indexed=get_doc_count(),
    )
