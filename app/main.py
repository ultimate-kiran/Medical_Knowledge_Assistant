"""FastAPI entry point — Medical RAG Assistant."""

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.routes import router
from chains.ingestion import ingest_sample_docs
from tools.vectorstore import get_doc_count

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s | %(name)-30s | %(levelname)-8s | %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Medical Knowledge Assistant",
    description="Agentic RAG system for medical knowledge — powered by LangGraph, ChromaDB, and Groq.",
    version="1.0.0", docs_url="/docs",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

STATIC_DIR = Path(__file__).parent.parent / "static"


@app.get("/", include_in_schema=False)
async def root():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index), media_type="text/html")
    return {"service": "Medical Knowledge Assistant", "docs": "/docs"}


app.include_router(router)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.on_event("startup")
async def startup():
    settings = get_settings()
    logger.info(f"Starting Medical RAG Assistant")
    logger.info(f"LLM: {settings.llm_provider}/{settings.model_name}")

    # Auto-ingest sample docs if collection is empty
    count = get_doc_count()
    if count == 0:
        logger.info("Knowledge base empty — ingesting sample medical documents...")
        docs, chunks = ingest_sample_docs()
        logger.info(f"Ingested {docs} docs → {chunks} chunks")
    else:
        logger.info(f"Knowledge base has {count} indexed chunks")


if __name__ == "__main__":
    import uvicorn
    s = get_settings()
    uvicorn.run("app.main:app", host=s.api_host, port=s.api_port, reload=s.debug)
