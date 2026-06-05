"""Document ingestion — load, chunk, and index into ChromaDB."""

import logging
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.config import get_settings
from tools.vectorstore import add_documents

logger = logging.getLogger(__name__)


def get_splitter() -> RecursiveCharacterTextSplitter:
    s = get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def load_file(file_path: str) -> list[Document]:
    ext = Path(file_path).suffix.lower()
    try:
        if ext == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(file_path)
            docs = []
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    docs.append(Document(page_content=text, metadata={"source": Path(file_path).name, "page": i + 1}))
            return docs
        elif ext in {".txt", ".md"}:
            text = Path(file_path).read_text(encoding="utf-8")
            if text.strip():
                return [Document(page_content=text, metadata={"source": Path(file_path).name})]
        return []
    except Exception as e:
        logger.error(f"Failed to load {file_path}: {e}")
        return []


def ingest_files(file_paths: list[str], collection_name: Optional[str] = None) -> tuple[int, int]:
    splitter = get_splitter()
    all_chunks = []
    docs_ok = 0
    for fp in file_paths:
        docs = load_file(fp)
        if docs:
            chunks = splitter.split_documents(docs)
            all_chunks.extend(chunks)
            docs_ok += 1
    if all_chunks:
        add_documents(all_chunks, collection_name)
    return docs_ok, len(all_chunks)


def ingest_sample_docs():
    """Ingest the bundled sample medical documents."""
    sample_dir = Path(__file__).parent.parent / "sample_docs"
    if not sample_dir.exists():
        logger.warning("No sample_docs directory found")
        return 0, 0
    files = list(sample_dir.glob("*.txt")) + list(sample_dir.glob("*.pdf"))
    if not files:
        return 0, 0
    logger.info(f"Ingesting {len(files)} sample medical documents...")
    return ingest_files([str(f) for f in files])
