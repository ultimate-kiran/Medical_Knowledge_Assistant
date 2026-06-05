"""ChromaDB vector store for medical knowledge base."""

import logging
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from app.config import get_settings

logger = logging.getLogger(__name__)

_chroma_client = None
_embeddings = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        settings = get_settings()
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        logger.info(f"Loaded embedding model: {settings.embedding_model}")
    return _embeddings


def get_chroma_client() -> chromadb.ClientAPI:
    global _chroma_client
    if _chroma_client is None:
        settings = get_settings()
        _chroma_client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _chroma_client


def get_vectorstore(collection_name: Optional[str] = None) -> Chroma:
    settings = get_settings()
    return Chroma(
        client=get_chroma_client(),
        collection_name=collection_name or settings.collection_name,
        embedding_function=get_embeddings(),
    )


def add_documents(documents: list[Document], collection_name: Optional[str] = None) -> int:
    vs = get_vectorstore(collection_name)
    vs.add_documents(documents)
    logger.info(f"Added {len(documents)} chunks to '{collection_name or 'default'}'")
    return len(documents)


def similarity_search(query: str, top_k: int = 5, collection_name: Optional[str] = None):
    vs = get_vectorstore(collection_name)
    try:
        results = vs.similarity_search_with_relevance_scores(query, k=top_k)
        return results
    except Exception as e:
        logger.error(f"Search failed: {e}")
        return []


def get_doc_count(collection_name: Optional[str] = None) -> int:
    try:
        settings = get_settings()
        name = collection_name or settings.collection_name
        client = get_chroma_client()
        col = client.get_collection(name)
        return col.count()
    except Exception:
        return 0
