"""Hybrid search — vector + BM25 with reciprocal rank fusion."""

import logging
from typing import Optional

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.config import get_settings
from tools.vectorstore import similarity_search

logger = logging.getLogger(__name__)


def hybrid_search(query: str, top_k: int = 5, collection_name: Optional[str] = None):
    """Combine vector search + BM25 keyword search."""
    # Vector search
    vector_results = similarity_search(query, top_k=top_k * 2, collection_name=collection_name)

    if not vector_results:
        return []

    # BM25 over the retrieved docs
    docs = [doc for doc, _ in vector_results]
    tokenized = [d.page_content.lower().split() for d in docs]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(query.lower().split())

    # RRF fusion
    doc_scores = {}
    k = 60
    for rank, (doc, score) in enumerate(vector_results):
        key = doc.page_content[:80]
        rrf = 0.5 * (1 / (k + rank + 1))
        doc_scores[key] = (doc, rrf)

    for rank, (doc, bm25_score) in enumerate(sorted(zip(docs, bm25_scores), key=lambda x: x[1], reverse=True)):
        key = doc.page_content[:80]
        rrf = 0.5 * (1 / (k + rank + 1))
        if key in doc_scores:
            existing_doc, existing_score = doc_scores[key]
            doc_scores[key] = (doc, existing_score + rrf)
        else:
            doc_scores[key] = (doc, rrf)

    fused = sorted(doc_scores.values(), key=lambda x: x[1], reverse=True)
    return fused[:top_k]
