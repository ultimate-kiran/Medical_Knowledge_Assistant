"""Tests for the Medical RAG Assistant API and search components."""

import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.main import app
from chains.search import hybrid_search

client = TestClient(app)


class TestAPIEndpoints:
    """Test REST API endpoints."""

    def test_root(self):
        """Test root endpoint returns HTML or service info."""
        response = client.get("/")
        assert response.status_code == 200

    def test_health(self):
        """Test health check endpoint."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "llm" in data
        assert "documents_indexed" in data

    def test_query_requires_question(self):
        """Test that query endpoint rejects empty body."""
        response = client.post("/api/v1/query", json={})
        assert response.status_code == 422  # Pydantic validation error


class TestSearchModule:
    """Test the hybrid search and Reciprocal Rank Fusion."""

    @patch('chains.search.similarity_search')
    def test_hybrid_search_empty(self, mock_similarity):
        """Test that search returns empty list when similarity search returns nothing."""
        mock_similarity.return_value = []
        results = hybrid_search("diabetic treatment", top_k=5)
        assert results == []

    @patch('chains.search.similarity_search')
    def test_hybrid_search_rrf(self, mock_similarity):
        """Test that hybrid search scores and ranks documents via Reciprocal Rank Fusion."""
        doc1 = Document(page_content="Metformin is first-line therapy for type 2 diabetes.")
        doc2 = Document(page_content="Emergency protocol for anaphylaxis is epinephrine.")
        
        # Mock vector similarity search results
        mock_similarity.return_value = [(doc1, 0.9), (doc2, 0.5)]

        results = hybrid_search("diabetes metformin", top_k=2)
        assert len(results) == 2
        
        # Verify first result is doc1 because it contains "diabetes" and "metformin"
        first_doc, score = results[0]
        assert first_doc.page_content == doc1.page_content
        assert isinstance(score, float)
