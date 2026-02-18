"""
test_rag.py
-----------
Unit tests for RAG pipeline components.
No external API calls or LLMs required.
"""

import pytest
import hashlib
from unittest.mock import MagicMock, patch
from langchain.schema import Document

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src/ingestion"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src/retrieval"))


# ---------------------------------------------------------------------------
# Test: Chunking & Deduplication
# ---------------------------------------------------------------------------

class TestIngestion:
    def test_chunk_splits_long_text(self):
        from ingest import chunk_documents
        long_text = "This is a sentence. " * 200
        doc = Document(page_content=long_text, metadata={"source": "test"})
        chunks = chunk_documents([doc], chunk_size=500, chunk_overlap=50)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.page_content) <= 600  # some tolerance for splitter

    def test_chunk_preserves_metadata(self):
        from ingest import chunk_documents
        doc = Document(page_content="Hello world. " * 100, metadata={"source": "test.pdf", "page": 1})
        chunks = chunk_documents([doc])
        assert all(c.metadata.get("source") == "test.pdf" for c in chunks)

    def test_deduplication_removes_duplicates(self):
        from ingest import deduplicate_chunks
        content = "This is duplicate content."
        doc1 = Document(page_content=content, metadata={"source": "a"})
        doc2 = Document(page_content=content, metadata={"source": "b"})
        doc3 = Document(page_content="Unique content here.", metadata={"source": "c"})
        result = deduplicate_chunks([doc1, doc2, doc3])
        assert len(result) == 2

    def test_deduplication_adds_hash(self):
        from ingest import deduplicate_chunks
        doc = Document(page_content="Some content", metadata={})
        result = deduplicate_chunks([doc])
        assert "content_hash" in result[0].metadata

    def test_hash_is_sha256(self):
        from ingest import deduplicate_chunks
        content = "Test content for hashing"
        doc = Document(page_content=content, metadata={})
        result = deduplicate_chunks([doc])
        expected_hash = hashlib.sha256(content.strip().encode()).hexdigest()
        assert result[0].metadata["content_hash"] == expected_hash

    def test_empty_doc_list(self):
        from ingest import chunk_documents, deduplicate_chunks
        assert chunk_documents([]) == []
        assert deduplicate_chunks([]) == []


# ---------------------------------------------------------------------------
# Test: Context Builder
# ---------------------------------------------------------------------------

class TestContextBuilder:
    def test_build_context_returns_string_and_citations(self):
        from retriever import build_context
        docs = [
            Document(page_content="Delta Lake is an open-source storage layer.", metadata={"source": "delta_docs.pdf"}),
            Document(page_content="Kafka is a distributed streaming platform.", metadata={"source": "kafka_docs.txt"}),
        ]
        context, citations = build_context(docs)
        assert isinstance(context, str)
        assert len(citations) == 2
        assert citations[0]["source"] == "delta_docs.pdf"
        assert "Delta Lake" in context

    def test_context_truncation_at_max_tokens(self):
        from retriever import build_context
        long_content = "A" * 5000
        docs = [Document(page_content=long_content, metadata={"source": f"doc_{i}"}) for i in range(10)]
        context, citations = build_context(docs, max_tokens=500)
        # Should have fewer than 10 citations due to truncation
        assert len(citations) < 10

    def test_empty_docs_returns_empty(self):
        from retriever import build_context
        context, citations = build_context([])
        assert context == ""
        assert citations == []


# ---------------------------------------------------------------------------
# Test: RRF Scoring
# ---------------------------------------------------------------------------

class TestRRF:
    def test_rrf_score_decreases_with_rank(self):
        from retriever import _rrf_score
        scores = [_rrf_score(rank) for rank in range(10)]
        assert all(scores[i] > scores[i+1] for i in range(len(scores)-1))

    def test_rrf_score_always_positive(self):
        from retriever import _rrf_score
        for rank in range(100):
            assert _rrf_score(rank) > 0


# ---------------------------------------------------------------------------
# Test: Hybrid Retriever
# ---------------------------------------------------------------------------

class TestHybridRetriever:
    def _make_docs(self, n=10):
        topics = [
            "Delta Lake provides ACID transactions for big data.",
            "Apache Kafka is a distributed event streaming platform.",
            "MLflow tracks experiments, models and deployments.",
            "Airflow orchestrates complex data pipelines with DAGs.",
            "Spark processes large datasets in-memory with RDDs.",
            "dbt transforms data in SQL-based warehouses.",
            "FAISS enables efficient similarity search over embeddings.",
            "LangChain simplifies building LLM-powered applications.",
            "Kubernetes orchestrates containerized applications at scale.",
            "Terraform provisions cloud infrastructure as code.",
        ]
        return [
            Document(
                page_content=topics[i % len(topics)],
                metadata={"source": f"doc_{i}", "content_hash": str(i)}
            )
            for i in range(n)
        ]

    def test_retrieve_returns_documents(self):
        from retriever import HybridRetriever

        mock_vs = MagicMock()
        docs = self._make_docs()
        mock_vs.similarity_search_with_score.return_value = [(d, 0.9) for d in docs[:5]]

        retriever = HybridRetriever(vectorstore=mock_vs, documents=docs, top_k=3)
        results = retriever.retrieve("How does Delta Lake work?")

        assert len(results) <= 3
        assert all(isinstance(r, Document) for r in results)

    def test_retrieve_respects_top_k(self):
        from retriever import HybridRetriever

        mock_vs = MagicMock()
        docs = self._make_docs()
        mock_vs.similarity_search_with_score.return_value = [(d, 0.9) for d in docs]

        retriever = HybridRetriever(vectorstore=mock_vs, documents=docs, top_k=2)
        results = retriever.retrieve("streaming platforms")

        assert len(results) <= 2

    def test_metadata_filter_applied(self):
        from retriever import HybridRetriever

        mock_vs = MagicMock()
        docs = [
            Document(page_content="Delta Lake content", metadata={"source": "delta.pdf", "content_hash": "1"}),
            Document(page_content="Kafka content", metadata={"source": "kafka.pdf", "content_hash": "2"}),
        ]
        mock_vs.similarity_search_with_score.return_value = [(d, 0.9) for d in docs]

        retriever = HybridRetriever(vectorstore=mock_vs, documents=docs, top_k=5)
        results = retriever.retrieve("streaming", metadata_filter={"source": "kafka.pdf"})

        assert all(r.metadata["source"] == "kafka.pdf" for r in results)
