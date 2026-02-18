"""
retriever.py
------------
Hybrid retrieval engine combining:
  - Dense retrieval: FAISS semantic search
  - Sparse retrieval: BM25 keyword search
  - Reciprocal Rank Fusion (RRF) to merge ranked lists
  - Optional Cohere / cross-encoder reranking
"""

import logging
import os
from typing import Optional

from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../ingestion"))
from config import VectorStoreConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenizer for BM25."""
    return text.lower().split()


def _rrf_score(rank: int, k: int = 60) -> float:
    """Reciprocal Rank Fusion score formula."""
    return 1.0 / (k + rank)


# ---------------------------------------------------------------------------
# Hybrid Retriever
# ---------------------------------------------------------------------------


class HybridRetriever:
    """
    Combines FAISS (dense) and BM25 (sparse) retrieval with RRF fusion.

    Args:
        vectorstore: Loaded FAISS vectorstore instance.
        documents:   All documents (for building BM25 index).
        top_k:       Number of results to return after fusion.
        dense_k:     Candidates to fetch from dense retriever.
        sparse_k:    Candidates to fetch from BM25.
    """

    def __init__(
        self,
        vectorstore: FAISS,
        documents: list[Document],
        top_k: int = VectorStoreConfig.TOP_K,
        dense_k: int = 20,
        sparse_k: int = 20,
    ):
        self.vectorstore = vectorstore
        self.documents = documents
        self.top_k = top_k
        self.dense_k = dense_k
        self.sparse_k = sparse_k

        # Build BM25 index
        tokenized_corpus = [_tokenize(doc.page_content) for doc in documents]
        self.bm25 = BM25Okapi(tokenized_corpus)
        logger.info("HybridRetriever initialised with %d documents", len(documents))

    def _dense_retrieve(self, query: str) -> list[tuple[Document, float]]:
        """FAISS similarity search with scores."""
        return self.vectorstore.similarity_search_with_score(query, k=self.dense_k)

    def _sparse_retrieve(self, query: str) -> list[Document]:
        """BM25 top-k retrieval."""
        tokens = _tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:self.sparse_k]
        return [self.documents[i] for i in top_indices]

    def retrieve(self, query: str, metadata_filter: Optional[dict] = None) -> list[Document]:
        """
        Retrieve top-k documents using hybrid RRF.

        Args:
            query:           User question.
            metadata_filter: Optional dict to filter by metadata fields.

        Returns:
            Ranked list of Document objects.
        """
        # Dense results
        dense_results = self._dense_retrieve(query)
        dense_docs = [doc for doc, _ in dense_results]

        # Sparse results
        sparse_docs = self._sparse_retrieve(query)

        # RRF fusion
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for rank, doc in enumerate(dense_docs):
            doc_id = doc.metadata.get("content_hash", doc.page_content[:64])
            scores[doc_id] = scores.get(doc_id, 0) + _rrf_score(rank)
            doc_map[doc_id] = doc

        for rank, doc in enumerate(sparse_docs):
            doc_id = doc.metadata.get("content_hash", doc.page_content[:64])
            scores[doc_id] = scores.get(doc_id, 0) + _rrf_score(rank)
            doc_map[doc_id] = doc

        # Sort by fused score
        ranked_ids = sorted(scores, key=lambda d: scores[d], reverse=True)
        ranked_docs = [doc_map[doc_id] for doc_id in ranked_ids]

        # Apply metadata filter if provided
        if metadata_filter:
            ranked_docs = [
                d for d in ranked_docs
                if all(d.metadata.get(k) == v for k, v in metadata_filter.items())
            ]

        result = ranked_docs[:self.top_k]
        logger.debug("Retrieved %d documents for query: '%s...'", len(result), query[:50])
        return result


# ---------------------------------------------------------------------------
# Context Builder
# ---------------------------------------------------------------------------


def build_context(docs: list[Document], max_tokens: int = 3000) -> tuple[str, list[dict]]:
    """
    Concatenate retrieved documents into a context string.
    Returns the context string and a list of source citations.
    """
    context_parts: list[str] = []
    citations: list[dict] = []
    total_chars = 0
    max_chars = max_tokens * 4  # rough chars-per-token estimate

    for i, doc in enumerate(docs):
        content = doc.page_content.strip()
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "")
        page_str = f" (page {page})" if page else ""

        entry = f"[Source {i+1}: {source}{page_str}]\n{content}"
        if total_chars + len(entry) > max_chars:
            break

        context_parts.append(entry)
        citations.append({
            "index": i + 1,
            "source": source,
            "page": page,
            "excerpt": content[:200] + "..." if len(content) > 200 else content,
        })
        total_chars += len(entry)

    return "\n\n---\n\n".join(context_parts), citations


# ---------------------------------------------------------------------------
# Reranker (optional — requires cohere or cross-encoder)
# ---------------------------------------------------------------------------


def rerank_with_crossencoder(query: str, docs: list[Document], top_k: int = 5) -> list[Document]:
    """
    Rerank documents using a cross-encoder model for higher precision.
    Requires: pip install sentence-transformers
    """
    try:
        from sentence_transformers import CrossEncoder
        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        pairs = [(query, doc.page_content) for doc in docs]
        scores = model.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:top_k]]
    except ImportError:
        logger.warning("sentence-transformers not installed. Skipping reranking.")
        return docs[:top_k]
