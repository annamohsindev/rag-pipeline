"""
ingest.py
---------
Document ingestion pipeline:
  1. Load documents from PDF, URL, TXT, or directory
  2. Clean and chunk with RecursiveCharacterTextSplitter
  3. Deduplicate using SHA-256 content hashing
  4. Embed with OpenAI or HuggingFace (local)
  5. Index into FAISS vector store
  6. Persist the index to disk

Usage:
    python src/ingestion/ingest.py --source data/sample_docs/
    python src/ingestion/ingest.py --url https://example.com/docs
    python src/ingestion/ingest.py --text "Some text to index..."
"""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
    CSVLoader,
)
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

from config import EmbeddingConfig, VectorStoreConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Document Loading
# ---------------------------------------------------------------------------


def load_from_directory(path: str) -> list[Document]:
    """Load all supported files from a directory recursively."""
    loaders = {
        "**/*.pdf":  PyPDFLoader,
        "**/*.txt":  TextLoader,
        "**/*.md":   TextLoader,
        "**/*.csv":  CSVLoader,
    }
    docs = []
    for glob, loader_cls in loaders.items():
        try:
            loader = DirectoryLoader(path, glob=glob, loader_cls=loader_cls, silent_errors=True)
            loaded = loader.load()
            docs.extend(loaded)
            logger.info("Loaded %d documents with pattern '%s'", len(loaded), glob)
        except Exception as exc:
            logger.warning("Failed to load '%s': %s", glob, exc)
    return docs


def load_from_url(url: str) -> list[Document]:
    """Scrape and load a web page."""
    logger.info("Loading from URL: %s", url)
    loader = WebBaseLoader(url)
    return loader.load()


def load_from_pdf(path: str) -> list[Document]:
    return PyPDFLoader(path).load()


def load_from_text(text: str, metadata: Optional[dict] = None) -> list[Document]:
    return [Document(page_content=text, metadata=metadata or {"source": "inline"})]


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def chunk_documents(
    docs: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split documents into overlapping chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info("Split %d documents into %d chunks", len(docs), len(chunks))
    return chunks


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


def deduplicate_chunks(chunks: list[Document]) -> list[Document]:
    """Remove duplicate chunks based on SHA-256 hash of content."""
    seen: set[str] = set()
    unique: list[Document] = []

    for chunk in chunks:
        content_hash = hashlib.sha256(chunk.page_content.strip().encode()).hexdigest()
        if content_hash not in seen:
            seen.add(content_hash)
            chunk.metadata["content_hash"] = content_hash
            unique.append(chunk)

    removed = len(chunks) - len(unique)
    if removed:
        logger.info("Removed %d duplicate chunks", removed)
    return unique


# ---------------------------------------------------------------------------
# Embedding & Indexing
# ---------------------------------------------------------------------------


def get_embeddings():
    """Return the configured embedding model."""
    use_local = os.getenv("USE_LOCAL_EMBEDDINGS", "false").lower() == "true"

    if use_local:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        logger.info("Using local HuggingFace embeddings: %s", EmbeddingConfig.HF_MODEL)
        return HuggingFaceEmbeddings(
            model_name=EmbeddingConfig.HF_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    else:
        from langchain_openai import OpenAIEmbeddings
        logger.info("Using OpenAI embeddings: %s", EmbeddingConfig.OPENAI_MODEL)
        return OpenAIEmbeddings(model=EmbeddingConfig.OPENAI_MODEL)


def build_or_update_index(chunks: list[Document], index_path: str) -> FAISS:
    """Create a new FAISS index or merge into an existing one."""
    embeddings = get_embeddings()
    index_dir = Path(index_path)

    if index_dir.exists():
        logger.info("Loading existing FAISS index from: %s", index_path)
        vectorstore = FAISS.load_local(
            index_path, embeddings, allow_dangerous_deserialization=True
        )
        vectorstore.add_documents(chunks)
        logger.info("Added %d new chunks to existing index", len(chunks))
    else:
        logger.info("Creating new FAISS index with %d chunks...", len(chunks))
        vectorstore = FAISS.from_documents(chunks, embeddings)

    vectorstore.save_local(index_path)
    logger.info("FAISS index saved to: %s", index_path)
    return vectorstore


def save_ingestion_manifest(chunks: list[Document], manifest_path: str = "data/ingestion_manifest.json"):
    """Track what has been ingested to avoid re-processing."""
    manifest = {}
    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
    except FileNotFoundError:
        pass

    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        if source not in manifest:
            manifest[source] = {"chunks": 0, "ingested_at": ""}
        manifest[source]["chunks"] += 1

    Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def run_ingestion(
    source_dir: Optional[str] = None,
    url: Optional[str] = None,
    text: Optional[str] = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> int:
    """
    Full ingestion pipeline. Returns number of chunks indexed.
    """
    docs: list[Document] = []

    if source_dir:
        docs = load_from_directory(source_dir)
    elif url:
        docs = load_from_url(url)
    elif text:
        docs = load_from_text(text)
    else:
        raise ValueError("Provide --source, --url, or --text")

    if not docs:
        logger.warning("No documents loaded.")
        return 0

    chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = deduplicate_chunks(chunks)

    vectorstore = build_or_update_index(chunks, VectorStoreConfig.FAISS_INDEX_PATH)
    save_ingestion_manifest(chunks)

    logger.info("Ingestion complete. %d chunks indexed.", len(chunks))
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into RAG vector store")
    parser.add_argument("--source", help="Directory of documents to ingest")
    parser.add_argument("--url", help="URL to scrape and ingest")
    parser.add_argument("--text", help="Inline text to ingest")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    args = parser.parse_args()

    n = run_ingestion(
        source_dir=args.source,
        url=args.url,
        text=args.text,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(f"Done. {n} chunks indexed.")
