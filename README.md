# LLM RAG Pipeline — Document Intelligence Platform

A production-grade Retrieval-Augmented Generation (RAG) system that ingests documents (PDFs, web pages, text files), chunks and embeds them into a FAISS vector store, and serves an intelligent Q&A API powered by an LLM. Supports multi-turn conversations, source citations, and streaming responses.

## Architecture

```
[Document Ingestion]
  PDF / HTML / TXT / CSV
         |
  [Chunking & Cleaning]
  RecursiveTextSplitter
         |
  [Embedding]              → [FAISS Vector Store]
  OpenAI / HuggingFace                |
                          [Semantic Retrieval]
                                      |
                             [LLM Generation]
                           GPT-4o / Llama / Mistral
                                      |
                          [FastAPI Streaming API]
                                      |
                    [Redis Conversation Memory Cache]
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM Orchestration | LangChain 0.1.x |
| Embeddings | OpenAI `text-embedding-3-small` (or HuggingFace BAAI/bge-base) |
| Vector Store | FAISS (local) / Pinecone (cloud) |
| LLM | GPT-4o-mini / Ollama (local) |
| API | FastAPI + Server-Sent Events (streaming) |
| Memory | Redis (conversation history) |
| Reranking | Cohere Reranker / Cross-encoder |
| Containerization | Docker Compose |
| Testing | pytest + pytest-asyncio |

## Project Structure

```
rag-pipeline/
├── src/
│   ├── ingestion/     # Document loaders, chunking, embedding, indexing
│   ├── retrieval/     # Retriever, reranker, context builder
│   └── api/           # FastAPI endpoints + streaming
├── data/
│   └── sample_docs/   # Sample documents for demo
├── infra/             # Docker Compose + Redis config
└── tests/             # Unit + integration tests
```

## Quickstart

### Option A: OpenAI (Cloud)
```bash
# 1. Set your API key
export OPENAI_API_KEY=sk-...

# 2. Start dependencies (Redis)
cd infra && docker-compose up -d

# 3. Install dependencies
pip install -r requirements.txt

# 4. Ingest sample documents
python src/ingestion/ingest.py --source data/sample_docs/

# 5. Start the API
uvicorn src.api.app:app --reload --port 8000
```

### Option B: Local LLM with Ollama (Free)
```bash
# Install Ollama and pull a model
ollama pull mistral

export USE_LOCAL_LLM=true
export OLLAMA_MODEL=mistral
python src/ingestion/ingest.py --source data/sample_docs/
uvicorn src.api.app:app --reload --port 8000
```

## API Examples

```bash
# Ask a question
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "user123", "question": "What are the main data architecture patterns?"}'

# Stream a response
curl -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"session_id": "user123", "question": "Explain the medallion architecture"}'

# Ingest a URL
curl -X POST http://localhost:8000/ingest/url \
  -d '{"url": "https://docs.delta.io/latest/delta-intro.html"}'
```

## Key Features

- **Hybrid search**: semantic (vector) + keyword (BM25) with RRF fusion
- **Conversation memory**: multi-turn Q&A with Redis-backed history
- **Source citations**: every answer includes source document references
- **Streaming responses**: token-by-token SSE streaming
- **Self-querying**: metadata-filtered retrieval
- **Reranking**: Cohere/cross-encoder reranking for precision
- **Document deduplication**: SHA-256 hash-based dedup on ingestion
