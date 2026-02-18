"""
app.py
------
FastAPI application for the RAG Q&A system.

Endpoints:
  POST /chat          — single-turn Q&A
  POST /chat/stream   — streaming Q&A with SSE
  POST /ingest/file   — upload and ingest a document
  POST /ingest/url    — ingest from a URL
  GET  /health        — health check
  GET  /stats         — index statistics
  DELETE /session/{id} — clear conversation history
"""

import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

import redis
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.schema import HumanMessage, AIMessage
from langchain_community.vectorstores import FAISS
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src/ingestion"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src/retrieval"))

from config import EmbeddingConfig, LLMConfig, RedisConfig, VectorStoreConfig
from retriever import HybridRetriever, build_context, rerank_with_crossencoder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

_state: dict = {}

SYSTEM_PROMPT = """You are an expert data engineering assistant with deep knowledge of
data architecture, streaming systems, ML pipelines, and cloud platforms.

Answer the user's question based ONLY on the provided context. If the context
doesn't contain enough information to answer the question, say so clearly.
Always cite the source documents you used.

Context:
{context}

Conversation history:
{chat_history}
"""


# ---------------------------------------------------------------------------
# LLM Loader
# ---------------------------------------------------------------------------


def load_llm():
    if LLMConfig.USE_LOCAL:
        from langchain_community.llms import Ollama
        logger.info("Using Ollama: %s", LLMConfig.OLLAMA_MODEL)
        return Ollama(
            base_url=LLMConfig.OLLAMA_BASE_URL,
            model=LLMConfig.OLLAMA_MODEL,
            temperature=LLMConfig.TEMPERATURE,
        )
    else:
        from langchain_openai import ChatOpenAI
        logger.info("Using OpenAI: %s", LLMConfig.OPENAI_MODEL)
        return ChatOpenAI(
            model=LLMConfig.OPENAI_MODEL,
            temperature=LLMConfig.TEMPERATURE,
            max_tokens=LLMConfig.MAX_TOKENS,
            streaming=True,
        )


def load_embeddings():
    use_local = os.getenv("USE_LOCAL_EMBEDDINGS", "false").lower() == "true"
    if use_local:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name=EmbeddingConfig.HF_MODEL)
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=EmbeddingConfig.OPENAI_MODEL)


def load_vectorstore() -> Optional[FAISS]:
    index_path = VectorStoreConfig.FAISS_INDEX_PATH
    if not os.path.exists(index_path):
        logger.warning("FAISS index not found at %s. Run ingestion first.", index_path)
        return None
    embeddings = load_embeddings()
    vs = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    logger.info("FAISS index loaded from %s", index_path)
    return vs


# ---------------------------------------------------------------------------
# Redis conversation memory
# ---------------------------------------------------------------------------


def get_redis_client() -> redis.Redis:
    return redis.Redis(
        host=RedisConfig.HOST,
        port=RedisConfig.PORT,
        db=RedisConfig.DB,
        decode_responses=True,
    )


def get_chat_history(session_id: str) -> list:
    try:
        client = get_redis_client()
        raw = client.get(f"chat_history:{session_id}")
        if not raw:
            return []
        history = json.loads(raw)
        messages = []
        for msg in history[-RedisConfig.MAX_HISTORY_MESSAGES:]:
            if msg["role"] == "human":
                messages.append(HumanMessage(content=msg["content"]))
            else:
                messages.append(AIMessage(content=msg["content"]))
        return messages
    except Exception as exc:
        logger.warning("Redis unavailable: %s. Using in-memory history.", exc)
        return _state.get(f"mem_{session_id}", [])


def save_to_history(session_id: str, question: str, answer: str):
    try:
        client = get_redis_client()
        key = f"chat_history:{session_id}"
        raw = client.get(key)
        history = json.loads(raw) if raw else []
        history.append({"role": "human", "content": question})
        history.append({"role": "ai", "content": answer})
        # Keep last N messages
        history = history[-RedisConfig.MAX_HISTORY_MESSAGES * 2:]
        client.setex(key, RedisConfig.HISTORY_TTL, json.dumps(history))
    except Exception:
        # Fallback: in-memory
        mem = _state.get(f"mem_{session_id}", [])
        mem.extend([
            HumanMessage(content=question),
            AIMessage(content=answer),
        ])
        _state[f"mem_{session_id}"] = mem[-RedisConfig.MAX_HISTORY_MESSAGES * 2:]


# ---------------------------------------------------------------------------
# App lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["vectorstore"] = load_vectorstore()
    _state["llm"] = load_llm()
    if _state["vectorstore"]:
        # Pre-fetch all doc store documents for BM25
        try:
            all_docs = list(_state["vectorstore"].docstore._dict.values())
            _state["retriever"] = HybridRetriever(
                vectorstore=_state["vectorstore"],
                documents=all_docs,
            )
        except Exception as exc:
            logger.warning("Could not build hybrid retriever: %s. Using dense only.", exc)
    yield
    _state.clear()


app = FastAPI(
    title="RAG Document Intelligence API",
    description="LLM-powered Q&A over your documents with hybrid search and citations",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Unique user/session identifier")
    question: str = Field(..., min_length=3, description="User's question")
    top_k: Optional[int] = Field(None, description="Override default number of retrieved docs")
    use_reranker: bool = Field(False, description="Enable cross-encoder reranking")

    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "user_abc123",
                "question": "What is the medallion architecture in Delta Lake?",
            }
        }


class ChatResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    citations: list[dict]
    latency_ms: float
    model: str


class IngestURLRequest(BaseModel):
    url: str
    chunk_size: int = 1000
    chunk_overlap: int = 200


class StatsResponse(BaseModel):
    index_loaded: bool
    document_count: int
    index_path: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", tags=["ops"])
def health():
    return {
        "status": "healthy",
        "index_loaded": _state.get("vectorstore") is not None,
        "llm_loaded": _state.get("llm") is not None,
    }


@app.get("/stats", response_model=StatsResponse, tags=["ops"])
def stats():
    vs = _state.get("vectorstore")
    count = len(vs.docstore._dict) if vs else 0
    return StatsResponse(
        index_loaded=vs is not None,
        document_count=count,
        index_path=VectorStoreConfig.FAISS_INDEX_PATH,
    )


@app.delete("/session/{session_id}", tags=["session"])
def clear_session(session_id: str):
    try:
        client = get_redis_client()
        client.delete(f"chat_history:{session_id}")
    except Exception:
        _state.pop(f"mem_{session_id}", None)
    return {"message": f"Session {session_id} cleared"}


@app.post("/chat", response_model=ChatResponse, tags=["inference"])
def chat(request: ChatRequest):
    vs: Optional[FAISS] = _state.get("vectorstore")
    if not vs:
        raise HTTPException(status_code=503, detail="Vector store not loaded. Run ingestion first.")

    llm = _state["llm"]
    start = time.perf_counter()

    # Retrieve
    retriever = _state.get("retriever")
    if retriever:
        docs = retriever.retrieve(request.question, )
    else:
        docs = vs.similarity_search(request.question, k=request.top_k or VectorStoreConfig.TOP_K)

    if request.use_reranker:
        docs = rerank_with_crossencoder(request.question, docs)

    context, citations = build_context(docs)
    chat_history = get_chat_history(request.session_id)

    # Build prompt
    history_text = "\n".join([
        f"{'Human' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
        for m in chat_history[-6:]  # last 3 turns
    ])

    prompt = SYSTEM_PROMPT.format(context=context, chat_history=history_text)
    full_prompt = f"{prompt}\n\nHuman: {request.question}\nAI:"

    # Generate
    from langchain.schema import HumanMessage as LCHuman
    response = llm.invoke([LCHuman(content=full_prompt)])
    answer = response.content if hasattr(response, "content") else str(response)

    # Save history
    save_to_history(request.session_id, request.question, answer)

    latency = (time.perf_counter() - start) * 1000

    return ChatResponse(
        session_id=request.session_id,
        question=request.question,
        answer=answer,
        citations=citations,
        latency_ms=round(latency, 2),
        model=LLMConfig.OPENAI_MODEL if not LLMConfig.USE_LOCAL else LLMConfig.OLLAMA_MODEL,
    )


@app.post("/chat/stream", tags=["inference"])
async def chat_stream(request: ChatRequest):
    """Stream the LLM response token-by-token via SSE."""
    vs: Optional[FAISS] = _state.get("vectorstore")
    if not vs:
        raise HTTPException(status_code=503, detail="Vector store not loaded.")

    retriever = _state.get("retriever")
    if retriever:
        docs = retriever.retrieve(request.question)
    else:
        docs = vs.similarity_search(request.question, k=request.top_k or VectorStoreConfig.TOP_K)

    context, citations = build_context(docs)
    chat_history = get_chat_history(request.session_id)
    history_text = "\n".join([
        f"{'Human' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
        for m in chat_history[-6:]
    ])
    prompt = SYSTEM_PROMPT.format(context=context, chat_history=history_text)
    full_question = f"{prompt}\n\nHuman: {request.question}\nAI:"

    async def token_generator() -> AsyncGenerator[str, None]:
        from langchain.schema import HumanMessage as LCHuman
        full_response = []

        # Stream tokens
        llm = _state["llm"]
        async for chunk in llm.astream([LCHuman(content=full_question)]):
            token = chunk.content if hasattr(chunk, "content") else str(chunk)
            full_response.append(token)
            yield json.dumps({"token": token, "done": False})

        # Final message with citations
        yield json.dumps({
            "token": "",
            "done": True,
            "citations": citations,
            "full_answer": "".join(full_response),
        })

        save_to_history(request.session_id, request.question, "".join(full_response))

    return EventSourceResponse(token_generator())


@app.post("/ingest/url", tags=["ingestion"])
def ingest_url(request: IngestURLRequest):
    """Ingest a web page into the vector store."""
    sys.path.insert(0, "src/ingestion")
    from ingest import run_ingestion
    n = run_ingestion(
        url=request.url,
        chunk_size=request.chunk_size,
        chunk_overlap=request.chunk_overlap,
    )
    # Reload vector store
    _state["vectorstore"] = load_vectorstore()
    return {"message": f"Ingested {n} chunks from {request.url}"}


@app.post("/ingest/file", tags=["ingestion"])
async def ingest_file(file: UploadFile = File(...)):
    """Upload and ingest a file (PDF, TXT, MD, CSV)."""
    import tempfile
    from ingest import run_ingestion

    allowed = {".pdf", ".txt", ".md", ".csv"}
    suffix = os.path.splitext(file.filename or "")[1].lower()
    if suffix not in allowed:
        raise HTTPException(status_code=400, detail=f"File type '{suffix}' not supported. Use: {allowed}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        n = run_ingestion(source_dir=os.path.dirname(tmp_path))
        _state["vectorstore"] = load_vectorstore()
        return {"message": f"Ingested {n} chunks from {file.filename}"}
    finally:
        os.unlink(tmp_path)
