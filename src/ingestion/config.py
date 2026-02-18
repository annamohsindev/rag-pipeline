"""config.py — RAG pipeline configuration."""
import os
from dotenv import load_dotenv

load_dotenv()


class EmbeddingConfig:
    OPENAI_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    HF_MODEL: str = os.getenv("HF_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    BATCH_SIZE: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))


class VectorStoreConfig:
    FAISS_INDEX_PATH: str = os.getenv("FAISS_INDEX_PATH", "data/faiss_index")
    TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "6"))
    SCORE_THRESHOLD: float = float(os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.3"))


class LLMConfig:
    USE_LOCAL: bool = os.getenv("USE_LOCAL_LLM", "false").lower() == "true"
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "mistral")
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "1024"))
    TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))


class RedisConfig:
    HOST: str = os.getenv("REDIS_HOST", "localhost")
    PORT: int = int(os.getenv("REDIS_PORT", "6379"))
    DB: int = int(os.getenv("REDIS_DB", "0"))
    HISTORY_TTL: int = int(os.getenv("REDIS_HISTORY_TTL_SECONDS", str(60 * 60 * 4)))  # 4h
    MAX_HISTORY_MESSAGES: int = int(os.getenv("MAX_HISTORY_MESSAGES", "20"))

    @classmethod
    def url(cls) -> str:
        return f"redis://{cls.HOST}:{cls.PORT}/{cls.DB}"
