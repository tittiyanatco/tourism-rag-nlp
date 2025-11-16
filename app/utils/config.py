from typing import Literal, Optional, List
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    # ---- Providers ----
    api_provider: Literal["anthropic", "openrouter", "openai"] = "openai"
    anthropic_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None

    # ---- Models ----
    # รับค่าได้ทั้ง AGENT_MODEL ปกติ และเผื่อคนเผลอตั้ง OPENAI_MODEL ไว้
    agent_model: str = Field(
        default="gpt-4o",
        validation_alias="openai_model"   # ถ้าใน env มี OPENAI_MODEL จะ map มาที่นี่
    )
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    embedding_dim: int = 768

    # ---- OpenSearch ----
    opensearch_host: str = "localhost"
    opensearch_port: int = 9200
    opensearch_user: str = "admin"
    opensearch_password: str = "admin"
    opensearch_scheme: str = "http"
    opensearch_index_name: str = "thai_tourism_full"

    # ---- API ----
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    cors_origins: List[str] = ["http://localhost:3000", "http://localhost:8501"]

    # ---- MCP ----
    mcp_host: str = "localhost"
    mcp_port: int = 8001

    # ---- App ----
    log_level: str = "INFO"
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k_retrieval: int = 10
    top_k_rerank: int = 5
    max_tokens: int = 4096

    # ---- Flags ----
    enable_reranking: bool = True
    enable_query_expansion: bool = True
    enable_caching: bool = False

    # Pydantic v2 config (แทน class Config)
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",   # กัน error extra_forbidden
    )

settings = Settings()

def get_api_key() -> str:
    provider = settings.api_provider.lower()
    if provider == "openrouter":
        if not settings.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY not set in environment")
        return settings.openrouter_api_key
    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY not set in environment")
        return settings.openai_api_key
    if not settings.anthropic_api_key:
        raise ValueError("ANTHROPIC_API_KEY not set in environment")
    return settings.anthropic_api_key

def get_base_url() -> Optional[str]:
    return "https://openrouter.ai/api/v1" if settings.api_provider.lower() == "openrouter" else None
