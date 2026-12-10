"""Application configuration loaded from environment variables and a ``.env`` file."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the RAG service.

    Values are read from environment variables (case-insensitive) or from the
    ``/.env`` file. Override them via a local ``.env`` file or real environment
    variables when deploying.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "qwen4:35b-a3b-q4_K_M"
    EMBEDDING_MODEL: str = "qwen3-embedding:0.6b"
    OLLAMA_TIMEOUT: float = 120.0
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    TOP_K: int = 4
    FAISS_INDEX_PATH: str = "./data/faiss_index"
    LOG_LEVEL: str = "INFO"


settings = Settings()
