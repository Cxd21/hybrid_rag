from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # LLM Provider
    openai_api_key: str = ""
    llm_model: str = "gpt-4o-mini"

    # Embeddings & Reranker
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Vector Database (Qdrant)
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "financial_reports"

    # App Settings
    app_env: str = "development"
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()