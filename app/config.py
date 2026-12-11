from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    auditqwen_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    auditqwen_model: str = "auditqwen:latest"
    huggingface_api_base: str = "https://router.huggingface.co/v1"
    huggingface_model: str = "abwahab07/auditqwen-4b-grpo-full-audit"
    huggingface_token: str = ""
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_path: str = "./storage/chroma"
    chroma_collection: str = "auditqwen_enterprise"
    top_k: int = 5
    chunk_size: int = 700
    chunk_overlap: int = 120
    max_context_chars: int = 14000
    request_timeout_seconds: int = 180


settings = Settings()
