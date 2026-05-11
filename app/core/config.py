import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # LLM Settings
    LLM_PROVIDER: str = "ollama"  # Options: ollama, openai, groq
    OPENAI_API_KEY: str | None = None
    GROQ_API_KEY: str | None = None
    OLLAMA_MODEL: str = "llama3"  # or qwen2.5:1.5b
    
    # VectorDB and File Settings
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    UPLOAD_DIR: str = "./data/uploads"
    
    # Retrieval Settings
    CHUNK_SIZE: int = 700
    CHUNK_OVERLAP: int = 100
    DENSE_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

settings = Settings()

# Ensure required directories exist at startup
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
