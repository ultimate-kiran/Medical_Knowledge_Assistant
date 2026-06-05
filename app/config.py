"""Configuration for the Medical RAG Assistant."""

from functools import lru_cache
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    llm_provider: str = Field(default="groq")
    groq_api_key: str = Field(default="")
    openai_api_key: str = Field(default="")
    model_name: str = Field(default="llama-3.1-8b-instant")
    temperature: float = Field(default=0.1)
    max_tokens: int = Field(default=512)

    embedding_model: str = Field(default="all-MiniLM-L6-v2")

    chroma_persist_dir: str = Field(default="./chroma_data")
    collection_name: str = Field(default="medical_knowledge")

    top_k: int = Field(default=5)
    chunk_size: int = Field(default=800)
    chunk_overlap: int = Field(default=150)

    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8001)
    debug: bool = Field(default=False)

    upload_dir: str = Field(default="./uploads")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    return Settings()
