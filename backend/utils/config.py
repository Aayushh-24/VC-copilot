"""
VC Copilot – Configuration Settings
Uses pydantic-settings for environment-based config management.
"""

import os
from typing import List
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # App
    APP_NAME: str = "VC Copilot"
    VERSION: str = "1.0.0"
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    DEBUG: bool = os.getenv("DEBUG", "true").lower() == "true"

    # API Keys
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    HUGGINGFACE_TOKEN: str = os.getenv("HUGGINGFACE_TOKEN", "")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")  # Optional fallback

    # Vector Database
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./data/embeddings/chroma_db")
    CHROMA_COLLECTION_NAME: str = "vc_documents"

    # Embedding Model
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384

    # LLM Configuration
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "anthropic")  # anthropic | huggingface | openai
    ANTHROPIC_MODEL: str = "claude-3-5-haiku-20241022"
    HF_MODEL_NAME: str = "microsoft/phi-2"
    FINETUNED_MODEL_PATH: str = "./models/finetuned/vc_copilot_lora"

    # RAG Settings
    TOP_K_CHUNKS: int = 5
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64
    MAX_CONTEXT_TOKENS: int = 4096

    # Neo4j Knowledge Graph
    NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER: str = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "vccopilot123")
    NEO4J_ENABLED: bool = os.getenv("NEO4J_ENABLED", "false").lower() == "true"

    # File Upload
    MAX_UPLOAD_SIZE_MB: int = 50
    UPLOAD_DIR: str = "./data/raw/uploads"
    ALLOWED_EXTENSIONS: List[str] = [".pdf", ".txt", ".md"]

    # CORS
    ALLOWED_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:8501",
        "http://localhost:5173",
        "*",
    ]

    # Fine-tuning
    FINETUNE_EPOCHS: int = 3
    FINETUNE_BATCH_SIZE: int = 4
    FINETUNE_LR: float = 2e-4
    LORA_RANK: int = 16
    LORA_ALPHA: int = 32
    LORA_DROPOUT: float = 0.05

    # Evaluation
    EVAL_SIMILARITY_THRESHOLD: float = 0.7
    RAGAS_ENABLED: bool = False

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = "./logs/vc_copilot.log"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
