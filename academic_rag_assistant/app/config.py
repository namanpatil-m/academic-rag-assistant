import os
from pydantic_settings import BaseSettings

class Settings:
    PROJECT_NAME: str = "Academic & Placement RAG Assistant"
    VERSION: str = "1.0.0"
    EMBEDDING_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    CHROMA_PERSIST_DIRECTORY: str = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
    COLLECTION_NAME: str = "academic_knowledge_base"
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

settings = Settings()
