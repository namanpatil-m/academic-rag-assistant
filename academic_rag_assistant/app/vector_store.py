import os
import chromadb
from app.config import settings
from app.embeddings import EmbeddingManager

class VectorStoreService:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIRECTORY)
        self.collection = self.client.get_or_create_collection(
            name=settings.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        self.embedding_mgr = EmbeddingManager.get_instance()

    def add_documents(self, documents: list[str], metadatas: list[dict], ids: list[str]):
        embeddings = self.embedding_mgr.embed_texts(documents)
        self.collection.upsert(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )

    def query(self, query_text: str, n_results: int = 3, filter_metadata: dict = None):
        query_embedding = self.embedding_mgr.embed_query(query_text)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=filter_metadata if filter_metadata else None
        )
        return results

    def get_collection_count(self) -> int:
        return self.collection.count()
