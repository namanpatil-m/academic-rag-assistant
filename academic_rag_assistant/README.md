# Production Academic & Placement RAG Assistant

An enterprise-grade Retrieval-Augmented Generation (RAG) backend engineered with **FastAPI**, **ChromaDB**, and **Sentence-Transformers**.

---

## 🛠️ Architecture
- **Document Ingestion & Chunking**: Recursive token/word-based chunking with metadata tagging.
- **Dense Vector Search**: Sentence-Transformers (`all-MiniLM-L6-v2`) generating dense embeddings stored in persistent ChromaDB.
- **RESTful API**: Fast, asynchronous endpoints built on FastAPI with OpenAPI documentation.
- **Containerization**: Full Docker & Docker Compose setup.

---

## 🚀 Setup & Execution

### 1. Virtual Environment Setup
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Ingest Knowledge Base
```bash
python -m app.ingest
```

### 3. Run FastAPI Backend
```bash
uvicorn app.main:app --reload --port 8000
```
Visit the interactive Swagger API documentation at: `http://127.0.0.1:8000/docs`

---

## 🐳 Docker Deployment
```bash
docker-compose up --build
```
