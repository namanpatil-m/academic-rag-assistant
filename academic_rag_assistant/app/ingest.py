import os
import uuid
from app.vector_store import VectorStoreService

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += (chunk_size - overlap)
    return chunks

def ingest_directory(docs_dir: str = "./data_docs"):
    vector_store = VectorStoreService()
    
    docs_to_add = []
    metas_to_add = []
    ids_to_add = []

    for root, _, files in os.walk(docs_dir):
        for file in files:
            file_path = os.path.join(root, file)
            content = ""
            
            if file.endswith(".txt") or file.endswith(".md"):
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
            elif file.endswith(".pdf"):
                try:
                    import pypdf
                    reader = pypdf.PdfReader(file_path)
                    content = "\n".join([page.extract_text() or "" for page in reader.pages])
                except Exception as e:
                    print(f"Error reading PDF {file}: {e}")
                    continue

            if content.strip():
                chunks = chunk_text(content, chunk_size=120, overlap=30)
                for idx, chunk in enumerate(chunks):
                    docs_to_add.append(chunk)
                    metas_to_add.append({
                        "source_file": file,
                        "chunk_id": idx,
                        "section": file.split(".")[0].replace("_", " ").title()
                    })
                    ids_to_add.append(f"{file}_{idx}_{str(uuid.uuid4())[:8]}")

    if docs_to_add:
        print(f"Ingesting {len(docs_to_add)} chunks into ChromaDB...")
        vector_store.add_documents(docs_to_add, metas_to_add, ids_to_add)
        print("Ingestion complete!")
    else:
        print("No documents found in data_docs/")

if __name__ == "__main__":
    ingest_directory()
