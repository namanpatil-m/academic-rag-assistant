from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from app.rag_engine import RAGEngine
from app.vector_store import VectorStoreService
from app.config import settings

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Enterprise-grade RAG backend with an interactive web UI."
)

rag_engine = RAGEngine()
vector_store = VectorStoreService()

class QueryRequest(BaseModel):
    query: str = Field(..., example="What is the minimum CGPA eligibility for Tier-1 placement companies?")
    top_k: int = Field(3, ge=1, le=10, example=3)

class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: list[dict]
    confidence_score: float

@app.post("/api/v1/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query string cannot be empty.")
    return rag_engine.answer_query(query=request.query, top_k=request.top_k)

@app.get("/api/v1/health")
def health_check():
    return {
        "status": "healthy",
        "total_documents_indexed": vector_store.get_collection_count()
    }

# --- Built-in Modern Web Chat Interface ---
@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Academic & Placement RAG Assistant</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
        <style>
            * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', sans-serif; }
            body { background: #0f172a; color: #f8fafc; display: flex; justify-content: center; height: 100vh; }
            .chat-container { width: 100%; max-width: 850px; display: flex; flex-direction: column; height: 100vh; padding: 20px; }
            .header { padding: 16px 20px; background: #1e293b; border-radius: 12px; margin-bottom: 15px; display: flex; justify-content: space-between; align-items: center; border: 1px solid #334155; }
            .header h1 { font-size: 1.15rem; font-weight: 600; color: #38bdf8; }
            .badge { background: #0284c7; color: white; padding: 4px 10px; border-radius: 20px; font-size: 0.75rem; font-weight: 500; }
            .messages-box { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 14px; padding-right: 8px; margin-bottom: 15px; }
            .msg { max-width: 80%; padding: 14px 18px; border-radius: 14px; font-size: 0.95rem; line-height: 1.5; word-wrap: break-word; }
            .msg.user { align-self: flex-end; background: #2563eb; color: white; border-bottom-right-radius: 4px; }
            .msg.bot { align-self: flex-start; background: #1e293b; color: #e2e8f0; border-bottom-left-radius: 4px; border: 1px solid #334155; }
            .meta-box { margin-top: 10px; padding-top: 8px; border-top: 1px solid #334155; font-size: 0.8rem; color: #94a3b8; }
            .source-tag { display: inline-block; background: #0f172a; border: 1px solid #475569; padding: 2px 8px; border-radius: 6px; margin-top: 4px; margin-right: 4px; color: #38bdf8; font-size: 0.75rem; }
            .input-box { display: flex; gap: 10px; background: #1e293b; padding: 10px; border-radius: 12px; border: 1px solid #334155; }
            input { flex: 1; background: transparent; border: none; outline: none; color: white; font-size: 0.95rem; padding: 8px 12px; }
            input::placeholder { color: #64748b; }
            button { background: #0284c7; color: white; border: none; padding: 10px 22px; border-radius: 8px; font-weight: 600; cursor: pointer; transition: background 0.2s; }
            button:hover { background: #0369a1; }
            button:disabled { background: #475569; cursor: not-allowed; }
            .suggestions { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }
            .chip { background: #1e293b; border: 1px solid #334155; color: #94a3b8; padding: 6px 12px; border-radius: 20px; font-size: 0.8rem; cursor: pointer; transition: 0.2s; }
            .chip:hover { border-color: #38bdf8; color: #f8fafc; }
        </style>
    </head>
    <body>
        <div class="chat-container">
            <div class="header">
                <h1>🎓 Academic & Placement AI Assistant</h1>
                <span class="badge">RAG Powered</span>
            </div>

            <div class="suggestions">
                <span class="chip" onclick="quickAsk(this)">Super Dream package requirements?</span>
                <span class="chip" onclick="quickAsk(this)">What is the exam attendance policy?</span>
                <span class="chip" onclick="quickAsk(this)">Major capstone project guidelines?</span>
            </div>

            <div class="messages-box" id="chat">
                <div class="msg bot">
                    Hello! Ask me any questions regarding campus placement policies, grading criteria, or academic curriculum guidelines.
                </div>
            </div>

            <form class="input-box" id="form" onsubmit="sendQuery(event)">
                <input type="text" id="userInput" placeholder="Ask a question about placement or academics..." autocomplete="off">
                <button type="submit" id="submitBtn">Send</button>
            </form>
        </div>

        <script>
            const chat = document.getElementById('chat');
            const input = document.getElementById('userInput');
            const btn = document.getElementById('submitBtn');

            function quickAsk(element) {
                input.value = element.innerText;
                document.getElementById('form').dispatchEvent(new Event('submit'));
            }

            async function sendQuery(e) {
                e.preventDefault();
                const q = input.value.trim();
                if (!q) return;

                // User message
                chat.innerHTML += `<div class="msg user">${q}</div>`;
                input.value = '';
                btn.disabled = true;

                // Temporary loading message
                const tempId = 'bot-' + Date.now();
                chat.innerHTML += `<div class="msg bot" id="${tempId}">Searching documents...</div>`;
                chat.scrollTop = chat.scrollHeight;

                try {
                    const res = await fetch('/api/v1/query', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ query: q, top_k: 3 })
                    });
                    const data = await res.json();
                    
                    let sourcesHtml = '';
                    if (data.sources && data.sources.length > 0) {
                        sourcesHtml = '<div class="meta-box"><strong>Sources:</strong><br>' + 
                            data.sources.map(s => `<span class="source-tag">📄 ${s.source_file} (${s.section})</span>`).join('') +
                            `<div style="margin-top: 4px;">Confidence: <strong>${Math.round(data.confidence_score * 100)}%</strong></div></div>`;
                    }

                    document.getElementById(tempId).innerHTML = data.answer.replace(/\\n/g, '<br>') + sourcesHtml;
                } catch (err) {
                    document.getElementById(tempId).innerText = "Error querying knowledge base. Please verify the server is running.";
                }

                btn.disabled = false;
                chat.scrollTop = chat.scrollHeight;
            }
        </script>
    </body>
    </html>
    """