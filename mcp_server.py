"""
mcp_server.py — AutoAssist v2.3
=================================
Merges v2.2 (.env config, disk reports) with auth layer:
  - JWT auth on all /tools/ endpoints
  - SQLite database (users, chat_messages, jobs)
  - Job audit logging per user
  - All config from .env
  - Reports saved to disk, cleaned after 7 days
"""

import asyncio
import json
import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

from tara_generator        import run_tara
from hara_generator        import run_hara
from auth import init_db, get_current_user, router as auth_router, get_db

# ─────────────────────────────────────────────────────────────────
# CONFIG — all from .env
# ─────────────────────────────────────────────────────────────────

load_dotenv()

DOMAINS_PATH = os.getenv("DOMAINS_PATH", "domains")
CONFIG_PATH  = os.getenv("CONFIG_PATH",  "config.json")
STATIC_DIR   = os.getenv("STATIC_DIR",   "static")
REPORTS_DIR  = Path(os.getenv("REPORTS_DIR", "./generated_reports"))
CHAT_MODEL   = os.getenv("CHAT_MODEL",   "llama3.2:3b")
OLLAMA_HOST  = os.getenv("OLLAMA_HOST",  "http://localhost:11434")

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Token → filename map (in-memory, file is on disk)
_token_map: dict[str, str] = {}


def load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)


def load_facts(domain: str) -> dict:
    p = os.path.join(DOMAINS_PATH, domain, "facts.json")
    if not os.path.exists(p):
        return {}
    with open(p, "r") as f:
        return json.load(f)


def get_fallback_context(domain: str) -> str:
    facts = load_facts(domain)
    if not facts:
        return ""
    return (
        f"\n\n--- VERIFIED STANDARD FACTS FOR {domain.upper()} ---\n"
        + json.dumps(facts, indent=2)
    )


def get_vectorstore_path(domain: str) -> str:
    return os.path.join(DOMAINS_PATH, domain, "vectorstore")


def _clean_old_reports(days: int = 7):
    cutoff  = datetime.now() - timedelta(days=days)
    cleaned = 0
    for f in REPORTS_DIR.glob("*.docx"):
        if datetime.fromtimestamp(f.stat().st_mtime) < cutoff:
            f.unlink()
            cleaned += 1
    if cleaned:
        print(f"🧹 Cleaned {cleaned} old report(s)")


# ─────────────────────────────────────────────────────────────────
# APP INIT
# ─────────────────────────────────────────────────────────────────

app = FastAPI(title="AutoAssist", version="2.3")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm        = OllamaLLM(
    model=CHAT_MODEL,
    base_url=OLLAMA_HOST,
    temperature=0.2,
)


@app.on_event("startup")
async def startup_event():
    init_db()
    _clean_old_reports(days=7)
    report_count = len(list(REPORTS_DIR.glob("*.docx")))
    print(f"\n✅ AutoAssist v2.3 started")
    print(f"   Model:   {CHAT_MODEL}")
    print(f"   Ollama:  {OLLAMA_HOST}")
    print(f"   Reports: {REPORTS_DIR.resolve()}  ({report_count} saved)\n")


def load_vectorstore(domain: str = "cybersecurity") -> FAISS:
    return FAISS.load_local(
        get_vectorstore_path(domain), embeddings,
        allow_dangerous_deserialization=True
    )


def get_grounding(docs) -> tuple[bool, list[str]]:
    content  = " ".join([d.page_content for d in docs])
    grounded = len(content.strip()) > 200
    sources  = list(set([
        d.metadata.get("source", "unknown").split("\\")[-1]
        for d in docs
    ]))
    return grounded, sources


# ─────────────────────────────────────────────────────────────────
# JOB LOGGING
# ─────────────────────────────────────────────────────────────────

def log_job_start(user: dict, job_type: str, product_name: str) -> str:
    job_id = str(uuid.uuid4())
    conn   = get_db()
    conn.execute(
        "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?)",
        (job_id, user["id"], user["username"], job_type,
         product_name, "running", None,
         datetime.utcnow().isoformat(), None),
    )
    conn.commit()
    conn.close()
    return job_id


def log_job_complete(job_id: str, filename: str, job_status: str = "completed"):
    conn = get_db()
    conn.execute(
        "UPDATE jobs SET status=?, filename=?, completed_at=? WHERE id=?",
        (job_status, filename, datetime.utcnow().isoformat(), job_id),
    )
    conn.commit()
    conn.close()


# ─────────────────────────────────────────────────────────────────
# REQUEST MODELS
# ─────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query:    str
    k:        int = 4
    category: Optional[str] = None
    domain:   str = "cybersecurity"


class IngestRequest(BaseModel):
    text:     str
    category: str  = "general"
    metadata: dict = {}
    domain:   str  = "cybersecurity"


class ChatRequest(BaseModel):
    question: str
    domain:   str = "cybersecurity"


class TaraRequest(BaseModel):
    product_name:        str
    product_description: str
    domain:              str = "cybersecurity"


class HaraRequest(BaseModel):
    product_name:        str
    product_description: str
    domain:              str = "functional_safety"


# ─────────────────────────────────────────────────────────────────
# STATUS  (public — no auth required)
# ─────────────────────────────────────────────────────────────────

@app.get("/api/status")
def status():
    config  = load_config()
    domains = [
        d for d in os.listdir(DOMAINS_PATH)
        if os.path.isdir(os.path.join(DOMAINS_PATH, d))
    ] if os.path.exists(DOMAINS_PATH) else []
    return {
        "status":            "AutoAssist API running",
        "version":           "2.3",
        "model":             CHAT_MODEL,
        "ollama_host":       OLLAMA_HOST,
        "company":           config["company"],
        "available_domains": domains,
        "categories":        config["categories"],
        "saved_reports":     len(list(REPORTS_DIR.glob("*.docx"))),
    }


# ─────────────────────────────────────────────────────────────────
# CHAT  (auth required)
# ─────────────────────────────────────────────────────────────────

@app.post("/tools/chat")
def chat(req: ChatRequest, user: dict = Depends(get_current_user)):
    from chain import load_qa_chain, get_grounding_flag
    chain, retriever, config = load_qa_chain(domain=req.domain)
    grounding = get_grounding_flag(retriever, req.question)
    answer    = chain.invoke(req.question)
    return {
        "answer":   answer,
        "grounded": grounding["grounded"],
        "sources":  grounding["sources"],
        "warning":  grounding["warning"],
    }


# ─────────────────────────────────────────────────────────────────
# RAG QUERY  (auth required)
# ─────────────────────────────────────────────────────────────────

@app.post("/tools/query_rag_store")
def query_rag_store(req: QueryRequest, user: dict = Depends(get_current_user)):
    config        = load_config()
    vectorstore   = load_vectorstore(req.domain)
    search_kwargs = {"k": req.k}
    if req.category and req.category in config["categories"]:
        search_kwargs["filter"] = {"category": req.category}
    docs              = vectorstore.similarity_search(req.query, **search_kwargs)
    grounded, sources = get_grounding(docs)
    return {
        "query":    req.query,
        "domain":   req.domain,
        "grounded": grounded,
        "sources":  sources,
        "result": [
            {"content": d.page_content,
             "source":  d.metadata.get("source", "unknown")}
            for d in docs
        ],
    }


# ─────────────────────────────────────────────────────────────────
# INGEST  (admin only)
# ─────────────────────────────────────────────────────────────────

@app.post("/tools/ingest_document")
def ingest_document(req: IngestRequest, user: dict = Depends(get_current_user)):
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin only.")
    config = load_config()
    if req.category not in config["categories"]:
        return {"error": f"Unknown category '{req.category}'."}
    vs_path     = get_vectorstore_path(req.domain)
    vectorstore = FAISS.load_local(
        vs_path, embeddings, allow_dangerous_deserialization=True
    )
    req.metadata.update({
        "category": req.category,
        "domain":   req.domain,
    })
    vectorstore.add_documents([Document(page_content=req.text, metadata=req.metadata)])
    vectorstore.save_local(vs_path)
    return {"result": f"Ingested under '{req.category}' in '{req.domain}'."}


# ─────────────────────────────────────────────────────────────────
# SSE HELPER
# ─────────────────────────────────────────────────────────────────

def _make_sse_response(
    product_name: str,
    product_description: str,
    domain: str,
    report_type: str,
    runner,
    user: dict,
) -> StreamingResponse:
    loop:  asyncio.AbstractEventLoop = asyncio.get_running_loop()
    queue: asyncio.Queue             = asyncio.Queue()

    job_id = log_job_start(user, report_type, product_name)

    def progress_callback(step: int, label: str, total: int):
        loop.call_soon_threadsafe(
            queue.put_nowait,
            {"step": step, "label": label, "total": total, "done": False},
        )

    async def run_in_thread():
        try:
            docx_bytes = await loop.run_in_executor(
                None,
                lambda: runner(
                    product_name=product_name,
                    product_description=product_description,
                    domain=domain,
                    progress_callback=progress_callback,
                ),
            )
            token    = str(uuid.uuid4())
            filename = (
                f"{report_type}_{product_name.replace(' ', '_')}"
                f"_{datetime.today().date()}.docx"
            )
            filepath = REPORTS_DIR / filename
            filepath.write_bytes(docx_bytes)
            _token_map[token] = filename
            log_job_complete(job_id, filename)
            print(f"💾 Saved: {filepath}")
            await queue.put({"done": True, "token": token, "filename": filename})

        except Exception as e:
            log_job_complete(job_id, "", job_status="failed")
            print(f"❌ Generation failed: {e}")
            await queue.put({"done": True, "error": str(e)})

    asyncio.create_task(run_in_thread())

    async def event_generator():
        while True:
            event = await queue.get()
            yield f"data: {json.dumps(event)}\n\n"
            if event.get("done"):
                break

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ─────────────────────────────────────────────────────────────────
# TARA / HARA STREAMS  (auth required)
# ─────────────────────────────────────────────────────────────────

@app.post("/tools/run_tara_stream")
async def run_tara_stream(req: TaraRequest, user: dict = Depends(get_current_user)):
    return _make_sse_response(req.product_name, req.product_description,
                               req.domain, "TARA", run_tara, user)


@app.post("/tools/run_hara_stream")
async def run_hara_stream(req: HaraRequest, user: dict = Depends(get_current_user)):
    return _make_sse_response(req.product_name, req.product_description,
                               req.domain, "HARA", run_hara, user)


# ─────────────────────────────────────────────────────────────────
# DOWNLOAD  (auth required)
# ─────────────────────────────────────────────────────────────────

@app.get("/download/{token}")
def download_report(token: str, user: dict = Depends(get_current_user)):
    if token not in _token_map:
        raise HTTPException(
            status_code=404,
            detail="Token not found or already used. Generate the report again.",
        )
    filename = _token_map.pop(token)
    filepath = REPORTS_DIR / filename
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="File missing. Generate again.")
    return FileResponse(
        path=str(filepath),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename=filename,
        headers={"Cache-Control": "no-store"},
    )


# ─────────────────────────────────────────────────────────────────
# STATIC FRONTEND  (public)
# ─────────────────────────────────────────────────────────────────

INDEX_HTML = os.path.join(STATIC_DIR, "index.html")
LOGIN_HTML = os.path.join(STATIC_DIR, "login.html")


@app.get("/")
def serve_index():
    return FileResponse(INDEX_HTML) if os.path.exists(INDEX_HTML) else Response(
        content="<h2>Place index.html in static/</h2>",
        media_type="text/html", status_code=404)


@app.get("/login")
def serve_login():
    return FileResponse(LOGIN_HTML) if os.path.exists(LOGIN_HTML) else Response(
        content="<h2>Place login.html in static/</h2>",
        media_type="text/html", status_code=404)


if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")