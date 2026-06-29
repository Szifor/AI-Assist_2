"""
mcp_server.py  —  Rane Assist v2.2
====================================
All changes from v2.1:
  - All config read from .env (MODEL, OLLAMA_HOST, REPORTS_DIR etc.)
  - Generated .docx saved to disk (REPORTS_DIR) — survives server restarts
  - Reports older than 7 days auto-cleaned on startup
  - Safety Plan stream endpoint fully integrated
  - /safety-plan route serves safety_plan.html
  - Startup log shows model, Ollama host, reports path
"""

import asyncio
import json
import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

from tara_generator      import run_tara
from hara_generator      import run_hara
from safety_plan_generator import run_safety_plan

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

# Token → filename mapping (file lives on disk, token is just a key)
_token_map: dict[str, str] = {}


def load_config() -> dict:
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)


def load_facts(domain: str) -> dict:
    facts_path = os.path.join(DOMAINS_PATH, domain, "facts.json")
    if not os.path.exists(facts_path):
        return {}
    with open(facts_path, "r") as f:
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
        print(f"🧹 Cleaned {cleaned} report(s) older than {days} days")


# ─────────────────────────────────────────────────────────────────
# APP INIT
# ─────────────────────────────────────────────────────────────────

app = FastAPI(title="Rane Assist", version="2.2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm        = OllamaLLM(
    model=CHAT_MODEL,
    base_url=OLLAMA_HOST,
    temperature=0.2,
)


@app.on_event("startup")
async def startup_event():
    _clean_old_reports(days=7)
    report_count = len(list(REPORTS_DIR.glob("*.docx")))
    print(f"\n✅ Rane Assist v2.2 started")
    print(f"   Model:      {CHAT_MODEL}")
    print(f"   Ollama:     {OLLAMA_HOST}")
    print(f"   Reports:    {REPORTS_DIR.resolve()}  ({report_count} saved)")
    print(f"   Frontend:   http://localhost:{os.getenv('PORT', 8000)}\n")


def load_vectorstore(domain: str = "cybersecurity") -> FAISS:
    vs_path = get_vectorstore_path(domain)
    return FAISS.load_local(
        vs_path, embeddings, allow_dangerous_deserialization=True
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


class SafetyPlanRequest(BaseModel):
    product_name:        str
    product_description: str
    domain:              str = "functional_safety"


# ─────────────────────────────────────────────────────────────────
# STATUS
# ─────────────────────────────────────────────────────────────────

@app.get("/api/status")
def status():
    config  = load_config()
    domains = [
        d for d in os.listdir(DOMAINS_PATH)
        if os.path.isdir(os.path.join(DOMAINS_PATH, d))
    ] if os.path.exists(DOMAINS_PATH) else []
    report_count = len(list(REPORTS_DIR.glob("*.docx")))
    return {
        "status":            f"{config['assistant_name']} API running",
        "version":           "2.2",
        "model":             CHAT_MODEL,
        "ollama_host":       OLLAMA_HOST,
        "company":           config["company"],
        "available_domains": domains,
        "categories":        config["categories"],
        "saved_reports":     report_count,
    }


# ─────────────────────────────────────────────────────────────────
# CHAT
# ─────────────────────────────────────────────────────────────────

@app.post("/tools/chat")
def chat(req: ChatRequest):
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
# RAG QUERY
# ─────────────────────────────────────────────────────────────────

@app.post("/tools/query_rag_store")
def query_rag_store(req: QueryRequest):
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
        "warning":  None if grounded else "No relevant documents found.",
        "result": [
            {
                "content":  d.page_content,
                "category": d.metadata.get("category", "unknown"),
                "source":   d.metadata.get("source", "unknown"),
            }
            for d in docs
        ],
    }


# ─────────────────────────────────────────────────────────────────
# INGEST
# ─────────────────────────────────────────────────────────────────

@app.post("/tools/ingest_document")
def ingest_document(req: IngestRequest):
    config = load_config()
    if req.category not in config["categories"]:
        return {
            "error":     f"Category '{req.category}' not in config.json.",
            "available": list(config["categories"].keys()),
        }
    vs_path     = get_vectorstore_path(req.domain)
    vectorstore = FAISS.load_local(
        vs_path, embeddings, allow_dangerous_deserialization=True
    )
    req.metadata["category"]             = req.category
    req.metadata["category_description"] = config["categories"][req.category]
    req.metadata["domain"]               = req.domain
    doc = Document(page_content=req.text, metadata=req.metadata)
    vectorstore.add_documents([doc])
    vectorstore.save_local(vs_path)
    return {"result": f"Document ingested under '{req.category}' in domain '{req.domain}'."}


# ─────────────────────────────────────────────────────────────────
# SSE HELPER  (shared by TARA, HARA, Safety Plan)
# ─────────────────────────────────────────────────────────────────

def _make_sse_response(
    product_name: str,
    product_description: str,
    domain: str,
    report_type: str,
    runner,
) -> StreamingResponse:
    """
    Shared SSE factory for TARA, HARA, and Safety Plan.
    On completion: saves .docx to REPORTS_DIR, maps UUID token → filename.
    Frontend calls /download/{token} to fetch the file.
    """
    loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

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
            print(f"💾 Saved: {filepath}")
            await queue.put({"done": True, "token": token, "filename": filename})

        except Exception as e:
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
# TARA — SSE STREAM
# ─────────────────────────────────────────────────────────────────

@app.post("/tools/run_tara_stream")
async def run_tara_stream(req: TaraRequest):
    return _make_sse_response(
        product_name=req.product_name,
        product_description=req.product_description,
        domain=req.domain,
        report_type="TARA",
        runner=run_tara,
    )


# ─────────────────────────────────────────────────────────────────
# HARA — SSE STREAM
# ─────────────────────────────────────────────────────────────────

@app.post("/tools/run_hara_stream")
async def run_hara_stream(req: HaraRequest):
    return _make_sse_response(
        product_name=req.product_name,
        product_description=req.product_description,
        domain=req.domain,
        report_type="HARA",
        runner=run_hara,
    )


# ─────────────────────────────────────────────────────────────────
# SAFETY PLAN — SSE STREAM
# ─────────────────────────────────────────────────────────────────

@app.post("/tools/fill_safety_plan_stream")
async def fill_safety_plan_stream(req: SafetyPlanRequest):
    """
    Stream Safety Plan template filling progress via SSE.
    Number of steps = number of <placeholder> tags found in the template.
    """
    return _make_sse_response(
        product_name=req.product_name,
        product_description=req.product_description,
        domain=req.domain,
        report_type="SafetyPlan",
        runner=run_safety_plan,
    )


# ─────────────────────────────────────────────────────────────────
# DOWNLOAD
# ─────────────────────────────────────────────────────────────────

@app.get("/download/{token}")
def download_report(token: str, filename: str = "report.docx"):
    """
    One-time download by token. Token invalidated after first use.
    File stays on disk — generate again to get a new token.
    """
    if token not in _token_map:
        raise HTTPException(
            status_code=404,
            detail={
                "error":  "Token not found or already used.",
                "reason": "Generate the report again to get a new download link.",
            },
        )
    stored_filename = _token_map.pop(token)
    filepath        = REPORTS_DIR / stored_filename
    if not filepath.exists():
        raise HTTPException(
            status_code=404,
            detail={"error": "File missing on disk. Generate it again."},
        )
    return FileResponse(
        path=str(filepath),
        media_type=(
            "application/vnd.openxmlformats-officedocument"
            ".wordprocessingml.document"
        ),
        filename=stored_filename,
        headers={"Cache-Control": "no-store"},
    )


# ─────────────────────────────────────────────────────────────────
# STATIC FRONTEND
# ─────────────────────────────────────────────────────────────────
#
# Folder structure:
#   project_root/
#   ├── mcp_server.py
#   ├── static/
#   │   ├── index.html          ← main app
#   │   └── safety_plan.html    ← safety plan page
#   ├── templates/
#   │   └── RSSL_SafetyPlan_Template.docx
#   └── domains/

INDEX_HTML       = os.path.join(STATIC_DIR, "index.html")
SAFETY_PLAN_HTML = os.path.join(STATIC_DIR, "safety_plan.html")


@app.get("/")
def serve_index():
    if not os.path.exists(INDEX_HTML):
        return Response(
            content=(
                "<h2>Frontend not found</h2>"
                "<p>Place <code>index.html</code> in the <code>static/</code> folder.</p>"
            ),
            media_type="text/html",
            status_code=404,
        )
    return FileResponse(INDEX_HTML)


@app.get("/safety-plan")
def serve_safety_plan():
    if not os.path.exists(SAFETY_PLAN_HTML):
        return Response(
            content=(
                "<h2>Safety Plan page not found</h2>"
                "<p>Place <code>safety_plan.html</code> in the <code>static/</code> folder.</p>"
            ),
            media_type="text/html",
            status_code=404,
        )
    return FileResponse(SAFETY_PLAN_HTML)


if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
