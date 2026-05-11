"""
mcp_server.py  —  Rane Assist v2.1
====================================
FastAPI backend with:
  - SSE streaming for TARA and HARA generation (real-time progress)
  - Token-based download for generated .docx files
  - RAG chat endpoint
  - Static file serving for the browser frontend (index.html → static/index.html)
  - All original tool endpoints preserved

FIXES vs v2.0:
  - llama3.1:8b → llama3.2:3b  (fits in 8 GB RAM)
  - asyncio.get_event_loop() → asyncio.get_running_loop()  (Python 3.10+ safe)
  - Explicit GET / route so frontend always loads even if StaticFiles mount order varies
  - Download token gives a clean 404 JSON message on re-use instead of KeyError
"""

import asyncio
import json
import os
import uuid
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

from tara_generator import run_tara
from hara_generator import run_hara
from safety_plan_generator import run_safety_plan

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

DOMAINS_PATH = "domains"
CONFIG_PATH  = "config.json"

# In-memory store: token → docx bytes (cleared after first download)
_report_store: dict[str, bytes] = {}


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


# ─────────────────────────────────────────────────────────────────
# APP INIT
# ─────────────────────────────────────────────────────────────────

app = FastAPI(title="Rane Assist", version="2.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# FIX 1: llama3.1:8b → llama3.2:3b  — fits in 8 GB, still good quality
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm        = OllamaLLM(model="llama3.2:3b", temperature=0.2)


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
    return {
        "status":            f"{config['assistant_name']} API running",
        "version":           "2.1",
        "model":             "llama3.2:3b",
        "company":           config["company"],
        "available_domains": domains,
        "categories":        config["categories"],
    }


# ─────────────────────────────────────────────────────────────────
# CHAT
# ─────────────────────────────────────────────────────────────────

@app.post("/tools/chat")
def chat(req: ChatRequest):
    """RAG-grounded Q&A over domain documents."""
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

    return {
        "result": f"Document ingested under '{req.category}' in domain '{req.domain}'."
    }


# ─────────────────────────────────────────────────────────────────
# SSE HELPER
# ─────────────────────────────────────────────────────────────────

def _make_sse_response(
    product_name: str,
    product_description: str,
    domain: str,
    report_type: str,   # "TARA" or "HARA"
    runner,             # run_tara or run_hara callable
) -> StreamingResponse:
    """
    Shared SSE factory for TARA and HARA.

    Flow:
      1. Spawn runner in a thread executor (keeps async event loop unblocked).
      2. progress_callback pushes JSON events into asyncio.Queue.
      3. event_generator() yields SSE frames until done=True.
      4. On completion, docx bytes stored under a UUID token.
      5. Final SSE event carries the token — frontend calls /download/{token}.

    FIX: asyncio.get_running_loop() replaces deprecated get_event_loop().
         This is required on Python 3.10+ and inside an async FastAPI handler.
    """
    # FIX 2: get_running_loop() is correct inside an async context (Python 3.10+)
    loop: asyncio.AbstractEventLoop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def progress_callback(step: int, label: str, total: int):
        """Called from the worker thread — must use thread-safe queue put."""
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
            _report_store[token] = docx_bytes
            await queue.put({"done": True, "token": token, "filename": filename})

        except Exception as e:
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
    """
    Stream TARA generation progress via Server-Sent Events.

    Frontend usage:
        const res = await fetch('/tools/run_tara_stream', {method:'POST', ...});
        const reader = res.body.getReader();
        // parse each 'data: {...}' line
        // on done=true  →  fetch /download/{token}?filename={filename}
        // on error key  →  show error message
    """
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
    """
    Stream HARA generation progress via Server-Sent Events.
    Same SSE pattern as run_tara_stream.
    """
    return _make_sse_response(
        product_name=req.product_name,
        product_description=req.product_description,
        domain=req.domain,
        report_type="HARA",
        runner=run_hara,
    )


# ─────────────────────────────────────────────────────────────────
# DOWNLOAD
# ─────────────────────────────────────────────────────────────────

@app.get("/download/{token}")
def download_report(token: str, filename: str = "report.docx"):
    """
    One-time download endpoint. Token is removed after first fetch.
    FIX: Returns clean 404 JSON instead of crashing on re-use or missing token.
    """
    if token not in _report_store:
        raise HTTPException(
            status_code=404,
            detail={
                "error":  "Report not found.",
                "reason": "This token has already been used or has expired. "
                          "Generate the report again to get a new download link.",
            },
        )
    docx_bytes = _report_store.pop(token)
    return Response(
        content=docx_bytes,
        media_type=(
            "application/vnd.openxmlformats-officedocument"
            ".wordprocessingml.document"
        ),
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            # Allow re-download from browser cache within the session
            "Cache-Control": "no-store",
        },
    )

@app.post("/tools/fill_safety_plan_stream")
async def fill_safety_plan_stream(req: SafetyPlanRequest):
    """
    Stream Safety Plan template filling progress via SSE.
    Number of steps = number of <placeholder> tags found in template.
    """
    return _make_sse_response(
        product_name=req.product_name,
        product_description=req.product_description,
        domain=req.domain,
        report_type="SafetyPlan",
        runner=run_safety_plan,
    )


# ─────────────────────────────────────────────────────────────────
# STATIC FRONTEND
# ─────────────────────────────────────────────────────────────────
# FIX 3: Explicit GET / route added so index.html is always served
# even if the StaticFiles mount has ordering/path issues.
#
# Folder structure required:
#   project_root/
#   ├── mcp_server.py
#   ├── static/
#   │   └── index.html   ← copy index.html here
#   └── domains/
#       ├── cybersecurity/
#       └── functional_safety/

STATIC_DIR   = "static"
INDEX_HTML   = os.path.join(STATIC_DIR, "index.html")


@app.get("/")
def serve_index():
    """Serve the frontend. Always returns index.html from static/."""
    if not os.path.exists(INDEX_HTML):
        return Response(
            content=(
                "<h2>Frontend not found</h2>"
                "<p>Place <code>index.html</code> inside a <code>static/</code> "
                "folder next to <code>mcp_server.py</code>.</p>"
            ),
            media_type="text/html",
            status_code=404,
        )
    return FileResponse(INDEX_HTML)


if os.path.exists(STATIC_DIR):
    # Mount last — catches /static/... paths for any future JS/CSS assets
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")