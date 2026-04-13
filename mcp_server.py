"""
mcp_server.py  —  Rane Assist v2
=================================
FastAPI backend with:
  - SSE streaming for TARA and HARA generation (real-time progress)
  - Token-based download for generated .docx files
  - RAG chat endpoint
  - Static file serving for the browser frontend
  - All original tool endpoints preserved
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

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────

DOMAINS_PATH = "domains"
CONFIG_PATH  = "config.json"

# In-memory store: token → docx bytes (one-time download, cleared after fetch)
_report_store: dict[str, bytes] = {}


def load_config():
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

app = FastAPI(title="Rane Assist", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm        = OllamaLLM(model="llama3.1:8b", temperature=0.2)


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


# ─────────────────────────────────────────────────────────────────
# ROOT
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
    report_type: str,          # "TARA" or "HARA"
    runner,                    # run_tara or run_hara callable
) -> StreamingResponse:
    """
    Shared SSE factory for TARA and HARA.

    Flow:
      1. Spawn runner in a thread executor (non-blocking).
      2. progress_callback pushes JSON events into asyncio.Queue.
      3. event_generator() yields SSE frames until done=True.
      4. On completion, docx bytes stored under a UUID token.
      5. Final SSE event carries the token — frontend calls /download/{token}.
    """
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_event_loop()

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
        const es = await fetch('/tools/run_tara_stream', {method:'POST', ...});
        const reader = es.body.getReader();
        // parse each 'data: {...}' line
        // on done=true → fetch /download/{token}?filename={filename}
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
    Same pattern as run_tara_stream.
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
    One-time download endpoint. Token is invalidated after first fetch.
    Called by frontend after receiving done=True from SSE stream.
    """
    if token not in _report_store:
        raise HTTPException(
            status_code=404,
            detail="Report not found. It may have already been downloaded or expired."
        )
    docx_bytes = _report_store.pop(token)
    return Response(
        content=docx_bytes,
        media_type=(
            "application/vnd.openxmlformats-officedocument"
            ".wordprocessingml.document"
        ),
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ─────────────────────────────────────────────────────────────────
# STATIC FRONTEND  (must be last — catches all unmatched routes)
# ─────────────────────────────────────────────────────────────────

if os.path.exists("static"):
    app.mount("/", StaticFiles(directory="static", html=True), name="static")