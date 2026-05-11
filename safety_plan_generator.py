"""
safety_plan_generator.py — Rane Assist v2
==========================================
Reads RSSL_SafetyPlan_Template.docx, finds all <...> placeholders
in paragraphs and table cells, RAG-queries the functional_safety
vectorstore for each, generates content via LLM, and returns a
filled .docx as bytes.
"""

import io
import json
import os
import re

from docx import Document
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

DOMAINS_PATH  = "domains"
TEMPLATE_PATH = os.path.join("templates", "RSSL_SafetyPlan_Template.docx")

# ── Regex to find <anything> placeholders ────────────────────────
PLACEHOLDER_RE = re.compile(r"<[^>]+>")

# ── Globals (cached across calls) ────────────────────────────────
_embeddings = None
_llm        = None
_vectorstore = None


def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return _embeddings


def _get_llm():
    global _llm
    if _llm is None:
        _llm = OllamaLLM(model="llama3.2:3b", temperature=0.1)
    return _llm


def _get_vectorstore(domain: str = "functional_safety"):
    global _vectorstore
    if _vectorstore is None:
        vs_path = os.path.join(DOMAINS_PATH, domain, "vectorstore")
        _vectorstore = FAISS.load_local(
            vs_path, _get_embeddings(),
            allow_dangerous_deserialization=True
        )
    return _vectorstore


def _load_facts(domain: str = "functional_safety") -> str:
    facts_path = os.path.join(DOMAINS_PATH, domain, "facts.json")
    if not os.path.exists(facts_path):
        return ""
    with open(facts_path, "r") as f:
        facts = json.load(f)
    return "\n\n--- VERIFIED STANDARD FACTS ---\n" + json.dumps(facts, indent=2)


def _rag_fill(placeholder: str, heading: str, product_name: str,
              product_description: str, domain: str = "functional_safety") -> str:
    """
    Given a placeholder like '<Mention the tools used>' and the current
    section heading, RAG-query the vectorstore and generate a replacement.
    """
    vs    = _get_vectorstore(domain)
    query = f"{heading} {placeholder}"
    docs  = vs.similarity_search(query, k=6)

    context = "\n\n".join(d.page_content for d in docs)
    facts   = _load_facts(domain)
    full_ctx = (context + facts) if len(context.strip()) > 200 else facts

    prompt = PromptTemplate.from_template(
        """You are a functional safety engineer at Rane Steering Systems.
You are filling in a safety plan document for the following product.

Product Name: {product_name}
Product Description: {product_description}
Current Section: {heading}
Placeholder instruction: {placeholder}

Using ONLY the context below from similar safety plans and guidelines,
generate appropriate content to replace the placeholder.

Rules:
- Be concise and specific
- Match the style and format of the context documents
- If the placeholder asks for Yes/No/NA, respond with only one of those
- If the placeholder asks for a list, use a short bulleted list
- Do not invent information not supported by the context
- Do not include the placeholder text itself in your response
- ISO 26262 published 2018

Context:
{context}

Fill in the placeholder — respond with ONLY the replacement content, nothing else:"""
    )

    chain  = prompt | _get_llm() | StrOutputParser()
    result = chain.invoke({
        "product_name":        product_name,
        "product_description": product_description,
        "heading":             heading,
        "placeholder":         placeholder,
        "context":             full_ctx,
    })
    return result.strip()


def _get_paragraph_text(para) -> str:
    return "".join(run.text for run in para.runs)


def _replace_in_paragraph(para, replacements: dict):
    """
    Replace placeholder text inside a paragraph's runs.
    Handles cases where placeholder spans multiple runs by
    rebuilding the full text in run[0] and clearing the rest.
    """
    full_text = _get_paragraph_text(para)
    new_text  = full_text

    for placeholder, replacement in replacements.items():
        new_text = new_text.replace(placeholder, replacement)

    if new_text == full_text:
        return  # nothing changed

    # Write new text into first run, clear the rest
    if para.runs:
        para.runs[0].text = new_text
        for run in para.runs[1:]:
            run.text = ""


def run_safety_plan(
    product_name: str,
    product_description: str,
    domain: str = "functional_safety",
    progress_callback=None,
) -> bytes:
    """
    Main entry point. Returns filled .docx as bytes.
    progress_callback(step, label, total) for SSE streaming.
    """
    if not os.path.exists(TEMPLATE_PATH):
        raise FileNotFoundError(
            f"Template not found at {TEMPLATE_PATH}. "
            "Place RSSL_SafetyPlan_Template.docx in the templates/ folder."
        )

    doc = Document(TEMPLATE_PATH)

    # ── Collect all items to process ────────────────────────────
    # Each item: (type, object, placeholders_found, heading_at_that_point)
    work_items = []
    current_heading = "General"

    # Walk paragraphs
    for para in doc.paragraphs:
        # Track heading for context
        if para.style.name.startswith("Heading"):
            current_heading = para.text.strip() or current_heading

        text = _get_paragraph_text(para)
        placeholders = PLACEHOLDER_RE.findall(text)
        if placeholders:
            work_items.append(("para", para, placeholders, current_heading))

    # Walk tables
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    text = _get_paragraph_text(para)
                    placeholders = PLACEHOLDER_RE.findall(text)
                    if placeholders:
                        work_items.append(
                            ("cell_para", para, placeholders, current_heading)
                        )

    total = len(work_items)
    if total == 0:
        # No placeholders found — return template as-is
        buf = io.BytesIO()
        doc.save(buf)
        buf.seek(0)
        return buf.read()

    # ── Fill each placeholder ────────────────────────────────────
    for step, (item_type, para, placeholders, heading) in enumerate(work_items, 1):
        label = f"{heading[:50]} — {placeholders[0][:40]}"
        if progress_callback:
            progress_callback(step, label, total)

        replacements = {}
        for ph in placeholders:
            replacement = _rag_fill(
                placeholder=ph,
                heading=heading,
                product_name=product_name,
                product_description=product_description,
                domain=domain,
            )
            replacements[ph] = replacement

        _replace_in_paragraph(para, replacements)

    # ── Save to bytes ────────────────────────────────────────────
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.read()