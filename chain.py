import os
import json
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores import FAISS as FAISSStore
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

DOMAINS_PATH = "domains"
CONFIG_PATH  = "config.json"

# ── Model config ──────────────────────────────────────────────────
# llama3.2:3b  — 3B params, ~2 GB VRAM/RAM, fits in 8 GB dev machine
# llama3.1:8b  — 8B params, ~5 GB VRAM/RAM, use on company machine (16+ GB)
CHAT_MODEL    = "llama3.2:3b"
SUMMARY_MODEL = "llama3.2:3b"


def load_config():
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)


def load_facts(domain):
    facts_path = os.path.join(DOMAINS_PATH, domain, "facts.json")
    if not os.path.exists(facts_path):
        return {}
    with open(facts_path, "r") as f:
        return json.load(f)


def get_fallback_context(domain):
    facts = load_facts(domain)
    if not facts:
        return ""
    return (
        f"\n\n--- VERIFIED STANDARD FACTS FOR {domain.upper()} ---\n"
        + json.dumps(facts, indent=2)
    )


def build_prompt(config):
    categories_text = "\n".join([
        f"- {k}: {v}"
        for k, v in config["categories"].items()
    ])
    return PromptTemplate.from_template(
        f"""You are {config['assistant_name']}, an AI assistant for {config['company']}.
You specialize in {config['domain']}.

You have access to documents in these categories:
{categories_text}

Instructions:
- Answer using ONLY the information in the context below.
- If the user asks for a summary, summarize the context provided.
- If the context does not contain enough information, say once: "I could not find sufficient information in the provided documents."
- Never repeat the "not found" message more than once.
- Format lists as markdown bullet points, each on its own line.
- Provide detailed and complete answers. Do not over-summarize.

Citation Rules (STRICT):
- Every clause reference (ISO 21434, UNECE R155, ENISA, ISO 26262) MUST include a direct quote from the context.
- Format every citation as: [Source: <document name>, <clause/section>] followed by the exact quoted sentence.
- Each section of your response MUST use a DIFFERENT supporting clause — never reuse the same quote.
- If no unique clause exists, state: "No specific clause found — based on general methodology."
- NEVER invent clause sub-numbers (e.g., 9.4.1, 9.4.2, 9.4.3 do not exist in ISO 21434).
- ISO/SAE 21434 was published in 2021. UNECE R155 was published in 2021. ISO 26262 was published in 2018.
- If confidence in a clause reference is low, append: "(unverified — please cross-check)"

Context:
{{context}}

Question: {{question}}
Answer:"""
    )


def load_qa_chain(domain="cybersecurity"):
    config    = load_config()
    vs_path   = os.path.join(DOMAINS_PATH, domain, "vectorstore")

    embeddings  = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(
        vs_path, embeddings, allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 8, "fetch_k": 20}
    )

    prompt = build_prompt(config)
    # FIX: llama3.1:8b → llama3.2:3b  (RAM fix for 8 GB dev machine)
    llm    = OllamaLLM(model=CHAT_MODEL, temperature=0)

    def format_docs_with_fallback(docs):
        content  = "\n\n".join(d.page_content for d in docs)
        fallback = get_fallback_context(domain)
        if len(content.strip()) < 200:
            return fallback        # weak retrieval — facts only
        return content + fallback  # good retrieval — docs + facts anchor

    chain = (
        {"context": retriever | format_docs_with_fallback,
         "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever, config


def get_grounding_flag(retriever, question):
    docs    = retriever.invoke(question)
    sources = list(set([
        d.metadata.get("source", "unknown").split("\\")[-1]
        for d in docs
    ]))
    total_content = " ".join([d.page_content for d in docs])
    grounded      = len(total_content.strip()) > 200
    return {
        "grounded": grounded,
        "sources":  sources,
        "warning":  None if grounded else (
            "No relevant documents found. Output is based on "
            "verified standard facts only."
        ),
    }


def summarize_documents(domain="cybersecurity", category=None):
    vs_path = os.path.join(DOMAINS_PATH, domain, "vectorstore")

    embeddings  = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISSStore.load_local(
        vs_path, embeddings, allow_dangerous_deserialization=True
    )
    # FIX: llama3.2 (no tag) → llama3.2:3b  (explicit tag required by Ollama)
    llm = OllamaLLM(model=SUMMARY_MODEL, temperature=0)

    all_docs = list(vectorstore.docstore._dict.values())
    if category:
        all_docs = [d for d in all_docs
                    if d.metadata.get("category") == category]

    chunk_prompt = PromptTemplate.from_template(
        "Summarize the key points from this text:\n\n{text}\n\nSummary:"
    )
    combine_prompt = PromptTemplate.from_template(
        "You are given multiple summaries. Write a coherent final summary:\n\n{text}\n\nFinal Summary:"
    )

    chunk_chain   = chunk_prompt   | llm | StrOutputParser()
    combine_chain = combine_prompt | llm | StrOutputParser()

    batch_size, batch_summaries = 5, []
    for i in range(0, len(all_docs), batch_size):
        batch    = all_docs[i:i + batch_size]
        combined = "\n\n".join([d.page_content for d in batch])
        summary  = chunk_chain.invoke({"text": combined})
        batch_summaries.append(summary)
        print(f"Summarized batch {i//batch_size + 1}/{(len(all_docs)//batch_size)+1}")

    return combine_chain.invoke({"text": "\n\n".join(batch_summaries)})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", default="cybersecurity")
    args = parser.parse_args()

    print(f"Loading chain for domain: {args.domain}...")
    chain, retriever, config = load_qa_chain(domain=args.domain)
    print(f"{config['assistant_name']} ready! (domain={args.domain}, model={CHAT_MODEL})\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in ["quit", "exit", "q"]:
            break
        if not question:
            continue

        grounding = get_grounding_flag(retriever, question)
        answer    = chain.invoke(question)

        print(f"\n{config['assistant_name']}: {answer}")
        print(f"Sources:  {grounding['sources']}")
        print(f"Grounded: {grounding['grounded']}")
        if grounding["warning"]:
            print(f"⚠️   {grounding['warning']}")
        print()