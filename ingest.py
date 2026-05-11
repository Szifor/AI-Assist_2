import os
import json
import argparse
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import Docx2txtLoader
import pandas as pd

load_dotenv()

DOMAINS_PATH = "domains"
CONFIG_PATH = "config.json"

def load_config():
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)

def get_domain_paths(domain):
    base = os.path.join(DOMAINS_PATH, domain)
    return {
        "docs":        os.path.join(base, "docs"),
        "vectorstore": os.path.join(base, "vectorstore"),
        "facts":       os.path.join(base, "facts.json")
    }

def ingest_domain(domain):
    paths = get_domain_paths(domain)

    if not os.path.exists(paths["docs"]):
        print(f"❌ No docs folder found at {paths['docs']}")
        return

    supported = (".pdf", ".docx", ".xlsx")
    pdf_files = [f for f in os.listdir(paths["docs"]) if f.endswith(supported)]
    if not pdf_files:
        print(f"❌ No PDF files found in {paths['docs']}")
        return

    print(f"\n📂 Ingesting domain: '{domain}'")
    print(f"Found {len(pdf_files)} PDF(s): {pdf_files}\n")

    all_docs = []
    for pdf_file in pdf_files:
        pdf_path = os.path.join(paths["docs"], pdf_file)
        print(f"  Loading: {pdf_file}")
        if pdf_file.endswith(".pdf"):
            loader = PyPDFLoader(pdf_path)
            docs   = loader.load()
        elif pdf_file.endswith(".docx"):
            loader = Docx2txtLoader(pdf_path)
            docs   = loader.load()
        elif pdf_file.endswith(".xlsx"):
            df   = pd.read_excel(pdf_path, sheet_name=None)
            docs = []
            for sheet_name, sheet_df in df.items():
                text = f"Sheet: {sheet_name}\n" + sheet_df.fillna("").to_string(index=False)
                from langchain_core.documents import Document
                docs.append(Document(
                    page_content=text,
                    metadata={"source": pdf_file, "sheet": sheet_name}
                ))
        # Tag each chunk with domain + source metadata
        for doc in docs:
            doc.metadata["domain"] = domain
            doc.metadata["source"] = pdf_file
        all_docs.extend(docs)

    print(f"\nLoaded {len(all_docs)} pages. Splitting into chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(all_docs)
    print(f"Created {len(chunks)} chunks. Generating embeddings...")

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectorstore_path = paths["vectorstore"]
    index_file = os.path.join(vectorstore_path, "index.faiss")

    if os.path.exists(index_file):
        print("Existing vector store found. Adding to it...")
        vectorstore = FAISS.load_local(
            vectorstore_path, embeddings,
            allow_dangerous_deserialization=True
        )
        vectorstore.add_documents(chunks)
    else:
        print("Creating new vector store...")
        os.makedirs(vectorstore_path, exist_ok=True)
        vectorstore = FAISS.from_documents(chunks, embeddings)

    vectorstore.save_local(vectorstore_path)
    print(f"✅ Done! '{domain}' documents saved to {vectorstore_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest documents into a domain-specific vector store"
    )
    parser.add_argument(
        "--domain",
        type=str,
        default="cybersecurity",
        help="Domain to ingest into (e.g. cybersecurity, functional_safety)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Ingest all available domains"
    )
    args = parser.parse_args()

    if args.all:
        available = [
            d for d in os.listdir(DOMAINS_PATH)
            if os.path.isdir(os.path.join(DOMAINS_PATH, d))
        ]
        print(f"Ingesting all domains: {available}")
        for domain in available:
            ingest_domain(domain)
    else:
        ingest_domain(args.domain)
