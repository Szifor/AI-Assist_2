\# Rane Assist 🚗🔐

AI-powered cybersecurity assistant for automotive systems.  

Built for Rane Steering Systems | ISO/SAE 21434 aligned



\## Tools

\- `generate\_safety\_goals` — Generates CSMS safety goals from product description

\- `query\_rag\_store` — RAG Q\&A over cybersecurity documents

\- `ingest\_document` — Runtime document ingestion into vector store

\- `list\_categories` — Lists available document categories



\## Stack

FastAPI · FAISS · Ollama (llama3.1:8b) · LangChain · Python



\## Run Locally

```bash

uvicorn mcp\_server:app --reload --port 8000



