# Technical Document Q&A — Guarded RAG System

A local-first Retrieval-Augmented Generation (RAG) application for asking natural-language questions about technical PDF documents. It combines hybrid retrieval, rank fusion, cross-encoder reranking, relevance checks, citation validation, and an LLM-based grounding check to produce source-backed answers—or refuse when the available evidence is insufficient.

The project includes a FastAPI web application with registration/login, per-user document libraries, PDF upload, cited answers, retrieved source chunks, and evaluation metrics.

> **Prototype notice:** This is an educational/portfolio prototype, not a production security or compliance product. Review the security notes and limitations before exposing it to untrusted users or sensitive documents.

## Highlights

- **PDF ingestion:** PyMuPDF extraction, page-aware text cleaning, and configurable chunking.
- **Local embeddings:** `BAAI/bge-small-en-v1.5` through FastEmbed/ONNX.
- **Hybrid retrieval:** dense vector search and BM25 keyword search.
- **Rank fusion:** Reciprocal Rank Fusion (RRF) combines retriever rankings.
- **Reranking:** local cross-encoder reranks candidates and selects the top passages.
- **Guarded answer flow:** input filtering, relevance gate, one query rewrite, citation validation, and optional LLM grounding judge.
- **Fail-closed behavior:** insufficient evidence is refused; operational failures are surfaced as errors rather than presented as grounded answers.
- **Web interface:** account registration, login/logout, PDF upload and management, Q&A, source chunks, and metrics.
- **User-scoped retrieval:** document records and Chroma queries are scoped using the authenticated user's ID.

## Architecture

### Ingestion flow

```text
PDF upload / CLI folder
        |
        v
PDF validation + text extraction (PyMuPDF)
        |
        v
Page-aware cleaning and chunking
(900 characters, 150-character overlap)
        |
        v
Local embeddings (FastEmbed / BGE-small)
        |
        v
ChromaDB vector index
(user-scoped metadata)
```

### Question-answering flow

```text
Question
   |
   v
Input filter
   |
   v
Hybrid retrieval -----------------------+
   |                                    |
   +--> Dense vector search (top 20)    |
   +--> BM25 keyword search (top 20)    |
                                        |
                         Reciprocal Rank Fusion
                                        |
                                Cross-encoder rerank
                                        |
                                   Top 5 chunks
                                        |
                                  Relevance gate
                                  /           \
                            relevant       insufficient
                               |                |
                         Generate answer   Rewrite once /
                               |             Refuse
                         Citation check
                               |
                      Grounding / quality judge
                               |
                        Cited answer or refusal
```

The web application's signed session identifies the current user. The backend derives the vector-store user scope from that authenticated identity; it does not accept a caller-supplied user ID for web queries.

See [`assets/Architecture_Diagram.pptx`](assets/Architecture_Diagram.pptx) for the supplied architecture presentation.

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python |
| API and web server | FastAPI, Uvicorn |
| Frontend | Jinja2 templates, HTML, CSS, vanilla JavaScript |
| Authentication/session | Signed Starlette session cookie; PBKDF2 password hashing |
| Metadata database | SQLite |
| PDF parsing | PyMuPDF |
| Chunking | LangChain text splitters |
| Embeddings | FastEmbed, `BAAI/bge-small-en-v1.5` |
| Vector database | ChromaDB |
| Keyword retrieval | rank-bm25 |
| Rank fusion | Reciprocal Rank Fusion |
| Reranking | FastEmbed cross-encoder, `Xenova/ms-marco-MiniLM-L-6-v2` |
| Workflow orchestration | LangGraph |
| Generation and judge | OpenAI-compatible API (configured by environment variables) |
| Tests | pytest |

## Repository layout

```text
.
├── app/
│   ├── main.py                 # FastAPI app, sessions, security headers
│   ├── auth.py                 # Password hashing and session identity
│   ├── db.py                   # SQLite users and document records
│   ├── routes_ask.py           # Q&A endpoint and metrics
│   ├── routes_docs.py          # PDF upload/list/delete endpoints
│   ├── templates/              # Jinja pages
│   └── static/                 # CSS, JavaScript, favicon
├── assets/
│   └── Architecture_Diagram.pptx
├── data/
│   └── evaluation/
│       └── evaluation_dataset.json
├── docs/
│   └── .gitkeep                # Add your own PDFs locally; do not commit private docs
├── models/
│   └── .gitkeep                # FastEmbed model cache is downloaded here at runtime
├── src/rag/
│   ├── ingestion/              # PDF loading, cleaning, chunking, ingestion
│   ├── embeddings/             # Local embedding model
│   ├── vectorstore/            # ChromaDB operations
│   ├── retrieval/              # Dense, BM25, fusion, reranking
│   ├── graph/                  # LangGraph state, nodes, workflow
│   ├── guardrails/             # Input and citation validation
│   ├── llm/                    # OpenAI-compatible LLM client
│   ├── prompts/                # Prompt templates
│   ├── evaluation/             # Dataset, retrieval and live metrics
│   └── config.py               # Central configuration
├── tests/                      # Automated tests
├── .env.example                # Environment variable template
├── .gitignore
├── HOW_TO_RUN.md               # Full setup and frontend walkthrough
├── rag_prototype.py            # CLI entry point
└── requirements.txt
```

`docs/` and `models/` are intentionally committed as empty directories using `.gitkeep`. Put your own source PDFs in `docs/` for CLI ingestion. FastEmbed downloads its embedding and reranker model files into `models/fastembed/` on first use; that cache is intentionally excluded from Git.

## Quick start

The full Windows PowerShell and macOS/Linux instructions, including frontend usage and troubleshooting, are in **[HOW_TO_RUN.md](HOW_TO_RUN.md)**.

### 1. Create an environment and install dependencies

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Then:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure the LLM provider

```bash
# Windows PowerShell
Copy-Item .env.example .env

# macOS/Linux
cp .env.example .env
```

Edit `.env` and set `LLM_API_KEY` and a strong, random `SECRET_KEY`. The defaults in `.env.example` target an OpenAI-compatible Groq endpoint; another compatible provider can be configured by changing the base URL and model.

Never commit `.env` or paste API keys into source files.

### 3. Start the web application

```bash
python -m rag_prototype serve
```

Open **http://127.0.0.1:8000**.

### 4. Use the frontend

1. Register a new account.
2. Open **Documents** and upload one or more text-based PDF files.
3. Wait for each file's status to become `indexed`.
4. Open **Ask**, enter a question answerable from your PDFs, and submit it.
5. Review the answer, numbered citations, retrieved source chunks, and available metrics.
6. Use **Documents** to view or delete your indexed PDFs; use **Log out** to end the session.

The first use of embeddings/reranking downloads model files. Allow time and an internet connection for this initial download.

## CLI examples

The CLI index is separate from each web user's index.

```bash
# Index PDFs placed in ./docs for the CLI user "demo"
python -m rag_prototype ingest docs --user demo

# List indexed documents
python -m rag_prototype docs --user demo

# Inspect retrieval results
python -m rag_prototype search "what is a cyclone separator" --user demo -k 5

# Ask a question from the CLI
python -m rag_prototype ask "How often should the dust drum be emptied?" --user demo

# Check the configured LLM connection
python -m rag_prototype llm-test

# Run evaluation (LLM-based evaluation makes external model calls)
python -m rag_prototype eval --user demo
python -m rag_prototype eval --user demo --with-llm
```

## Configuration

The main defaults are defined in [`src/rag/config.py`](src/rag/config.py).

| Setting | Default | Purpose |
|---|---:|---|
| `CHUNK_SIZE` | 900 | Chunk size in characters |
| `CHUNK_OVERLAP` | 150 | Overlap in characters |
| `RETRIEVE_K` | 20 | Candidate count from each retriever |
| `TOP_K` | 5 | Number of reranked chunks passed forward |
| `RRF_K` | 60 | RRF fusion constant |
| `MIN_RERANK_LOGIT` | 0.0 | Relevance threshold; tune against evaluation data |
| `MAX_RETRIES` | 1 | Maximum query rewrites |
| `GROUNDING_CHECK` | `true` | Enable the LLM-based answer grounding check |
| `MAX_UPLOAD_MB` | 25 | Maximum PDF upload size |
| `MAX_DOCS_PER_USER` | 100 | Maximum document records per web user |
| `ASKS_PER_MINUTE` | 6 | Per-user question rate limit |

Provider/session variables are documented in [`.env.example`](.env.example).

## Evaluation and metrics

The repository includes a labelled evaluation dataset at `data/evaluation/evaluation_dataset.json`. The evaluation code reports retrieval metrics such as Precision@K, Recall@K, Hit@K, and MRR. The web interface can also display per-question retrieval estimates and, when a question matches a labelled case and the user's index contains the expected evidence, labelled retrieval metrics. Faithfulness and answer relevance are assessed by the configured LLM judge when grounding checks are enabled.

Treat LLM-judged values as model-based evaluation signals, not objective proof of correctness. Retrieval estimates are not equivalent to gold-labelled retrieval metrics.

Run the offline test suite with:

```bash
python -m pytest tests -q
```

Tests are designed to mock external model/API dependencies where applicable; tests do not replace an end-to-end test with a real provider and downloaded local models.

## Security, privacy, and limitations

- **Do not upload confidential or regulated PDFs when using a hosted LLM endpoint by default.** Retrieved passages are sent to the configured provider for answer generation and may also be sent for query rewriting and grounding evaluation.
- The application is intended for local demonstration. It has not been hardened or independently audited for production deployment.
- Use HTTPS, a managed secret store, persistent secure session configuration, CSRF protections, robust account recovery, centralized rate limiting, and deployment-specific access controls before internet exposure.
- PDF support is text extraction only. Scanned/image-only PDFs require OCR, which is not implemented.
- Retrieval and answer quality depend on PDF text quality, chunking, embedding/reranker behavior, thresholds, prompts, and the external LLM.
- Model files are downloaded on first use and require disk space.
- The included web ingestion uses in-process background tasks and a process-local ingestion lock; this is suitable for a small local prototype, not a multi-worker production queue.
- The default SQLite/Chroma storage is local. Back up and protect it appropriately if you need to preserve user data.

## License

No license has been added. Add a license file only after choosing the terms under which you want others to use, modify, and distribute this project.
