"""All settings in one place. Values can be overridden in .env."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")   # harmless Windows warning

ROOT_DIR = Path(__file__).resolve().parents[2]          # .../prototype
load_dotenv(ROOT_DIR / ".env")

DOCS_DIR = ROOT_DIR / "docs"
CHROMA_DIR = ROOT_DIR / "storage" / "chroma"
MODEL_CACHE_DIR = ROOT_DIR / "models" / "fastembed"
COLLECTION_NAME = "technical_docs"

# chunking (characters)
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 60

# embeddings
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBED_BATCH_SIZE = 32

# retrieval
RETRIEVE_K = 20          # candidates per retriever
TOP_K = 5                # chunks shown to the LLM and the user
RRF_K = 60               # reciprocal rank fusion constant
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

# LLM (OpenAI-compatible endpoint)
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 1500    # gpt-oss spends part of this on reasoning
LLM_TIMEOUT_S = 60

# guarded Q&A
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-20b")     # checks the generator's answer
GROUNDING_CHECK = os.getenv("GROUNDING_CHECK", "true").lower() != "false"
MIN_RERANK_LOGIT = float(os.getenv("MIN_RERANK_LOGIT", "0.0"))   # relevance gate; tune with `eval`
MAX_RETRIES = 1          # query rewrites before refusing
MAX_QUESTION_CHARS = 500

# web app
APP_DB_PATH = ROOT_DIR / "storage" / "app.db"          # users and document records (SQLite)
UPLOAD_DIR = ROOT_DIR / "storage" / "uploads"          # temporary; each PDF is deleted after indexing
SECRET_KEY = os.getenv("SECRET_KEY", "")               # signs the session cookie
MAX_UPLOAD_MB = 25
MAX_DOCS_PER_USER = 100
ASKS_PER_MINUTE = 6                                    # per user; protects the free LLM quota
