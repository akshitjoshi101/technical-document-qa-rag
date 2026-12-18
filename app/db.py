"""SQLite for the web app: users and document records. Vectors stay in ChromaDB."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager

from src.rag import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL REFERENCES users(id),
    filename    TEXT NOT NULL,
    status      TEXT NOT NULL,          -- queued | processing | indexed | duplicate | no_text | failed
    detail      TEXT NOT NULL DEFAULT '',
    document_id TEXT,                   -- id inside ChromaDB; NULL until indexed
    pages       INTEGER NOT NULL DEFAULT 0,
    chunks      INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS documents_user ON documents(user_id);
"""


@contextmanager
def connect():
    config.APP_DB_PATH.parent.mkdir(parents=True, exist_ok=True)   # path read at call time (tests)
    conn = sqlite3.connect(config.APP_DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
        # a restart kills background ingestion: do not leave documents "processing" forever
        conn.execute("UPDATE documents SET status='failed', detail='Interrupted by a server restart. "
                     "Upload the file again.' WHERE status IN ('queued','processing')")


# ---- users ----
def create_user(username: str, password_hash: str) -> int | None:
    """New user id, or None when the name is taken."""
    try:
        with connect() as conn:
            return conn.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)",
                                (username, password_hash)).lastrowid
    except sqlite3.IntegrityError:
        return None


def get_user_by_name(username: str) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    return dict(row) if row else None


def get_user(user_id: int) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


# ---- documents (every query is filtered by user_id) ----
def add_document(user_id: int, filename: str) -> int:
    with connect() as conn:
        return conn.execute("INSERT INTO documents (user_id, filename, status) VALUES (?, ?, 'queued')",
                            (user_id, filename)).lastrowid


def update_document(doc_row_id: int, **fields) -> None:
    allowed = {"status", "detail", "document_id", "pages", "chunks"}
    if not fields or not set(fields) <= allowed:
        raise ValueError(f"fields must be among {allowed}")
    sets = ", ".join(f"{k} = ?" for k in fields)
    with connect() as conn:
        conn.execute(f"UPDATE documents SET {sets} WHERE id = ?", (*fields.values(), doc_row_id))


def list_documents(user_id: int) -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM documents WHERE user_id = ? ORDER BY id DESC",
                            (user_id,)).fetchall()
    return [dict(r) for r in rows]


def get_document(user_id: int, doc_row_id: int) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ? AND user_id = ?",
                           (doc_row_id, user_id)).fetchone()
    return dict(row) if row else None


def delete_document(user_id: int, doc_row_id: int) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM documents WHERE id = ? AND user_id = ?", (doc_row_id, user_id))


def count_documents(user_id: int) -> int:
    with connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM documents WHERE user_id = ?", (user_id,)).fetchone()[0]
