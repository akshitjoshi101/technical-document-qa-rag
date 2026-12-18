"""Passwords and sessions. The logged-in user comes ONLY from the signed session cookie."""
from __future__ import annotations

import hashlib
import hmac
import os
import re

from fastapi import HTTPException, Request


class LoginRequired(Exception):
    """Raised for a page request without a valid session; main.py turns it into a redirect."""

from app import db

_ITERATIONS = 600_000
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD = 8


def hash_password(password: str, iterations: int = _ITERATIONS) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iterations, salt, expected = stored.split("$")
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(iterations))
        return hmac.compare_digest(digest.hex(), expected)
    except (ValueError, TypeError):
        return False


_DUMMY_HASH = hash_password("not-a-real-password", iterations=1000)


def check_credentials(username: str, password: str) -> dict | None:
    user = db.get_user_by_name(username)
    if user is None:
        verify_password(password, _DUMMY_HASH)       # same work whether or not the user exists
        return None
    return user if verify_password(password, user["password_hash"]) else None


def validate_new_account(username: str, password: str) -> str | None:
    if not USERNAME_RE.match(username):
        return "Username must be 3-32 characters: letters, digits, dot, dash or underscore."
    if len(password) < MIN_PASSWORD:
        return f"Password must be at least {MIN_PASSWORD} characters."
    return None


def log_in(request: Request, user_id: int) -> None:
    request.session.clear()                          # drop any old session first
    request.session["user_id"] = user_id


def log_out(request: Request) -> None:
    request.session.clear()


def vector_user_id(user: dict) -> str:
    """The id used in ChromaDB. Built from the database id, never from request input."""
    return f"u{user['id']}"


def optional_user(request: Request) -> dict | None:
    user_id = request.session.get("user_id")
    return db.get_user(user_id) if isinstance(user_id, int) else None


def current_user(request: Request) -> dict:
    """Dependency for protected routes. Pages redirect to /login, API calls get 401."""
    user = optional_user(request)
    if user is None:
        if request.url.path.startswith("/api/"):
            raise HTTPException(status_code=401, detail="Please log in.")
        raise LoginRequired()
    return user
