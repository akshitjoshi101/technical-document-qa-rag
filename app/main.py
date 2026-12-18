"""FastAPI entry point:  uvicorn app.main:app --reload   (or: python rag_prototype.py serve)"""
from __future__ import annotations

import logging
import secrets
import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from app import auth, db, routes_ask, routes_docs
from src.rag import config

log = logging.getLogger("app")
HERE = Path(__file__).parent


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    yield


def _secret() -> str:
    if len(config.SECRET_KEY) >= 16 and not config.SECRET_KEY.startswith("change-me"):
        return config.SECRET_KEY
    log.warning("SECRET_KEY is not set in .env: using a random one, so everyone is logged out on restart.")
    return secrets.token_hex(32)


app = FastAPI(title="Technical Document Q&A", lifespan=lifespan)
app.state.templates = Jinja2Templates(directory=str(HERE / "templates"))
app.add_middleware(SessionMiddleware, secret_key=_secret(), same_site="lax",
                   max_age=7 * 24 * 3600, session_cookie="rag_session")
app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")
app.include_router(routes_docs.router)
app.include_router(routes_ask.router)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    # no inline scripts or styles anywhere, so a hostile PDF cannot run script in the page
    response.headers["Content-Security-Policy"] = "default-src 'self'; object-src 'none'; base-uri 'none'"
    return response


@app.exception_handler(auth.LoginRequired)
async def _login_required(_request: Request, _exc: auth.LoginRequired):
    return RedirectResponse("/login", status_code=303)


# ---- failed-login throttle: 5 failures per username per 5 minutes ----
_failures: dict[str, list[float]] = defaultdict(list)
_failures_lock = threading.Lock()


def _too_many_failures(username: str) -> bool:
    now = time.monotonic()
    with _failures_lock:
        recent = [t for t in _failures[username.lower()] if now - t < 300]
        _failures[username.lower()] = recent
        return len(recent) >= 5


def _record_failure(username: str) -> None:
    with _failures_lock:
        _failures[username.lower()].append(time.monotonic())


def _page(request: Request, name: str, **context):
    return request.app.state.templates.TemplateResponse(request, name, {"user": None, **context})


@app.get("/")
def home(request: Request):
    return RedirectResponse("/ask" if auth.optional_user(request) else "/login", status_code=303)


@app.get("/login")
def login_form(request: Request):
    return _page(request, "login.html", error=None)


@app.post("/login")
def login(request: Request, username: str = Form(""), password: str = Form("")):
    username = username.strip()
    if _too_many_failures(username):
        return _page(request, "login.html", error="Too many failed attempts. Try again in a few minutes.")
    user = auth.check_credentials(username, password)
    if user is None:
        _record_failure(username)
        return _page(request, "login.html", error="Wrong username or password.")
    auth.log_in(request, user["id"])
    return RedirectResponse("/ask", status_code=303)


@app.get("/register")
def register_form(request: Request):
    return _page(request, "register.html", error=None)


@app.post("/register")
def register(request: Request, username: str = Form(""), password: str = Form(""),
             confirm: str = Form("")):
    username = username.strip()
    error = auth.validate_new_account(username, password)
    if error is None and password != confirm:
        error = "The two passwords do not match."
    if error is None:
        user_id = db.create_user(username, auth.hash_password(password))
        if user_id is None:
            error = "That username is already taken."
    if error:
        return _page(request, "register.html", error=error)
    auth.log_in(request, user_id)
    return RedirectResponse("/documents", status_code=303)


@app.post("/logout")
def logout(request: Request):
    auth.log_out(request)
    return RedirectResponse("/login", status_code=303)
