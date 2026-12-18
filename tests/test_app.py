"""Web app: register/login, per-user isolation, upload limits. LLM and embeddings are faked."""
import pytest
from fastapi.testclient import TestClient

from app import db, routes_ask
from src.rag import config
from tests.conftest import make_pdf

SECRET = "The confidential override passphrase for the baghouse controller is tangerine. " * 3


@pytest.fixture()
def client(temp_store, monkeypatch):
    monkeypatch.setattr(config, "APP_DB_PATH", temp_store / "app.db")
    monkeypatch.setattr(config, "UPLOAD_DIR", temp_store / "uploads")
    monkeypatch.setattr(config, "SECRET_KEY", "x" * 40)
    monkeypatch.setattr("app.auth._ITERATIONS", 1000)                 # fast hashing in tests
    from app.main import app
    with TestClient(app) as c:                                         # runs lifespan: creates tables
        yield c


def register(client, name, password="password123"):
    return client.post("/register", data={"username": name, "password": password, "confirm": password},
                       follow_redirects=False)


def upload(client, tmp_path, name="a.pdf", text=SECRET):
    pdf = tmp_path / name
    if not pdf.exists():                       # reuse the file so a second upload has identical bytes
        make_pdf(pdf, [text])
    with open(pdf, "rb") as f:
        return client.post("/api/documents", files={"file": (name, f, "application/pdf")})


def test_pages_and_api_need_login(client):
    assert client.get("/documents", follow_redirects=False).headers["location"] == "/login"
    assert client.get("/api/documents").status_code == 401
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 401


def test_register_login_logout(client):
    assert register(client, "alice").status_code == 303
    assert client.get("/api/documents").status_code == 200
    client.post("/logout")
    assert client.get("/api/documents").status_code == 401
    assert client.post("/login", data={"username": "alice", "password": "nope"}).status_code == 200
    assert client.post("/login", data={"username": "ALICE", "password": "password123"},
                       follow_redirects=False).status_code == 303
    assert client.get("/api/documents").status_code == 200


def test_register_rejects_bad_input(client):
    assert "already taken" in (register(client, "alice"), register(client, "Alice"))[1].text
    assert "at least 8" in register(client, "bob", "short").text
    assert "Username must be" in register(client, "a b").text


def test_passwords_are_hashed(client):
    register(client, "alice")
    assert "password123" not in db.get_user_by_name("alice")["password_hash"]


def test_upload_indexes_and_lists(client, tmp_path):
    register(client, "alice")
    assert upload(client, tmp_path).status_code == 202
    docs = client.get("/api/documents").json()                # background task has finished by now
    assert [d["status"] for d in docs] == ["indexed"] and docs[0]["chunks"] > 0
    assert upload(client, tmp_path).status_code == 202        # same file again
    assert client.get("/api/documents").json()[0]["status"] == "duplicate"
    assert not list((config.UPLOAD_DIR).rglob("*.pdf"))       # temp files are removed


def test_upload_rejects_non_pdf_and_fakes(client, tmp_path):
    register(client, "alice")
    r = client.post("/api/documents", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    r = client.post("/api/documents", files={"file": ("evil.pdf", b"not really a pdf", "application/pdf")})
    assert r.status_code == 400
    assert client.get("/api/documents").json() == []


def test_upload_size_cap(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0)
    register(client, "alice")
    r = client.post("/api/documents", files={"file": ("big.pdf", b"%PDF-" + b"x" * 100, "application/pdf")})
    assert r.status_code == 413


def test_users_cannot_see_or_delete_each_others_documents(client, tmp_path):
    register(client, "alice")
    upload(client, tmp_path)
    alice_doc = client.get("/api/documents").json()[0]["id"]
    client.post("/logout")

    register(client, "bob")
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{alice_doc}").status_code == 404
    client.post("/logout")

    client.post("/login", data={"username": "alice", "password": "password123"})
    assert len(client.get("/api/documents").json()) == 1       # still there


def test_ask_uses_session_user_never_request_input(client, tmp_path, monkeypatch):
    seen = []

    def fake_ask(question, user_id):
        seen.append(user_id)
        return {"status": "refused", "answer": "Not covered in the available documents.",
                "refusal_reason": "x", "error_message": "", "rewritten_query": "", "chunks": [], "metrics": {}}
    monkeypatch.setattr(routes_ask, "ask", fake_ask)

    register(client, "alice")
    assert client.post("/api/ask", json={"question": "anything"}).status_code == 409   # nothing uploaded yet
    upload(client, tmp_path)
    r = client.post("/api/ask", json={"question": "anything", "user_id": "u999"})      # forged field ignored
    assert r.status_code == 200 and seen == ["u1"]

    client.post("/logout")
    register(client, "bob")
    assert client.post("/api/ask", json={"question": "anything"}).status_code == 409   # bob has no documents


def test_ask_rate_limit(client, tmp_path, monkeypatch):
    monkeypatch.setattr(routes_ask, "ask", lambda q, u: {
        "status": "refused", "answer": "", "refusal_reason": "", "error_message": "",
        "rewritten_query": "", "chunks": [], "metrics": {}})
    monkeypatch.setattr(config, "ASKS_PER_MINUTE", 2)
    routes_ask._recent.clear()
    register(client, "alice")
    upload(client, tmp_path)
    codes = [client.post("/api/ask", json={"question": "q"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_true_metrics_only_for_labelled_questions(client, monkeypatch):
    monkeypatch.setattr(routes_ask, "_labelled_questions", lambda: {})
    assert routes_ask.true_metrics("How often should the dust drum be emptied?", [{"x": 1}], "u1") is None


def test_there_is_no_separate_evaluation_page(client):
    register(client, "alice")
    assert client.get("/evaluation").status_code == 404
    assert client.get("/api/evaluation").status_code == 404
    assert "/evaluation" not in client.get("/ask").text          # no nav link either


def test_ask_page_has_answer_chunks_and_metrics_sections(client):
    register(client, "alice")
    html = client.get("/ask").text
    for element_id in ("answer-text", "chunks", "metric-table", "detail-metrics"):
        assert f'id="{element_id}"' in html


def test_favicon_is_served(client):
    assert client.get("/static/favicon.svg").status_code == 200


def test_ask_response_carries_chunks_and_all_metrics(client, tmp_path, monkeypatch):
    chunk = {"number": 1, "chunk_id": "doc_p001_c00", "text": "Drum is emptied when two-thirds full.",
             "metadata": {"title": "Guide", "source": "guide.pdf", "page": 1}, "cited": True,
             "rerank_score": 0.9, "rerank_logit": 2.2}
    metrics = {"chunks_retrieved": 1, "chunks_cited": 1, "chunks_above_relevance_threshold": 1,
               "top_rerank_score": 0.9, "precision_estimate": 1.0, "recall_estimate": 1.0, "hit": True,
               "mrr_estimate": 1.0, "candidates_scored": 20, "faithfulness": 1.0, "answer_relevance": 1.0}
    monkeypatch.setattr(routes_ask, "ask", lambda q, u: {
        "status": "answered", "answer": "Empty it at two-thirds full [1].", "refusal_reason": "",
        "error_message": "", "rewritten_query": "", "chunks": [chunk], "metrics": metrics})
    routes_ask._recent.clear()
    register(client, "alice")
    upload(client, tmp_path)
    data = client.post("/api/ask", json={"question": "How often is the drum emptied?"}).json()
    assert data["chunks"][0]["chunk_id"] == "doc_p001_c00" and data["chunks"][0]["cited"] is True
    for key in ("precision_estimate", "recall_estimate", "hit", "mrr_estimate", "faithfulness",
                "answer_relevance"):
        assert key in data["metrics"]
    assert data["true_metrics"] is None                       # not a labelled question
    assert data["relevance_threshold"] == config.MIN_RERANK_LOGIT


def test_labelled_question_gets_true_metrics(monkeypatch):
    chunk = {"chunk_id": "c1", "text": "Empty the drum when it is two-thirds full.",
             "metadata": {"source": "guide.pdf", "page": 24, "title": "Guide"}}
    case = {"question": "How often should the dust drum be emptied?", "expected": "answer",
            "gold": [{"source": "guide.pdf", "page": 24, "evidence": "two-thirds full"}]}
    monkeypatch.setattr(routes_ask, "_labelled_questions",
                        lambda: {routes_ask.normalize(case["question"]): case})
    monkeypatch.setattr(routes_ask.chroma_store, "list_chunks", lambda u: [chunk])
    t = routes_ask.true_metrics("how often should the DUST drum be emptied??", [chunk], "u1")
    assert t == {"precision@5": 0.2, "recall@5": 1.0, "hit@5": 1, "mrr": 1.0}


def test_security_headers(client):
    r = client.get("/login")
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-frame-options"] == "DENY"
