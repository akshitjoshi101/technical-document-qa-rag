"""Minimal CLI for the RAG prototype.

  python rag_prototype.py ingest docs --user demo      # index every PDF in ./docs
  python rag_prototype.py docs --user demo             # list indexed documents
  python rag_prototype.py search "what is a cyclone separator" --user demo -k 5
  python rag_prototype.py llm-test                     # check your LLM key works
  python rag_prototype.py ask "how often should the drum be emptied" --user demo
  python rag_prototype.py eval --user demo             # writes evaluation.csv (no LLM)
  python rag_prototype.py eval --user demo --with-llm  # also faithfulness and relevance
  python rag_prototype.py serve                        # web app at http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import sys
import textwrap

from src.rag import config


def _ingest(args):
    from src.rag.ingestion.pipeline import ingest_folder
    results = ingest_folder(args.folder, args.user, on_progress=lambda m: print("  ", m, end="\r" if "/" in m else "\n"))
    print()
    for r in results:
        print(f"[{r['status']:<15}] {r['source'][:48]:<48} pages={r['pages']:<3} chunks={r['chunks']:<4} {r['detail']}")
    print(f"\n{sum(r['chunks'] for r in results)} chunks added.")


def _docs(args):
    from src.rag.vectorstore import chroma_store
    docs = chroma_store.list_documents(args.user)
    if not docs:
        print(f"No documents indexed for user '{args.user}'.")
    for d in docs:
        print(f"{d['document_id']:<40} {d['chunks']:>4} chunks  {d['title']}")


def _search(args):
    from src.rag.retrieval.retrieve import retrieve
    hits = retrieve(args.query, args.user, k=args.k)
    if not hits:
        print("No results (nothing indexed for this user?)")
    for i, h in enumerate(hits, 1):
        m = h["metadata"]
        print(f"\n#{i}  rerank={h['rerank_score']:.3f}  dense_rank={h['dense_rank'] or '-'}"
              f"  bm25_rank={h['bm25_rank'] or '-'}")
        print(f"    {m['title']}  ({m['source']}, page {m['page']})")
        print(f"    chunk_id: {h['chunk_id']}")
        print(textwrap.indent(textwrap.fill(h["text"][:350].replace("\n", " "), 100), "    "))


def _ask(args):
    from src.rag.graph.workflow import ask
    r = ask(args.question, args.user)
    print(f"\nSTATUS: {r['status']}\n\n{r['answer']}")
    if r["refusal_reason"]:
        print(f"\nReason: {r['refusal_reason']}")
    if r["error_message"]:
        print(f"\nError: {r['error_message']}")
    if r["rewritten_query"]:
        print(f"\nSearch query was rewritten to: {r['rewritten_query']}")
    if r["chunks"]:
        print("\nRETRIEVED CHUNKS (* = cited in the answer)")
    for c in r["chunks"]:
        m = c["metadata"]
        mark = "*" if c["cited"] else " "
        print(f"\n {mark}[{c['number']}] {m['source']}, page {m['page']}  rerank={c['rerank_score']:.3f}")
        print(f"      chunk_id: {c['chunk_id']}")
        print(textwrap.indent(textwrap.fill(c["text"][:250].replace("\n", " "), 96), "      "))
    if r["metrics"]:
        print("\nLIVE METRICS (proxies, not true precision/recall)")
        for name, value in r["metrics"].items():
            print(f"  {name}: {value}")


def _eval(args):
    from src.rag.evaluation.runner import run
    sys.exit(run(args.user, check_only=args.check, with_llm=args.with_llm, pause=args.pause))


def _serve(args):
    import uvicorn
    print(f"Open http://{args.host}:{args.port}  (Ctrl+C to stop)")
    uvicorn.run("app.main:app", host=args.host, port=args.port)


def _llm_test(_args):
    from src.rag.llm.client import generate, LLMError
    print(f"endpoint={config.LLM_BASE_URL}  model={config.LLM_MODEL}")
    import socket
    from urllib.parse import urlparse
    host = urlparse(config.LLM_BASE_URL).hostname
    try:                                                  # plain network check, before any API call
        socket.create_connection((host, 443), timeout=10).close()
        print(f"network: can reach {host}:443")
    except OSError as exc:
        print(f"network: CANNOT reach {host}:443 ({exc}). Check internet, VPN, proxy, firewall.")
    try:
        print("reply:", generate("You are terse.", "Reply with exactly one word: ready"))
    except LLMError as exc:
        print("LLM check FAILED:", exc)
        sys.exit(1)


def main():
    if hasattr(sys.stdout, "reconfigure"):               # Windows consoles: never crash on odd characters
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest"); p.add_argument("folder", nargs="?", default=str(config.DOCS_DIR))
    p.add_argument("--user", default="demo"); p.set_defaults(fn=_ingest)
    p = sub.add_parser("docs"); p.add_argument("--user", default="demo"); p.set_defaults(fn=_docs)
    p = sub.add_parser("search"); p.add_argument("query"); p.add_argument("--user", default="demo")
    p.add_argument("-k", type=int, default=config.TOP_K); p.set_defaults(fn=_search)
    p = sub.add_parser("ask"); p.add_argument("question"); p.add_argument("--user", default="demo")
    p.set_defaults(fn=_ask)
    p = sub.add_parser("eval"); p.add_argument("--user", default="demo")
    p.add_argument("--check", action="store_true", help="only check the gold labels")
    p.add_argument("--with-llm", action="store_true", help="also answer and score every question")
    p.add_argument("--pause", type=float, default=30.0, help="seconds between LLM questions")
    p.set_defaults(fn=_eval)
    p = sub.add_parser("llm-test"); p.set_defaults(fn=_llm_test)
    p = sub.add_parser("serve"); p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000); p.set_defaults(fn=_serve)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
