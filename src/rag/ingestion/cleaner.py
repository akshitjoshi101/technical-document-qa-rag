"""Text cleaning for extracted PDF pages.

Page-level: whitespace, tabs, hyphenation, dot leaders, bare page numbers.
Document-level: drop running headers/footers that repeat on many pages, and drop
table-of-contents pages (they match almost every query and answer none).
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

_DOT_LEADER = re.compile(r"\.{4,}")
_TOC_LINE = re.compile(r"\.{4,}\s*\d+\s*$")
_PAGE_NUM_LINE = re.compile(r"^(page\s+)?\d{1,4}(\s+of\s+\d{1,4})?$", re.IGNORECASE)


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    text = text.replace("\u00a0", " ").replace("\u00ad", "")  # nbsp, soft hyphen
    text = _DOT_LEADER.sub(" ", text)

    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ ]+", " ", line).strip()
        if _PAGE_NUM_LINE.match(line):
            continue
        lines.append(line)
    text = "\n".join(lines)

    # re-join words hyphenated across a line break: "separa-\ntor" -> "separator"
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _norm(line: str) -> str:
    """Normalise digits so 'Page 3 of 25' and 'Page 4 of 25' count as the same line."""
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip().lower()))


def find_boilerplate(pages: list[dict], edge_lines: int = 3,
                     min_ratio: float = 0.3, min_pages: int = 4) -> set[str]:
    """Normalised lines that recur at the top/bottom of >= min_ratio of pages."""
    if len(pages) < min_pages:
        return set()
    counts: Counter[str] = Counter()
    for p in pages:
        lines = [l for l in p["text"].split("\n") if l.strip()]
        seen = {_norm(l) for l in lines[:edge_lines] + lines[-edge_lines:]}
        counts.update(n for n in seen if 4 <= len(n) <= 100)   # headers are short; body lines aren't
    threshold = max(3, int(len(pages) * min_ratio))
    return {n for n, c in counts.items() if c >= threshold}


def _strip_boilerplate(text: str, boilerplate: set[str], edge_lines: int = 3) -> str:
    lines = text.split("\n")
    idx = [i for i, l in enumerate(lines) if l.strip()]
    edge = set(idx[:edge_lines] + idx[-edge_lines:])
    keep = [l for i, l in enumerate(lines) if not (i in edge and _norm(l) in boilerplate)]
    return "\n".join(keep)


def is_toc_page(text: str) -> bool:
    return sum(1 for l in text.split("\n") if _TOC_LINE.search(l.strip())) >= 5


def clean_documents(documents: list[dict], min_page_chars: int = 30) -> list[dict]:
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for d in documents:
        by_doc[d["metadata"]["document_id"]].append(d)

    cleaned: list[dict] = []
    for pages in by_doc.values():
        boiler = find_boilerplate(pages)
        for p in pages:
            raw = p["text"]
            if is_toc_page(raw):
                continue
            text = clean_text(_strip_boilerplate(raw, boiler))
            if len(text) < min_page_chars:
                continue
            cleaned.append({"text": text, "metadata": p["metadata"].copy()})
    return cleaned
