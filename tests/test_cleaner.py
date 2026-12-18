from src.rag.ingestion.cleaner import clean_documents, clean_text, is_toc_page


def page(doc, n, text):
    return {"text": text, "metadata": {"document_id": doc, "page": n, "title": "T", "source": "s.pdf"}}


def test_clean_text_basics():
    out = clean_text("Hello\t\tworld  \n\n\n\n separa-\ntor works\n12\nPage 3 of 25")
    assert "Hello world" in out
    assert "separator works" in out          # hyphenation joined
    assert "\n\n\n" not in out
    assert "Page 3 of 25" not in out and "\n12\n" not in out


def test_dot_leaders_removed():
    assert "....." not in clean_text("1. Intro ........ 4")


def test_repeated_header_footer_removed_but_body_kept():
    topics = ["airlock valves", "fan bearings", "inlet wear", "hopper level", "drive belts",
              "gasket seals", "dust bins", "grounding straps"]
    pages = [page("d", n, f"Kice Industries, Inc.\nInspect the {t} before every shift.\nPage {n} of 9")
             for n, t in enumerate(topics, start=1)]
    out = clean_documents(pages)
    assert len(out) == 8
    assert all("Kice Industries" not in p["text"] for p in out)
    assert all("Inspect the" in p["text"] for p in out)


def test_short_doc_keeps_its_header():
    pages = [page("d", n, f"Title line\nBody {n} is long enough to survive cleaning ok") for n in (1, 2)]
    assert all("Title line" in p["text"] for p in clean_documents(pages))


def test_toc_page_dropped():
    toc = "\n".join(f"{i}. Section {i} ..........{i}" for i in range(1, 9))
    assert is_toc_page(toc)
    out = clean_documents([page("d", 1, toc), page("d", 2, "Real content about maintenance intervals here.")])
    assert [p["metadata"]["page"] for p in out] == [2]


def test_metadata_preserved_and_not_shared():
    src = [page("d", 1, "Some real body text that is long enough to keep around.")]
    out = clean_documents(src)
    assert out[0]["metadata"] == src[0]["metadata"] and out[0]["metadata"] is not src[0]["metadata"]
