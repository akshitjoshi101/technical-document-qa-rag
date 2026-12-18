from pathlib import Path

from src.rag.ingestion.loader import load_pdf, make_doc_id, pretty_title
from src.rag.ingestion.pipeline import ingest_pdf
from src.rag.retrieval.dense import dense_search
from src.rag.vectorstore import chroma_store
from tests.conftest import make_pdf

BODY = ("The cyclone inlet must be inspected every month for abrasive wear. "
        "Check the airlock valve seals and the discharge hopper for blockages. ") * 4


def test_doc_id_same_name_different_content_differs(tmp_path):
    a = make_pdf(tmp_path / "manual.pdf", [BODY])
    sub = tmp_path / "other"; sub.mkdir()
    b = make_pdf(sub / "manual.pdf", [BODY + " Extra revision text."])
    ida = load_pdf(a)[0]["metadata"]["document_id"]
    idb = load_pdf(b)[0]["metadata"]["document_id"]
    assert ida != idb and ida.startswith("manual-") and idb.startswith("manual-")


def test_doc_id_same_content_is_stable(tmp_path):
    a = make_pdf(tmp_path / "x.pdf", [BODY])
    assert load_pdf(a)[0]["metadata"]["document_id"] == load_pdf(a)[0]["metadata"]["document_id"]


def test_display_name_used_for_uploads(tmp_path):
    p = make_pdf(tmp_path / "abc123.pdf", [BODY])
    meta = load_pdf(p, display_name="D13 Cyclone Report.pdf")[0]["metadata"]
    assert meta["source"] == "D13 Cyclone Report.pdf" and meta["document_id"].startswith("d13-cyclone-report-")


def test_title_selection():
    # word-processor prefix/extension stripped, informative remainder kept
    assert pretty_title(Path("SOP_Cyclone.pdf"), "Microsoft Word - DGS SoP (Cyclone) - 2021 Final.docx") \
        == "DGS SoP (Cyclone) - 2021 Final"
    assert pretty_title(Path("x.pdf"), "Design of Cyclone Dust Collector") == "Design of Cyclone Dust Collector"
    # good file name beats nothing
    assert pretty_title(Path("Cyclone_Emission_Control.pdf"), "") == "Cyclone Emission Control"


def test_hash_like_names_fall_back_to_first_heading():
    page1 = "172-65231MA-03 (DC7) 6 Oct 2021\nCyclone Separator DC7\nCopyright \u00a9 2021"
    assert pretty_title(Path("172-65231ma.pdf"), "", page1) == "Cyclone Separator DC7"
    assert pretty_title(Path("D13.pdf"), "", "DESIGN OF CYCLONE DUST COLLECTOR\nA project report") \
        == "Design Of Cyclone Dust Collector"


def test_ingest_then_search(temp_store):
    pdf = make_pdf(temp_store / "manual.pdf", [BODY, "Lubricate the fan bearings every 500 hours of operation. " * 6])
    r = ingest_pdf(pdf, "alice")
    assert r["status"] == "indexed" and r["chunks"] >= 2
    hits = dense_search("how often lubricate fan bearings", "alice", k=3)
    assert hits and hits[0]["metadata"]["page"] == 2
    assert hits[0]["chunk_id"].startswith(r["document_id"] + "_p002_c")


def test_reingest_is_idempotent(temp_store):
    pdf = make_pdf(temp_store / "m.pdf", [BODY])
    assert ingest_pdf(pdf, "alice")["status"] == "indexed"
    n = chroma_store.count("alice")
    assert ingest_pdf(pdf, "alice")["status"] == "already_indexed"
    assert chroma_store.count("alice") == n


def test_pdf_without_text_reports_no_text(temp_store):
    import pymupdf
    p = temp_store / "blank.pdf"
    d = pymupdf.open(); d.new_page(); d.save(str(p)); d.close()
    assert ingest_pdf(p, "alice")["status"] == "no_text"


def test_missing_file_reports_failed_not_crash(temp_store):
    assert ingest_pdf(temp_store / "nope.pdf", "alice")["status"] == "failed"
