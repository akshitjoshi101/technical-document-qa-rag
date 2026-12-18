from src.rag.guardrails.citation_validator import normalize_citations, validate_citations

CHUNKS = [{"chunk_id": "a"}, {"chunk_id": "b"}]


def test_valid_tags_map_to_chunk_ids():
    result = validate_citations("Empty it [1]. Check it [1, 2].", CHUNKS)
    assert result["valid"] and result["cited_chunk_ids"] == ["a", "b"]


def test_missing_or_invented_citations_fail():
    assert not validate_citations("No tags here.", CHUNKS)["valid"]
    assert not validate_citations("Claim [7].", CHUNKS)["valid"]


def test_alternative_brackets_are_normalised():
    assert normalize_citations("Fact 【2†L1-L3】.") == "Fact [2]."
