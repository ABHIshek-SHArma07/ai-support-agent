"""Citation verification and date-filtered policy retrieval."""

from __future__ import annotations

import shutil

import pytest

from retrieval import Citation, RetrievedClause, normalize, verify_citation

CLAUSE_TEXT = "Returned items must be shipped in \"as new\" condition - with tags attached."
QUOTE = "Returned items must be shipped in \"as new\" condition - with tags attached."


def _clause(
    clause_id: str = "R-1",
    text: str = CLAUSE_TEXT,
    *,
    doc_id: str = "returns",
    version: str = "1",
) -> RetrievedClause:
    return RetrievedClause(
        chunk_id=f"{doc_id}:v{version}:{clause_id}",
        doc_id=doc_id,
        version=version,
        clause_id=clause_id,
        title="Test clause",
        text=text,
        effective_from=20240101,
        effective_to=99991231,
        distance=0.1,
    )


# --- citation guardrail ----------------------------------------------------


def test_real_quote_verifies():
    citation = Citation(clause_id="R-1", quote=QUOTE)
    assert verify_citation(citation, [_clause()]) is True


def test_invented_number_fails_verification():
    citation = Citation(
        clause_id="R-1",
        quote='Returned items must be shipped in "as new" condition - with 30 tags attached.',
    )
    assert verify_citation(citation, [_clause()]) is False


def test_short_quote_fails_verification():
    assert len("with tags attached") < 20
    citation = Citation(clause_id="R-1", quote="with tags attached")
    assert verify_citation(citation, [_clause()]) is False


def test_wrong_clause_id_fails_verification():
    citation = Citation(clause_id="R-2", quote=QUOTE)
    assert verify_citation(citation, [_clause(clause_id="R-1")]) is False


def test_clause_not_retrieved_this_turn_fails_verification():
    citation = Citation(clause_id="R-1", quote=QUOTE)
    assert verify_citation(citation, []) is False
    unrelated = _clause(
        clause_id="W-1",
        doc_id="warranty",
        text="Warranty lasts twelve months from the delivery date.",
    )
    assert verify_citation(citation, [unrelated]) is False


def test_typographic_variants_match():
    # Curly quotes and an em dash instead of the clause's straight quotes / hyphen.
    citation = Citation(
        clause_id="R-1",
        quote="shipped in \u201cas new\u201d condition \u2014 with tags attached",
    )
    assert verify_citation(citation, [_clause()]) is True


def test_non_breaking_hyphen_matches():
    clause = _clause(text="Keep the original invoice-copy with the returned parcel.")
    citation = Citation(
        clause_id="R-1", quote="Keep the original invoice\u2011copy with the returned parcel."
    )
    assert verify_citation(citation, [clause]) is True


def test_case_and_whitespace_are_ignored():
    citation = Citation(
        clause_id="R-1",
        quote='  RETURNED   ITEMS must be shipped in "AS NEW" condition - with tags attached. ',
    )
    assert verify_citation(citation, [_clause()]) is True


def test_normalize_folds_typography():
    assert normalize("A\u2011B \u201cc\u201d \u2014 d\u200b") == 'a-b "c" - d'


# --- date-filtered retrieval (builds a temporary Chroma index) -------------


@pytest.fixture(scope="module")
def indexed_retrieval(tmp_path_factory):
    import ingest
    import retrieval

    chroma_dir = tmp_path_factory.mktemp("chroma") / "policies"
    old_ingest = ingest.CHROMA_PATH
    old_retrieval = retrieval.CHROMA_PATH
    old_store = retrieval._store
    ingest.CHROMA_PATH = chroma_dir
    try:
        try:
            ingest.ingest()
        except Exception as exc:  # noqa: BLE001 - e.g. embedding model not cached and offline
            pytest.skip(f"could not build temporary policy index: {exc}")
        retrieval.CHROMA_PATH = chroma_dir
        retrieval._store = None
        yield retrieval
    finally:
        ingest.CHROMA_PATH = old_ingest
        retrieval.CHROMA_PATH = old_retrieval
        retrieval._store = old_store
        shutil.rmtree(chroma_dir, ignore_errors=True)


def test_search_policy_rejects_empty_query(indexed_retrieval):
    with pytest.raises(ValueError, match="query must not be empty"):
        indexed_retrieval.search_policy("   ", "2026-12-05")


def test_search_policy_returns_the_version_in_force_on_the_purchase_date(indexed_retrieval):
    query = "How many days do I have to return an item?"

    old_hits = indexed_retrieval.search_policy(query, "2026-11-28")
    new_hits = indexed_retrieval.search_policy(query, "2026-12-05")

    assert old_hits[0].chunk_id == "returns:v1:R-1"
    assert old_hits[0].version == "1"
    assert "14 days" in old_hits[0].text

    assert new_hits[0].chunk_id == "returns:v2:R-1"
    assert new_hits[0].version == "2"
    assert "7 days" in new_hits[0].text


def test_search_policy_filters_out_versions_not_in_force(indexed_retrieval):
    query = "return policy"

    old_hits = indexed_retrieval.search_policy(query, "2026-11-28")
    new_hits = indexed_retrieval.search_policy(query, "2026-12-05")

    for clause in old_hits:
        assert clause.effective_from <= 20261128 < clause.effective_to
        if clause.doc_id == "returns":
            assert clause.version == "1"
    for clause in new_hits:
        assert clause.effective_from <= 20261205 < clause.effective_to
        if clause.doc_id == "returns":
            assert clause.version == "2"


def test_search_policy_version_boundaries(indexed_retrieval):
    # v1's effective_to is 2026-12-01 (exclusive): v1 is in force through
    # 2026-11-30, and v2 starts on 2026-12-01 with no gap or overlap.
    last_old_day = indexed_retrieval.search_policy("return window", "2026-11-30")
    first_new_day = indexed_retrieval.search_policy("return window", "2026-12-01")

    assert last_old_day[0].chunk_id == "returns:v1:R-1"
    assert first_new_day[0].chunk_id == "returns:v2:R-1"


def test_retrieved_quote_verifies_but_invented_quote_does_not(indexed_retrieval):
    hits = indexed_retrieval.search_policy(
        "How many days do I have to return an item?", "2026-11-28"
    )
    top = hits[0]

    good = Citation(
        clause_id=top.clause_id,
        quote="You may return most items within 14 days of delivery.",
    )
    bad = Citation(
        clause_id=top.clause_id,
        quote="You may return most items within 30 days of delivery.",
    )
    assert verify_citation(good, hits) is True
    assert verify_citation(bad, hits) is False
