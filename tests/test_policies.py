"""Policy Markdown parsing and version metadata."""

from __future__ import annotations

import pytest

import policies
from ingest import date_int

VALID_POLICY = """\
---
doc_id: testdoc
version: 1
effective_from: 2026-01-01
effective_to: 2026-06-30
title: Test policy
---

## T-1 First clause

Some clause text that is long enough to be a citation.

## T-2 Second clause

Another clause body with enough words in it.
"""


def _write(tmp_path, name: str, text: str):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_load_policies_reads_the_real_corpus():
    clauses = policies.load_policies()

    assert len(clauses) == 39
    assert len({clause.id for clause in clauses}) == 39
    assert {clause.doc_id for clause in clauses} == {
        "cancellations",
        "damaged_goods",
        "loyalty",
        "payments",
        "returns",
        "shipping",
        "warranty",
    }
    for clause in clauses:
        assert clause.text.strip(), f"empty clause {clause.id}"
        assert clause.clause_id
        assert clause.effective_from


def test_returns_has_two_versions_with_separate_windows():
    clauses = [c for c in policies.load_policies() if c.doc_id == "returns"]
    by_version = {clause.version: clause for clause in clauses}

    assert set(by_version) == {"1", "2"}
    assert by_version["1"].effective_from == "2024-01-01"
    assert by_version["1"].effective_to == "2026-12-01"
    assert by_version["2"].effective_from == "2026-12-01"
    assert by_version["2"].effective_to is None


def test_parse_file_extracts_clauses_and_metadata(tmp_path):
    path = _write(tmp_path, "test.md", VALID_POLICY)
    clauses = policies.parse_file(path)

    assert [clause.clause_id for clause in clauses] == ["T-1", "T-2"]
    assert [clause.title for clause in clauses] == ["First clause", "Second clause"]
    assert clauses[0].doc_id == "testdoc"
    assert clauses[0].version == "1"
    assert clauses[0].effective_to == "2026-06-30"
    assert clauses[0].text == "Some clause text that is long enough to be a citation."
    assert clauses[0].id == "testdoc:v1:T-1"


def test_parse_file_allows_open_ended_policy(tmp_path):
    text = VALID_POLICY.replace("effective_to: 2026-06-30", "effective_to:")
    clauses = policies.parse_file(_write(tmp_path, "open.md", text))
    assert clauses[0].effective_to is None


def test_missing_front_matter_is_an_error(tmp_path):
    path = _write(tmp_path, "bad.md", "## A-1 No front matter\n\nBody text.\n")
    with pytest.raises(ValueError, match="front matter"):
        policies.parse_file(path)


def test_missing_required_metadata_is_an_error(tmp_path):
    text = VALID_POLICY.replace("doc_id: testdoc\n", "")
    path = _write(tmp_path, "bad.md", text)
    with pytest.raises(ValueError, match="missing front matter keys"):
        policies.parse_file(path)


def test_file_without_clause_headings_is_an_error(tmp_path):
    text = "---\ndoc_id: x\nversion: 1\neffective_from: 2026-01-01\n---\n\nJust prose.\n"
    path = _write(tmp_path, "bad.md", text)
    with pytest.raises(ValueError, match="no '## <clause_id>' headings"):
        policies.parse_file(path)


def test_duplicate_clause_ids_in_a_file_are_an_error(tmp_path):
    text = VALID_POLICY + "\n## T-1 Duplicate\n\nMore text for the duplicate.\n"
    path = _write(tmp_path, "dup.md", text)
    with pytest.raises(ValueError, match="duplicate clause ids"):
        policies.parse_file(path)


def test_duplicate_clause_ids_across_files_are_an_error(tmp_path):
    _write(tmp_path, "a.md", VALID_POLICY)
    _write(tmp_path, "b.md", VALID_POLICY)
    with pytest.raises(ValueError, match="duplicate clause id across files"):
        policies.load_policies(tmp_path)


def test_effective_to_must_be_after_effective_from(tmp_path):
    text = VALID_POLICY.replace("effective_to: 2026-06-30", "effective_to: 2025-12-31")
    path = _write(tmp_path, "bad.md", text)
    with pytest.raises(ValueError, match="effective_to must be after effective_from"):
        policies.parse_file(path)


def test_date_int_format():
    assert date_int("2026-11-30") == 20261130
    assert date_int("2026-12-01") == 20261201
