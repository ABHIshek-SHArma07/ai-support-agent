"""Parse policy markdown files into clause records.

A policy file looks like this::

    ---
    doc_id: returns
    version: 1
    effective_from: 2024-01-01
    effective_to: 2026-11-30
    title: Returns and refunds
    ---

    ## R-1 Return window

    You may return most items within 14 days of delivery.

The block between the ``---`` fences is metadata. Every ``##`` heading starts
one clause, and the text under it (up to the next ``##``) is that clause's body.

Run directly to print every clause::

    python src/policies.py
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"
REQUIRED_META = ("doc_id", "version", "effective_from")
HEADING = re.compile(r"^## (\S+)[ \t]*(.*)$", re.MULTILINE)
FRONT_MATTER = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


@dataclass(frozen=True)
class Clause:
    doc_id: str
    version: str
    clause_id: str
    title: str
    effective_from: str
    effective_to: str | None
    text: str

    @property
    def id(self) -> str:
        return f"{self.doc_id}:v{self.version}:{self.clause_id}"


def _split_front_matter(raw: str) -> tuple[dict[str, str], str]:
    match = FRONT_MATTER.match(raw)
    if not match:
        raise ValueError("file does not start with a --- front matter block")

    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise ValueError(f"bad front matter line: {line!r}")
        meta[key.strip()] = value.strip()

    missing = [key for key in REQUIRED_META if not meta.get(key)]
    if missing:
        raise ValueError(f"missing front matter keys: {missing}")
    return meta, raw[match.end():]


def parse_file(path: Path) -> list[Clause]:
    raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    meta, body = _split_front_matter(raw)

    headings = list(HEADING.finditer(body))
    if not headings:
        raise ValueError(f"{path.name}: no '## <clause_id>' headings found")

    clauses: list[Clause] = []
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(body)
        text = " ".join(body[heading.end():end].split())
        clause_id = heading.group(1)
        if not text:
            raise ValueError(f"{path.name}: {clause_id} has no text")
        clauses.append(
            Clause(
                doc_id=meta["doc_id"],
                version=meta["version"],
                clause_id=clause_id,
                title=heading.group(2).strip(),
                effective_from=meta["effective_from"],
                effective_to=meta.get("effective_to") or None,
                text=text,
            )
        )

    ids = [clause.clause_id for clause in clauses]
    duplicates = {clause_id for clause_id in ids if ids.count(clause_id) > 1}
    if duplicates:
        raise ValueError(f"{path.name}: duplicate clause ids {sorted(duplicates)}")

    start = date.fromisoformat(clauses[0].effective_from)
    end_raw = clauses[0].effective_to
    if end_raw and date.fromisoformat(end_raw) <= start:
        raise ValueError(f"{path.name}: effective_to must be after effective_from")

    return clauses


def load_policies(directory: Path = POLICY_DIR) -> list[Clause]:
    clauses = [
        clause
        for path in sorted(directory.glob("*.md"))
        for clause in parse_file(path)
    ]

    seen: set[str] = set()
    for clause in clauses:
        if clause.id in seen:
            raise ValueError(f"duplicate clause id across files: {clause.id}")
        seen.add(clause.id)

    return clauses


def main() -> None:
    clauses = load_policies()
    for clause in clauses:
        window = f"{clause.effective_from} -> {clause.effective_to or 'open'}"
        print(f"{clause.id:22} {window:26} {clause.title[:32]:32} {clause.text[:48]}")
    files = len(list(POLICY_DIR.glob("*.md")))
    docs = len({clause.doc_id for clause in clauses})
    print(f"\n{len(clauses)} clauses from {files} files / {docs} doc_ids")


if __name__ == "__main__":
    main()
