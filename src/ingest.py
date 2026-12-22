"""Embed the parsed policy clauses and store them in Chroma.

Run from the project root::

    uv run --no-sync python src/ingest.py
"""

from __future__ import annotations

from pathlib import Path

import chromadb
from fastembed import TextEmbedding
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from policies import Clause, load_policies

ROOT = Path(__file__).resolve().parent.parent
CHROMA_PATH = ROOT / "data" / "chroma"
COLLECTION = "policies"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
OPEN_END = 99991231  # 9999-12-31; Chroma metadata cannot store None


def date_int(iso: str) -> int:
    """'2026-11-30' -> 20261130, so Chroma range filters work on dates."""
    return int(iso.replace("-", ""))


def _date_iso(value: int) -> str:
    text = str(value)
    return f"{text[:4]}-{text[4:6]}-{text[6:]}"


class FastEmbed(Embeddings):
    """LangChain ``Embeddings`` interface on top of FastEmbed."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model = TextEmbedding(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, vector)) for vector in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return list(map(float, next(iter(self.model.query_embed(text)))))


def to_document(clause: Clause) -> Document:
    # Embed the clause title with the body: titles ("Return window for sale
    # items", "General goods") carry the words customers ask with. The original
    # body is kept in metadata so citation quotes are still checked against it.
    return Document(
        page_content=f"{clause.title}. {clause.text}",
        metadata={
            "doc_id": clause.doc_id,
            "version": clause.version,
            "clause_id": clause.clause_id,
            "title": clause.title,
            "text": clause.text,
            "effective_from": date_int(clause.effective_from),
            "effective_to": date_int(clause.effective_to) if clause.effective_to else OPEN_END,
        },
    )


def reset_collection() -> None:
    """Drop the collection so a re-run does not keep stale clauses."""
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    names = {getattr(c, "name", c) for c in client.list_collections()}
    if COLLECTION in names:
        client.delete_collection(COLLECTION)


def ingest() -> tuple[Chroma, list[Clause]]:
    clauses = load_policies()
    documents = [to_document(clause) for clause in clauses]
    reset_collection()

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=FastEmbed(),
        ids=[clause.id for clause in clauses],
        collection_name=COLLECTION,
        persist_directory=str(CHROMA_PATH),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    return vector_store, clauses


def main() -> None:
    vector_store, clauses = ingest()
    collection = vector_store._collection
    print(f"stored {collection.count()} clauses in {CHROMA_PATH}")
    assert collection.count() == len(clauses), "count mismatch after ingest"

    got = collection.get(
        ids=["returns:v1:R-1", "returns:v2:R-1"],
        include=["documents", "metadatas"],
    )
    for cid, meta, text in zip(got["ids"], got["metadatas"], got["documents"]):
        start = _date_iso(meta["effective_from"])
        end = _date_iso(meta["effective_to"])
        print(f"  {cid:18} {start} -> {end:10} {text[:58]}...")


if __name__ == "__main__":
    main()
