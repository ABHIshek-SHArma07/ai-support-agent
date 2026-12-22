"""Shared test configuration.

Tests import the application modules directly from ``src/`` (the same way the
scripts in ``src/`` import each other), and every test that touches the
database uses a throwaway copy built from ``data/seed.sql``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import db  # needs SRC on sys.path first


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """Point ``db`` at a fresh seeded SQLite file inside ``tmp_path``."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "support.db")
    db.init_db()
    return db
