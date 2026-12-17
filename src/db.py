"""SQLite store for orders and tickets.

``data/seed.sql`` builds ``data/support.db`` on first use (the .db file is
generated and gitignored). Every function takes ``customer_id`` explicitly;
callers pass the session identity, never anything the model produced.

Run directly for a demo::

    uv run --no-sync python src/db.py
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "support.db"
SEED_PATH = ROOT / "data" / "seed.sql"


def init_db(reset: bool = False) -> None:
    if reset and DB_PATH.exists():
        DB_PATH.unlink()
    if DB_PATH.exists():
        return
    con = sqlite3.connect(DB_PATH)
    try:
        con.executescript(SEED_PATH.read_text(encoding="utf-8"))
        con.commit()
    finally:
        con.close()


def _connect() -> sqlite3.Connection:
    if not DB_PATH.exists():
        init_db()
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


@contextmanager
def _open() -> Iterator[sqlite3.Connection]:
    con = _connect()
    try:
        yield con
    finally:
        con.close()


def _clean_order_id(order_id: str) -> str:
    return order_id.strip().lstrip("#").strip()


def get_order(order_id: str, customer_id: str) -> dict | None:
    """One order belonging to ``customer_id``, with its items. None otherwise."""
    oid = _clean_order_id(order_id)
    with _open() as con:
        row = con.execute(
            """
            SELECT id, status, placed_at, shipped_at, delivered_at,
                   carrier, tracking_no, total_paise
            FROM orders
            WHERE id = ? AND customer_id = ?
            """,
            (oid, customer_id),
        ).fetchone()
        if row is None:
            return None
        items = con.execute(
            """
            SELECT sku, name, qty, unit_paise, is_sale, is_final_sale
            FROM order_items
            WHERE order_id = ?
            ORDER BY sku
            """,
            (oid,),
        ).fetchall()

    return {
        "order_id": row["id"],
        "status": row["status"],
        "placed_at": row["placed_at"],
        "shipped_at": row["shipped_at"],
        "delivered_at": row["delivered_at"],
        "carrier": row["carrier"],
        "tracking_no": row["tracking_no"],
        "total_inr": row["total_paise"] / 100,
        "items": [
            {
                "sku": item["sku"],
                "name": item["name"],
                "qty": item["qty"],
                "unit_price_inr": item["unit_paise"] / 100,
                "on_sale": bool(item["is_sale"]),
                "final_sale": bool(item["is_final_sale"]),
            }
            for item in items
        ],
    }


def create_ticket(
    customer_id: str,
    reason: str,
    summary: str,
    order_id: str | None = None,
) -> int:
    """Open a support ticket for ``customer_id``; returns the new ticket id."""
    reason = reason.strip()
    summary = summary.strip()
    if not reason or not summary:
        raise ValueError("reason and summary are required")

    oid = _clean_order_id(order_id) if order_id else None
    with _open() as con:
        if oid is not None:
            owns = con.execute(
                "SELECT 1 FROM orders WHERE id = ? AND customer_id = ?",
                (oid, customer_id),
            ).fetchone()
            if owns is None:
                raise ValueError(f"order {oid!r} does not belong to this customer")

        cursor = con.execute(
            """
            INSERT INTO tickets (customer_id, order_id, reason, transcript, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                customer_id,
                oid,
                reason,
                summary,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ),
        )
        con.commit()
        return int(cursor.lastrowid)


def list_tickets(customer_id: str) -> list[dict]:
    with _open() as con:
        rows = con.execute(
            "SELECT id, order_id, reason, transcript, status, created_at "
            "FROM tickets WHERE customer_id = ? ORDER BY id",
            (customer_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def main() -> None:
    init_db(reset=True)
    with _open() as con:
        orders = con.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    print(f"db: {DB_PATH}  ({orders} orders, tickets reset)")

    order = get_order("1001", "CUST-001")
    assert order is not None
    print(
        f"\nget_order('1001', 'CUST-001') -> {order['status']}, "
        f"placed {order['placed_at']}, INR {order['total_inr']:.2f}"
    )
    for item in order["items"]:
        print(
            f"  - {item['name']} x{item['qty']}  sale={item['on_sale']} "
            f"final_sale={item['final_sale']}"
        )

    print(
        "\nget_order('1006', 'CUST-001') ->",
        get_order("1006", "CUST-001"),
        "(belongs to CUST-002)",
    )

    try:
        create_ticket("CUST-001", "test", "test", "1006")
    except ValueError as exc:
        print("create_ticket on foreign order ->", exc)

    tid = create_ticket(
        "CUST-001",
        "missing_parcel",
        "Order 1004: no tracking movement for over 10 business days.",
        "1004",
    )
    print(f"\ncreated ticket #{tid}:")
    for ticket in list_tickets("CUST-001"):
        print(
            f"  #{ticket['id']} [{ticket['status']}] {ticket['reason']} "
            f"order={ticket['order_id']} {ticket['created_at']}"
        )


if __name__ == "__main__":
    main()
