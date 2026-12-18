"""SQLite store for orders and tickets.

``data/seed.sql`` builds ``data/support.db`` on first use (the .db file is
generated and gitignored). Every function takes ``customer_id`` explicitly;
callers pass the session identity, never anything the model produced.

Run directly for a demo::

    uv run --no-sync python src/db.py
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "support.db"
SEED_PATH = ROOT / "data" / "seed.sql"

# scrypt parameters for demo password hashes stored in seed.sql.
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**14, 8, 1
_DUMMY_HASH = "scrypt$" + "00" * 16 + "$" + "00" * 32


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


def hash_password(password: str) -> str:
    """Return ``scrypt$<salt hex>$<hash hex>`` for storing in the DB."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=32,
    )
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time check of ``password`` against a stored hash."""
    try:
        scheme, salt_hex, hash_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except ValueError:
        return False
    actual = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=len(expected),
    )
    return hmac.compare_digest(actual, expected)


def authenticate(email: str, password: str) -> dict | None:
    """Return ``{'id', 'name', 'email'}`` iff the credentials match, else None.

    Unknown email and wrong password both return None and do the same
    scrypt work, so the response does not reveal which part was wrong.
    """
    if not email.strip() or not password:
        return None
    with _open() as con:
        row = con.execute(
            "SELECT id, name, email, password_hash FROM customers "
            "WHERE lower(email) = ?",
            (email.strip().casefold(),),
        ).fetchone()
    stored = row["password_hash"] if row is not None else _DUMMY_HASH
    if not verify_password(password, stored) or row is None:
        return None
    return {"id": row["id"], "name": row["name"], "email": row["email"]}


def _item_dict(item: sqlite3.Row) -> dict:
    return {
        "sku": item["sku"],
        "name": item["name"],
        "qty": item["qty"],
        "unit_price_inr": item["unit_paise"] / 100,
        "on_sale": bool(item["is_sale"]),
        "final_sale": bool(item["is_final_sale"]),
    }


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
        "items": [_item_dict(item) for item in items],
    }


def list_orders(customer_id: str) -> list[dict]:
    """All orders belonging to ``customer_id``, with items, ordered by id."""
    with _open() as con:
        order_rows = con.execute(
            """
            SELECT id, status, placed_at, shipped_at, delivered_at,
                   carrier, tracking_no, total_paise
            FROM orders
            WHERE customer_id = ?
            ORDER BY id
            """,
            (customer_id,),
        ).fetchall()
        item_rows = con.execute(
            """
            SELECT i.order_id, i.sku, i.name, i.qty, i.unit_paise,
                   i.is_sale, i.is_final_sale
            FROM order_items AS i
            JOIN orders AS o ON o.id = i.order_id
            WHERE o.customer_id = ?
            ORDER BY i.order_id, i.sku
            """,
            (customer_id,),
        ).fetchall()

    items_by_order: dict[str, list[dict]] = {}
    for item in item_rows:
        items_by_order.setdefault(item["order_id"], []).append(_item_dict(item))

    return [
        {
            "order_id": row["id"],
            "status": row["status"],
            "placed_at": row["placed_at"],
            "shipped_at": row["shipped_at"],
            "delivered_at": row["delivered_at"],
            "carrier": row["carrier"],
            "tracking_no": row["tracking_no"],
            "total_inr": row["total_paise"] / 100,
            "items": items_by_order.get(row["id"], []),
        }
        for row in order_rows
    ]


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

    print("\nauthenticate('asha@example.com', 'asha1234') ->", authenticate("asha@example.com", "asha1234"))
    print("  wrong password ->", authenticate("asha@example.com", "wrong"))
    print("  unknown email  ->", authenticate("nobody@example.com", "x"))

    ravi_orders = list_orders("CUST-002")
    print(f"\nlist_orders('CUST-002') -> {len(ravi_orders)} orders")
    for order_summary in ravi_orders:
        names = ", ".join(item["name"] for item in order_summary["items"])
        print(f"  #{order_summary['order_id']} {order_summary['status']:10} {names}")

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
