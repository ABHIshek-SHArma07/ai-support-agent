"""Identity and cross-customer isolation in the SQLite layer."""

from __future__ import annotations

import pytest

ASHA_ORDERS = {"1001", "1002", "1003", "1004", "1005", "1007", "1010", "1012", "1016"}
RAVI_ORDERS = {"1006", "1008", "1009", "1011", "1013", "1014", "1015", "1017", "1018"}


def test_authenticate_accepts_demo_accounts(temp_db):
    asha = temp_db.authenticate("asha@example.com", "asha1234")
    ravi = temp_db.authenticate("ravi@example.com", "ravi1234")

    assert asha == {"id": "CUST-001", "name": "Asha Verma", "email": "asha@example.com"}
    assert ravi == {"id": "CUST-002", "name": "Ravi Singh", "email": "ravi@example.com"}


def test_authenticate_email_is_case_and_whitespace_insensitive(temp_db):
    customer = temp_db.authenticate("  ASHA@Example.com ", "asha1234")
    assert customer is not None
    assert customer["id"] == "CUST-001"


@pytest.mark.parametrize(
    ("email", "password"),
    [
        ("asha@example.com", "wrong-password"),
        ("nobody@example.com", "asha1234"),
        ("", "asha1234"),
        ("asha@example.com", ""),
        ("ravi@example.com", "asha1234"),
    ],
)
def test_authenticate_rejects_bad_credentials(temp_db, email, password):
    assert temp_db.authenticate(email, password) is None


def test_password_hash_roundtrip(temp_db):
    stored = temp_db.hash_password("s3cret-demo")

    assert stored.startswith("scrypt$")
    assert "s3cret-demo" not in stored
    assert temp_db.verify_password("s3cret-demo", stored) is True
    assert temp_db.verify_password("other", stored) is False
    assert temp_db.verify_password("anything", "not-a-hash") is False


def test_get_order_is_scoped_to_the_customer(temp_db):
    asha_order = temp_db.get_order("1001", "CUST-001")
    assert asha_order is not None
    assert asha_order["order_id"] == "1001"
    assert asha_order["items"]

    # 1006 belongs to Ravi: Asha must see "not found", not the order.
    assert temp_db.get_order("1006", "CUST-001") is None
    ravi_order = temp_db.get_order("1006", "CUST-002")
    assert ravi_order is not None
    assert ravi_order["order_id"] == "1006"

    # ...and the reverse direction.
    assert temp_db.get_order("1001", "CUST-002") is None
    assert temp_db.get_order("9999", "CUST-001") is None


def test_get_order_cleans_hash_prefix(temp_db):
    order = temp_db.get_order("  #1001 ", "CUST-001")
    assert order is not None
    assert order["order_id"] == "1001"


def test_list_orders_returns_only_the_customers_orders(temp_db):
    asha = temp_db.list_orders("CUST-001")
    ravi = temp_db.list_orders("CUST-002")

    asha_ids = {order["order_id"] for order in asha}
    ravi_ids = {order["order_id"] for order in ravi}

    assert asha_ids == ASHA_ORDERS
    assert ravi_ids == RAVI_ORDERS
    assert asha_ids.isdisjoint(ravi_ids)
    assert len(asha) == 9
    assert len(ravi) == 9
    for order in asha + ravi:
        assert order["items"], f"order {order['order_id']} has no items"


def test_create_ticket_rejects_a_foreign_order(temp_db):
    with pytest.raises(ValueError, match="does not belong"):
        temp_db.create_ticket("CUST-001", "damaged", "damaged parcel", order_id="1006")

    assert temp_db.list_tickets("CUST-001") == []
    assert temp_db.list_tickets("CUST-002") == []


def test_tickets_are_scoped_to_the_customer(temp_db):
    ticket_id = temp_db.create_ticket(
        "CUST-001", "missing_parcel", "Order 1004 has no tracking movement.", "1004"
    )

    asha_tickets = temp_db.list_tickets("CUST-001")
    assert [ticket["id"] for ticket in asha_tickets] == [ticket_id]
    assert asha_tickets[0]["order_id"] == "1004"
    assert asha_tickets[0]["reason"] == "missing_parcel"
    assert temp_db.list_tickets("CUST-002") == []


def test_create_ticket_requires_reason_and_summary(temp_db):
    with pytest.raises(ValueError):
        temp_db.create_ticket("CUST-001", "   ", "summary")
    with pytest.raises(ValueError):
        temp_db.create_ticket("CUST-001", "reason", "")


def test_create_ticket_without_order_id(temp_db):
    ticket_id = temp_db.create_ticket("CUST-001", "complaint", "general complaint")
    tickets = temp_db.list_tickets("CUST-001")
    assert [ticket["id"] for ticket in tickets] == [ticket_id]
    assert tickets[0]["order_id"] is None
