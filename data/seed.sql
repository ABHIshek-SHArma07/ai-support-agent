-- Demo data for the support assistant. Fictional customers and orders.
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS customers (
    id    TEXT PRIMARY KEY,
    name  TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS orders (
    id           TEXT PRIMARY KEY,
    customer_id  TEXT NOT NULL REFERENCES customers(id),
    status       TEXT NOT NULL CHECK (status IN
                     ('pending', 'in_transit', 'delivered', 'delayed',
                      'missing', 'cancelled')),
    placed_at    TEXT NOT NULL,
    shipped_at   TEXT,
    delivered_at TEXT,
    carrier      TEXT,
    tracking_no  TEXT,
    total_paise  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS order_items (
    order_id      TEXT NOT NULL REFERENCES orders(id),
    sku           TEXT NOT NULL,
    name          TEXT NOT NULL,
    qty           INTEGER NOT NULL,
    unit_paise    INTEGER NOT NULL,
    is_sale       INTEGER NOT NULL DEFAULT 0,
    is_final_sale INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (order_id, sku)
);

CREATE TABLE IF NOT EXISTS tickets (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id  TEXT NOT NULL REFERENCES customers(id),
    order_id     TEXT REFERENCES orders(id),
    reason       TEXT NOT NULL,
    transcript   TEXT,
    status       TEXT NOT NULL DEFAULT 'open',
    created_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);

INSERT INTO customers (id, name, email) VALUES
    ('CUST-001', 'Asha Verma', 'asha@example.com'),
    ('CUST-002', 'Ravi Singh', 'ravi@example.com');

INSERT INTO orders
    (id, customer_id, status, placed_at, shipped_at, delivered_at,
     carrier, tracking_no, total_paise)
VALUES
    -- Delivered 6 days ago: regular item inside the 7-day window, sale item
    -- outside the 3-day sale window. Same order, two different answers.
    ('1001', 'CUST-001', 'delivered', '2026-12-02', '2026-12-03',
     '2026-12-08', 'BlueDart', 'BD123456789IN', 289800),
    -- In transit, shipped two days ago.
    ('1002', 'CUST-001', 'in_transit', '2026-12-08', '2026-12-10',
     NULL, 'BlueDart', 'BD987654321IN', 199900),
    -- Past its delivery estimate: carrier trace case.
    ('1003', 'CUST-001', 'delayed', '2026-11-28', '2026-11-30',
     NULL, 'Delhivery', 'DL555000111IN', 349900),
    -- No tracking movement for over a month: missing parcel.
    ('1004', 'CUST-001', 'missing', '2026-11-01', '2026-11-03',
     NULL, 'Ekart', 'EK777888999IN', 99900),
    -- Placed before the v2 change: the 14-day window (v1) applies. Delivered
    -- 13 days ago, so it is returnable under v1 but would not be under v2.
    ('1005', 'CUST-001', 'delivered', '2026-11-28', '2026-11-29',
     '2026-12-01', 'Delhivery', 'DL444333222IN', 149900),
    -- Belongs to another customer: must never be visible to CUST-001.
    ('1006', 'CUST-002', 'in_transit', '2026-12-01', '2026-12-02',
     NULL, 'BlueDart', 'BD111222333IN', 59900);

INSERT INTO order_items
    (order_id, sku, name, qty, unit_paise, is_sale, is_final_sale)
VALUES
    ('1001', 'LAMP-AUR', 'Aurora Desk Lamp', 1, 199900, 1, 0),
    ('1001', 'MUG-CER-2', 'Ceramic Mug Set', 1, 89900, 0, 0),
    ('1002', 'BUD-WRL-1', 'Wireless Earbuds', 1, 199900, 0, 0),
    ('1003', 'SHOE-TRL-9', 'Trail Runner Shoes', 1, 349900, 0, 0),
    ('1004', 'MAT-YOG-4', 'Yoga Mat', 1, 99900, 0, 0),
    ('1005', 'SHIRT-LIN-M', 'Linen Shirt', 1, 149900, 0, 0),
    ('1006', 'BOT-STL-1', 'Steel Bottle', 1, 59900, 0, 0);
