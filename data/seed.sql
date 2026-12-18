-- Demo data for the support assistant. Fictional customers and orders.
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS customers (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL   -- scrypt$<salt hex>$<hash hex>, never plaintext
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

-- Demo web logins (passwords are hashed with scrypt; these are demo
-- credentials shown on the login page: asha1234 / ravi1234).
INSERT INTO customers (id, name, email, password_hash) VALUES
    ('CUST-001', 'Asha Verma', 'asha@example.com',
     'scrypt$1631e1835931d829831c7e254287059e$ce3975b1a5475f3d7a00f7f943d7898309002a6be21c4a337786f40e6d6be8d5'),
    ('CUST-002', 'Ravi Singh', 'ravi@example.com',
     'scrypt$a8ea3e57abced2fda104edfbfb9a24ec$6a9299342cace863b06fb2edc3b5e2098964cfc976d88978fc6c0699a34bb62b');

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
     NULL, 'BlueDart', 'BD111222333IN', 59900),

    -- Electronics inside their 12-month warranty (delivered 2026-09-09).
    ('1007', 'CUST-001', 'delivered', '2026-09-05', '2026-09-06',
     '2026-09-09', 'BlueDart', 'BD200000007IN', 199900),
    -- CUST-002: general goods inside their 6-month warranty (delivered 2026-08-19).
    ('1008', 'CUST-002', 'delivered', '2026-08-15', '2026-08-16',
     '2026-08-19', 'Delhivery', 'DL200000008IN', 99900),
    -- CUST-002: apparel past its 30-day warranty and past the return window.
    ('1009', 'CUST-002', 'delivered', '2026-10-01', '2026-10-02',
     '2026-10-05', 'Ekart', 'EK200000009IN', 149900),
    -- Delivered two days ago with transit damage (48-hour report window).
    ('1010', 'CUST-001', 'delivered', '2026-12-14', '2026-12-15',
     '2026-12-16', 'BlueDart', 'BD200000010IN', 129900),
    -- CUST-002: final-sale item, not returnable for change of mind under v2 (R-3).
    ('1011', 'CUST-002', 'delivered', '2026-12-04', '2026-12-05',
     '2026-12-08', 'Delhivery', 'DL200000011IN', 299900),
    -- Pending, not dispatched yet: free cancellation under C-1.
    ('1012', 'CUST-001', 'pending', '2026-12-17', NULL,
     NULL, NULL, NULL, 199900),
    -- CUST-002: old 2025 order; loyalty points credited 2025-11-27, expired 2026-11-27.
    ('1013', 'CUST-002', 'delivered', '2025-11-15', '2025-11-16',
     '2025-11-20', 'Ekart', 'EK200000013IN', 349900),
    -- CUST-002 delivered regular item, delivered 2026-12-13.
    ('1014', 'CUST-002', 'delivered', '2026-12-10', '2026-12-11',
     '2026-12-13', 'BlueDart', 'BD200000014IN', 89900),
    -- CUST-002 sale item (not final sale), delivered 2026-12-12.
    ('1015', 'CUST-002', 'delivered', '2026-12-09', '2026-12-10',
     '2026-12-12', 'Delhivery', 'DL200000015IN', 199900),
    -- Mixed order: regular + sale + final sale, delivered 2026-12-12.
    ('1016', 'CUST-001', 'delivered', '2026-12-09', '2026-12-10',
     '2026-12-12', 'BlueDart', 'BD200000016IN', 589700),
    -- CUST-002: placed on the last day of v1 (2026-11-30): 14-day window applies,
    -- delivered 2026-12-08, so it is still returnable under v1 but not v2.
    ('1017', 'CUST-002', 'delivered', '2026-11-30', '2026-12-05',
     '2026-12-08', 'Delhivery', 'DL200000017IN', 149900),
    -- CUST-002 order cancelled before dispatch.
    ('1018', 'CUST-002', 'cancelled', '2026-12-02', NULL,
     NULL, NULL, NULL, 59900);

INSERT INTO order_items
    (order_id, sku, name, qty, unit_paise, is_sale, is_final_sale)
VALUES
    ('1001', 'LAMP-AUR', 'Aurora Desk Lamp', 1, 199900, 1, 0),
    ('1001', 'MUG-CER-2', 'Ceramic Mug Set', 1, 89900, 0, 0),
    ('1002', 'BUD-WRL-1', 'Wireless Earbuds', 1, 199900, 0, 0),
    ('1003', 'SHOE-TRL-9', 'Trail Runner Shoes', 1, 349900, 0, 0),
    ('1004', 'MAT-YOG-4', 'Yoga Mat', 1, 99900, 0, 0),
    ('1005', 'SHIRT-LIN-M', 'Linen Shirt', 1, 149900, 0, 0),
    ('1006', 'BOT-STL-1', 'Steel Bottle', 1, 59900, 0, 0),
    ('1007', 'BUD-WRL-1', 'Wireless Earbuds', 1, 199900, 0, 0),
    ('1008', 'MAT-YOG-4', 'Yoga Mat', 1, 99900, 0, 0),
    ('1009', 'SHIRT-LIN-M', 'Linen Shirt', 1, 149900, 0, 0),
    ('1010', 'VASE-CER-1', 'Ceramic Vase', 1, 129900, 0, 0),
    ('1011', 'JACKET-WIN-L', 'Winter Jacket', 1, 299900, 1, 1),
    ('1012', 'BUD-WRL-1', 'Wireless Earbuds', 1, 199900, 0, 0),
    ('1013', 'SHOE-TRL-9', 'Trail Runner Shoes', 1, 349900, 0, 0),
    ('1014', 'MUG-CER-2', 'Ceramic Mug Set', 1, 89900, 0, 0),
    ('1015', 'LAMP-AUR', 'Aurora Desk Lamp', 1, 199900, 1, 0),
    ('1016', 'MUG-CER-2', 'Ceramic Mug Set', 1, 89900, 0, 0),
    ('1016', 'LAMP-AUR', 'Aurora Desk Lamp', 1, 199900, 1, 0),
    ('1016', 'JACKET-WIN-L', 'Winter Jacket', 1, 299900, 1, 1),
    ('1017', 'SHIRT-LIN-M', 'Linen Shirt', 1, 149900, 0, 0),
    ('1018', 'BOT-STL-1', 'Steel Bottle', 1, 59900, 0, 0);
