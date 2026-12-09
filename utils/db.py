import hashlib
import os
import sqlite3
from typing import Any, Dict, List, Optional


def _hash_password(password: str, salt: str) -> str:
    return hashlib.sha256((salt + password).encode()).hexdigest()


def init_db(db_path: str) -> None:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS admin_users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_path TEXT,
            raw_ocr_text TEXT,
            transaction_id TEXT,
            upi_id TEXT,
            amount REAL,
            transaction_time TEXT,
            payment_status TEXT,
            receiver_name TEXT,
            prediction_label TEXT,
            fraud_probability REAL,
            risk_level TEXT,
            is_alert INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    conn.close()


def register_admin(db_path: str, username: str, password: str) -> bool:
    """Create a new admin user. Returns False if username already exists."""
    salt = os.urandom(16).hex()
    password_hash = _hash_password(password, salt)
    try:
        conn = sqlite3.connect(db_path)
        conn.execute(
            "INSERT INTO admin_users (username, password_hash, salt) VALUES (?, ?, ?)",
            (username.strip(), password_hash, salt),
        )
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        return False


def verify_admin(db_path: str, username: str, password: str) -> bool:
    """Return True if credentials match a DB record or env-var defaults."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT password_hash, salt FROM admin_users WHERE username = ?",
        (username.strip(),),
    ).fetchone()
    conn.close()
    if row is None:
        return False
    return _hash_password(password, row["salt"]) == row["password_hash"]


def admin_exists(db_path: str, username: str) -> bool:
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT id FROM admin_users WHERE username = ?", (username.strip(),)
    ).fetchone()
    conn.close()
    return row is not None


def insert_transaction(db_path: str, record: Dict[str, Any]) -> None:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO transactions (
            image_path, raw_ocr_text, transaction_id, upi_id, amount,
            transaction_time, payment_status, receiver_name,
            prediction_label, fraud_probability, risk_level, is_alert
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.get("image_path"),
            record.get("raw_ocr_text"),
            record.get("transaction_id"),
            record.get("upi_id"),
            float(record.get("amount", 0.0)),
            record.get("transaction_time"),
            record.get("payment_status"),
            record.get("receiver_name"),
            record.get("prediction_label"),
            float(record.get("fraud_probability", 0.0)),
            record.get("risk_level"),
            int(record.get("is_alert", 0)),
        ),
    )
    conn.commit()
    conn.close()


def count_transaction_id_occurrences(db_path: str, transaction_id: Optional[str]) -> int:
    if not transaction_id:
        return 0

    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT COUNT(*) FROM transactions WHERE transaction_id = ?",
        (transaction_id.strip(),),
    ).fetchone()
    conn.close()
    return int(row[0] if row else 0)


def fetch_latest_transaction_by_id(db_path: str, transaction_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not transaction_id:
        return None

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        """
        SELECT transaction_id, upi_id, amount, transaction_time, receiver_name, created_at
        FROM transactions
        WHERE transaction_id = ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (transaction_id.strip(),),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def fetch_transactions(
    db_path: str,
    label: str = "",
    start_date: str = "",
    end_date: str = "",
) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    query = "SELECT * FROM transactions WHERE 1=1"
    params: List[Any] = []

    if label:
        query += " AND prediction_label = ?"
        params.append(label)

    if start_date:
        query += " AND date(created_at) >= date(?)"
        params.append(start_date)

    if end_date:
        query += " AND date(created_at) <= date(?)"
        params.append(end_date)

    query += " ORDER BY created_at DESC"
    rows = cursor.execute(query, params).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def fetch_dashboard_stats(db_path: str) -> Dict[str, Any]:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    total = cursor.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    fraud = cursor.execute(
        "SELECT COUNT(*) FROM transactions WHERE prediction_label = 'Fraudulent Transaction'"
    ).fetchone()[0]
    suspicious = cursor.execute(
        "SELECT COUNT(*) FROM transactions WHERE prediction_label = 'Suspicious Transaction'"
    ).fetchone()[0]
    safe = cursor.execute(
        "SELECT COUNT(*) FROM transactions WHERE prediction_label = 'Safe Transaction'"
    ).fetchone()[0]

    trend_rows = cursor.execute(
        """
        SELECT date(created_at) AS day, COUNT(*) AS count,
               SUM(CASE WHEN prediction_label='Fraudulent Transaction' THEN 1 ELSE 0 END) AS fraud_count
        FROM transactions
        GROUP BY date(created_at)
        ORDER BY day ASC
        """
    ).fetchall()

    amount_rows = cursor.execute(
        """
        SELECT
            CASE
                WHEN amount < 1000 THEN '0-999'
                WHEN amount < 5000 THEN '1000-4999'
                WHEN amount < 10000 THEN '5000-9999'
                ELSE '10000+'
            END AS amount_bucket,
            COUNT(*) AS count
        FROM transactions
        GROUP BY amount_bucket
        ORDER BY count DESC
        """
    ).fetchall()

    conn.close()

    fraud_percentage = round((fraud / total) * 100, 2) if total else 0.0

    return {
        "total": total,
        "fraud": fraud,
        "suspicious": suspicious,
        "safe": safe,
        "fraud_percentage": fraud_percentage,
        "trend": [{"day": row[0], "count": row[1], "fraud_count": row[2]} for row in trend_rows],
        "amount_distribution": [
            {"bucket": row[0], "count": row[1]} for row in amount_rows
        ],
    }


def fetch_heatmap_data(db_path: str) -> Dict[str, Any]:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    rows = cursor.execute(
        """
        SELECT
            CAST(strftime('%H', created_at) AS INTEGER) AS hour,
            CASE
                WHEN amount < 1000 THEN 0
                WHEN amount < 3000 THEN 1
                WHEN amount < 7000 THEN 2
                WHEN amount < 15000 THEN 3
                ELSE 4
            END AS amount_bin,
            SUM(CASE WHEN prediction_label='Fraudulent Transaction' THEN 1 ELSE 0 END) AS fraud_count
        FROM transactions
        GROUP BY hour, amount_bin
        """
    ).fetchall()
    conn.close()

    points = [{"x": row[0], "y": row[1], "value": row[2]} for row in rows]
    return {
        "amount_bin_labels": ["<1k", "1k-3k", "3k-7k", "7k-15k", "15k+"],
        "points": points,
    }


def fetch_recent_alerts(db_path: str) -> Dict[str, Any]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    rows = cursor.execute(
        """
        SELECT id, transaction_id, amount, prediction_label, created_at
        FROM transactions
        WHERE is_alert = 1
        ORDER BY created_at DESC
        LIMIT 10
        """
    ).fetchall()
    conn.close()
    return {"alerts": [dict(row) for row in rows]}
