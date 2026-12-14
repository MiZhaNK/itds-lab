"""Small SQLite store for local accounts and prediction history."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent / "users.db"


@contextmanager
def connect():
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize():
    with connect() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                name TEXT NOT NULL,
                salt BLOB,
                password_hash BLOB,
                created_at TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY,
                user_key TEXT NOT NULL,
                city TEXT NOT NULL,
                area TEXT NOT NULL,
                size_sqft REAL NOT NULL,
                size_label TEXT NOT NULL,
                price REAL NOT NULL,
                asking_price REAL,
                created_at TEXT NOT NULL
            )
        """)
        connection.execute(
            "CREATE INDEX IF NOT EXISTS predictions_user_date ON predictions(user_key, created_at DESC)"
        )


def find_user(email):
    with connect() as connection:
        row = connection.execute(
            "SELECT id, email, name, salt, password_hash FROM users WHERE email = ?",
            (email,),
        ).fetchone()
    return dict(row) if row else None


def create_user(email, name, salt, password_hash):
    with connect() as connection:
        cursor = connection.execute(
            """INSERT INTO users(email, name, salt, password_hash, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (email, name, salt, password_hash, datetime.now().astimezone().isoformat(timespec="seconds")),
        )
        return cursor.lastrowid


def get_or_create_oauth_user(email, name):
    existing = find_user(email)
    if existing:
        return {"id": existing["id"], "key": existing["email"], "email": existing["email"],
                "name": existing["name"], "provider": "google"}
    with connect() as connection:
        cursor = connection.execute(
            """INSERT INTO users(email, name, created_at)
               VALUES (?, ?, ?)""",
            (email, name, datetime.now().astimezone().isoformat(timespec="seconds")),
        )
        user_id = cursor.lastrowid
    return {"id": user_id, "key": email, "email": email, "name": name, "provider": "google"}


def save_prediction(user_key, result):
    with connect() as connection:
        connection.execute(
            """INSERT INTO predictions
               (user_key, city, area, size_sqft, size_label, price, asking_price, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                user_key, result["city"], result["area_name"], result["area_sqft"],
                result["size_text"], result["predicted"], result["asking_price"],
                datetime.now().astimezone().isoformat(timespec="seconds"),
            ),
        )


def get_predictions(user_key, limit=None):
    query = """SELECT city, area, size_sqft, size_label, price, asking_price, created_at
               FROM predictions WHERE user_key = ? ORDER BY created_at DESC, id DESC"""
    params = [user_key]
    if limit is not None:
        query += " LIMIT ?"
        params.append(int(limit))
    with connect() as connection:
        rows = connection.execute(query, params).fetchall()
    return [dict(row) for row in rows]
