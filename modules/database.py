"""
Database module for defect detection history and user authentication.
"""
import sqlite3
import hashlib
import os
from datetime import datetime
from typing import Optional, List, Dict


DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "defect_db.sqlite")


def get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_db():
    """Create tables if they don't exist."""
    conn = get_connection()
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS inspection_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            image_name TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            quality_score INTEGER NOT NULL,
            result TEXT NOT NULL,
            top_predictions TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    conn.commit()
    conn.close()


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def register_user(username: str, password: str) -> Dict:
    conn = get_connection()
    c = conn.cursor()
    try:
        c.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
            (username.strip(), hash_password(password), datetime.now().isoformat())
        )
        conn.commit()
        user_id = c.lastrowid
        return {"success": True, "user_id": user_id, "username": username}
    except sqlite3.IntegrityError:
        return {"success": False, "error": "Username already exists"}
    finally:
        conn.close()


def login_user(username: str, password: str) -> Dict:
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        "SELECT id, username FROM users WHERE username=? AND password_hash=?",
        (username.strip(), hash_password(password))
    )
    row = c.fetchone()
    conn.close()
    if row:
        return {"success": True, "user_id": row["id"], "username": row["username"]}
    return {"success": False, "error": "Invalid username or password"}


def save_inspection(user_id: int, image_name: str, prediction: str,
                    confidence: float, quality_score: int, result: str,
                    top_predictions: str):
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        INSERT INTO inspection_history
        (user_id, image_name, prediction, confidence, quality_score, result, top_predictions, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (user_id, image_name, prediction, round(confidence, 4),
          quality_score, result, top_predictions, datetime.now().isoformat()))
    conn.commit()
    conn.close()


def get_user_history(user_id: int, limit: int = 50) -> List[Dict]:
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        SELECT * FROM inspection_history
        WHERE user_id=?
        ORDER BY timestamp DESC
        LIMIT ?
    """, (user_id, limit))
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return rows


def get_user_stats(user_id: int) -> Dict:
    conn = get_connection()
    c = conn.cursor()
    c.execute("SELECT COUNT(*) as total FROM inspection_history WHERE user_id=?", (user_id,))
    total = c.fetchone()["total"]
    c.execute("SELECT COUNT(*) as passes FROM inspection_history WHERE user_id=? AND result='PASS'", (user_id,))
    passes = c.fetchone()["passes"]
    c.execute("SELECT AVG(quality_score) as avg_score FROM inspection_history WHERE user_id=?", (user_id,))
    avg = c.fetchone()["avg_score"] or 0
    conn.close()
    return {
        "total": total,
        "passes": passes,
        "fails": total - passes,
        "pass_rate": round((passes / total * 100) if total > 0 else 0, 1),
        "avg_quality": round(avg, 1)
    }
