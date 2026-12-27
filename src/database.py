"""SQLite database management for authentication and analysis history."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.config import DATA_DIR, DB_PATH


def _hash_password(password: str, salt: Optional[bytes] = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256."""
    if salt is None:
        salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{salt.hex()}:{digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored PBKDF2-HMAC-SHA256 hash."""
    try:
        salt_hex, digest_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection, ensuring the parent directory exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize SQLite tables and seed a default demo account."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'Analyst',
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_timestamp TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                total_reviews INTEGER NOT NULL,
                total_reviewers INTEGER NOT NULL,
                normal_reviewers INTEGER NOT NULL,
                potential_outliers INTEGER NOT NULL,
                outlier_percentage REAL NOT NULL,
                supervised_trained INTEGER NOT NULL,
                model_accuracy REAL,
                summary_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reviewer_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                reviewer_id TEXT NOT NULL,
                total_reviews INTEGER NOT NULL,
                avg_rating REAL NOT NULL,
                anomaly_score_0_100 REAL NOT NULL,
                if_result TEXT NOT NULL,
                dbscan_result TEXT NOT NULL,
                final_classification TEXT NOT NULL,
                explanation TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
            )
            """
        )

        # Seed default demo user if not present
        existing = conn.execute(
            "SELECT id FROM users WHERE username = ?", ("admin",)
        ).fetchone()
        if existing is None:
            conn.execute(
                """
                INSERT INTO users (username, full_name, role, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    "admin",
                    "Lead ML Analyst",
                    "Administrator",
                    _hash_password("admin123"),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        conn.commit()


def authenticate_user(
    username: str, password: str, db_path: Path = DB_PATH
) -> Optional[dict[str, Any]]:
    """Authenticate a user by username and password."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, full_name, role, password_hash FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
    if row and _verify_password(password, row["password_hash"]):
        return {
            "id": row["id"],
            "username": row["username"],
            "full_name": row["full_name"],
            "role": row["role"],
        }
    return None


def register_user(
    username: str,
    full_name: str,
    password: str,
    role: str = "Analyst",
    db_path: Path = DB_PATH,
) -> tuple[bool, str]:
    """Register a new user in SQLite."""
    init_db(db_path)
    username = username.strip()
    full_name = full_name.strip()
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    if not full_name:
        return False, "Full name is required."

    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO users (username, full_name, role, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    username,
                    full_name,
                    role,
                    _hash_password(password),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
        return True, "Account created successfully. You can now sign in."
    except sqlite3.IntegrityError:
        return False, "Username already exists."


def save_analysis_run(
    dataset_name: str,
    kpis: dict[str, Any],
    reviewer_df: pd.DataFrame,
    summary_extra: dict[str, Any],
    db_path: Path = DB_PATH,
) -> int:
    """Persist an analysis run and reviewer-level results to SQLite."""
    init_db(db_path)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO analysis_runs (
                run_timestamp, dataset_name, total_reviews, total_reviewers,
                normal_reviewers, potential_outliers, outlier_percentage,
                supervised_trained, model_accuracy, summary_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                dataset_name,
                int(kpis["total_reviews"]),
                int(kpis["total_reviewers"]),
                int(kpis["normal_reviewers"]),
                int(kpis["potential_outliers"]),
                float(kpis["outlier_percentage"]),
                1 if kpis.get("supervised_trained") else 0,
                float(kpis["model_accuracy"]) if kpis.get("model_accuracy") is not None else None,
                json.dumps(summary_extra, default=str),
            ),
        )
        run_id = int(cur.lastrowid)

        records = [
            (
                run_id,
                str(row["reviewer_id"]),
                int(row["total_reviews"]),
                float(row["avg_rating"]),
                float(row["anomaly_score_0_100"]),
                str(row["if_result"]),
                str(row["dbscan_result"]),
                str(row["final_classification"]),
                str(row["explanation"]),
            )
            for _, row in reviewer_df.iterrows()
        ]
        conn.executemany(
            """
            INSERT INTO reviewer_results (
                run_id, reviewer_id, total_reviews, avg_rating,
                anomaly_score_0_100, if_result, dbscan_result,
                final_classification, explanation
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        conn.commit()
    return run_id


def get_analysis_history(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return past analysis runs ordered by most recent."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, run_timestamp, dataset_name, total_reviews, total_reviewers,
                   normal_reviewers, potential_outliers, outlier_percentage,
                   supervised_trained, model_accuracy
            FROM analysis_runs
            ORDER BY id DESC
            LIMIT 50
            """
        ).fetchall()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([dict(r) for r in rows])


def clear_analysis_history(db_path: Path = DB_PATH) -> None:
    """Delete all stored analysis runs and reviewer results."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM reviewer_results")
        conn.execute("DELETE FROM analysis_runs")
        conn.commit()
