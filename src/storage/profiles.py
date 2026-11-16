"""Biometric profile persistence in SQLite database."""

import sqlite3
import json
import os
from typing import List, Dict, Any, Optional
import numpy as np


class ProfileStorage:
    """Stores enrolled user profiles, reference embedding centroids, and dynamic thresholds."""

    def __init__(self, db_path: str = "data/profiles.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS profiles (
                    username TEXT PRIMARY KEY,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    sample_count INTEGER DEFAULT 0,
                    embedding_centroid TEXT NOT NULL,
                    threshold REAL DEFAULT 0.75,
                    baseline_stats TEXT NOT NULL
                )
            """)
            conn.commit()

    def save_profile(
        self,
        username: str,
        embedding_centroid: np.ndarray,
        threshold: float,
        baseline_stats: Dict[str, Any],
        sample_count: int
    ):
        """Save or update user biometric profile."""
        centroid_json = json.dumps(embedding_centroid.tolist())
        stats_json = json.dumps(baseline_stats)

        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO profiles (username, sample_count, embedding_centroid, threshold, baseline_stats)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(username) DO UPDATE SET
                    sample_count = excluded.sample_count,
                    embedding_centroid = excluded.embedding_centroid,
                    threshold = excluded.threshold,
                    baseline_stats = excluded.baseline_stats
            """, (username, sample_count, centroid_json, threshold, stats_json))
            conn.commit()

    def get_profile(self, username: str) -> Optional[Dict[str, Any]]:
        """Retrieve user profile by username."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT username, sample_count, embedding_centroid, threshold, baseline_stats, created_at FROM profiles WHERE username = ?",
                (username,)
            ).fetchone()

            if not row:
                return None

            return {
                "username": row["username"],
                "sample_count": row["sample_count"],
                "embedding_centroid": np.array(json.loads(row["embedding_centroid"]), dtype=np.float32),
                "threshold": float(row["threshold"]),
                "baseline_stats": json.loads(row["baseline_stats"]),
                "created_at": row["created_at"]
            }

    def list_profiles(self) -> List[str]:
        """List all enrolled usernames."""
        with self._get_connection() as conn:
            rows = conn.execute("SELECT username FROM profiles ORDER BY username ASC").fetchall()
            return [r["username"] for r in rows]

    def delete_profile(self, username: str) -> bool:
        """Delete an enrolled user profile."""
        with self._get_connection() as conn:
            cur = conn.execute("DELETE FROM profiles WHERE username = ?", (username,))
            conn.commit()
            return cur.rowcount > 0
