"""Biometric profile persistence in SQLite database."""

import json
import os
import sqlite3
from typing import Any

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
        self._seed_default_profiles_if_empty()

    def _seed_default_profiles_if_empty(self):
        """Auto-seed default demo profiles if not already present for instant onboarding."""
        with self._get_connection() as conn:
            existing_demo = conn.execute("SELECT 1 FROM profiles WHERE username = 'demo_natural'").fetchone()
            if not existing_demo:
                # Seed demo_natural: Balanced natural cadence (~75ms hold, ~60ms flight)
                rng = np.random.RandomState(42)
                vec_natural = rng.randn(64).astype(np.float32)
                vec_natural /= np.linalg.norm(vec_natural)
                stats_natural = {
                    "mean_hold": 75.0,
                    "std_hold": 12.0,
                    "mean_flight": 60.0,
                    "std_flight": 18.0,
                    "mean_dd": 135.0,
                    "mean_wpm": 62.0,
                    "total_keystrokes": 50,
                    "is_demo": True
                }

                # Seed demo_burst: Rapid burst typist (~40ms hold, ~15ms flight)
                rng_burst = np.random.RandomState(99)
                vec_burst = rng_burst.randn(64).astype(np.float32)
                vec_burst /= np.linalg.norm(vec_burst)
                stats_burst = {
                    "mean_hold": 40.0,
                    "std_hold": 8.0,
                    "mean_flight": 15.0,
                    "std_flight": 10.0,
                    "mean_dd": 55.0,
                    "mean_wpm": 115.0,
                    "total_keystrokes": 60,
                    "is_demo": True
                }

                self.save_profile("demo_natural", vec_natural, 0.75, stats_natural, 50)
                self.save_profile("demo_burst", vec_burst, 0.78, stats_burst, 60)

    def save_profile(
        self,
        username: str,
        embedding_centroid: np.ndarray,
        threshold: float,
        baseline_stats: dict[str, Any],
        sample_count: int,
        max_profiles: int = 100
    ):
        """Save or update user biometric profile with storage cap pruning."""
        centroid_json = json.dumps(embedding_centroid.tolist())
        stats_json = json.dumps(baseline_stats)

        with self._get_connection() as conn:
            # Check profile limit and prune oldest non-demo profile if needed
            total_count = conn.execute("SELECT COUNT(*) as cnt FROM profiles").fetchone()["cnt"]
            exists = conn.execute("SELECT 1 FROM profiles WHERE username = ?", (username,)).fetchone()
            if not exists and total_count >= max_profiles:
                # Prune oldest non-demo profile
                oldest = conn.execute(
                    "SELECT username FROM profiles WHERE username NOT LIKE 'demo_%' ORDER BY created_at ASC LIMIT 1"
                ).fetchone()
                if oldest:
                    conn.execute("DELETE FROM profiles WHERE username = ?", (oldest["username"],))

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

    def get_profile(self, username: str) -> dict[str, Any] | None:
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

    def list_profiles(self) -> list[str]:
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
