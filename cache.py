"""SQLite disk cache with gzip compression for streamed tiles and macro horizon layers."""

from __future__ import annotations

import gzip
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional


class TileCache:
    """Thread-safe SQLite cache storing gzipped JSON payloads with TTL expiration."""

    def __init__(self, db_path: Path, ttl_seconds: int = 604800) -> None:
        self.db_path = Path(db_path)
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    cache_key TEXT PRIMARY KEY,
                    payload BLOB NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_created_at ON cache_entries(created_at)"
            )
            conn.commit()

    def get(self, key: str) -> Optional[dict[str, Any]]:
        now = time.time()
        with self._lock, sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT payload, created_at FROM cache_entries WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            blob, created_at = row
            if now - created_at > self.ttl_seconds:
                conn.execute("DELETE FROM cache_entries WHERE cache_key = ?", (key,))
                conn.commit()
                return None
            return json.loads(gzip.decompress(blob).decode("utf-8"))

    def set(self, key: str, value: dict[str, Any]) -> None:
        blob = gzip.compress(
            json.dumps(value, separators=(",", ":")).encode("utf-8"),
            compresslevel=6,
        )
        now = time.time()
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO cache_entries (cache_key, payload, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload = excluded.payload,
                    created_at = excluded.created_at
                """,
                (key, blob, now),
            )
            conn.commit()

    def invalidate_prefix(self, prefix: str) -> int:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "DELETE FROM cache_entries WHERE cache_key LIKE ?",
                (f"{prefix}%",),
            )
            conn.commit()
            return cur.rowcount

    def stats(self) -> dict[str, Any]:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            count, total_bytes = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(LENGTH(payload)), 0) FROM cache_entries"
            ).fetchone()
            return {
                "entries": int(count),
                "compressed_bytes": int(total_bytes),
                "db_path": str(self.db_path),
            }
