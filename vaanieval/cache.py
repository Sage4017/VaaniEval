"""Content-addressed SHA-256 SQLite cache + dry-run credit guard.

Re-runs cost 0 API credits and finish in < 1s.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional


DEFAULT_CACHE_PATH = Path(".vaanieval_cache/api_cache.sqlite3")

# Conservative unit cost estimates (INR / credit equivalent) for --dry-run planning
EST_CREDITS_PER_MIN_STT = 0.49
EST_CREDITS_PER_1K_CHARS = 2.0


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_cache_key(provider: str, model: str, params: dict[str, Any], payload_hash: str) -> str:
    raw = json.dumps(
        {"provider": provider, "model": model, "params": params, "payload": payload_hash},
        sort_keys=True,
        ensure_ascii=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class APICache:
    def __init__(self, path: str | Path = DEFAULT_CACHE_PATH, timeout_s: float = 30.0) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), timeout=timeout_s, check_same_thread=False)
        self._closed = False
        try:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        except sqlite3.DatabaseError:
            pass
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS api_cache (
                cache_key TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                response_json TEXT NOT NULL,
                estimated_credits REAL NOT NULL DEFAULT 0.0,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    def __enter__(self) -> "APICache":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def get(self, key: str) -> Optional[dict[str, Any]]:
        cur = self._conn.execute("SELECT response_json FROM api_cache WHERE cache_key = ?", (key,))
        row = cur.fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(row[0])

    def set(self, key: str, provider: str, model: str, response: dict[str, Any], estimated_credits: float = 0.0) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO api_cache (cache_key, provider, model, response_json, estimated_credits, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (key, provider, model, json.dumps(response, ensure_ascii=False), float(estimated_credits), time.time()),
        )
        self._conn.commit()

    def stats(self) -> dict[str, Any]:
        cur = self._conn.execute("SELECT COUNT(*), COALESCE(SUM(estimated_credits), 0.0) FROM api_cache")
        count, credits = cur.fetchone()
        return {
            "entries": int(count),
            "total_estimated_credits": round(float(credits), 3),
            "session_hits": self.hits,
            "session_misses": self.misses,
            "path": str(self.path),
        }

    def close(self) -> None:
        if not self._closed:
            self._conn.close()
            self._closed = True
