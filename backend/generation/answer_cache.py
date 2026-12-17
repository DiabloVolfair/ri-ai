"""SQLite cache of generated answers, keyed by normalised question and pipeline version."""

import hashlib
import json
import re
import sqlite3
import threading
from typing import Any, Dict, Optional

from backend.generation import config
from backend.generation.providers import provider_name


def normalize_question(question: str) -> str:
    """Lowercase, collapse whitespace, strip trailing ?!. so trivial variants share a key."""
    q = re.sub(r"\s+", " ", question.strip().lower())
    return q.rstrip("?!. ").strip()


class AnswerCache:
    """Stores answer dicts; the key includes config.PIPELINE_VERSION read at call time."""

    def __init__(self, path: str = config.ANSWER_CACHE_PATH):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, value TEXT)")
        self._db.commit()

    @staticmethod
    def _key(question: str, max_chapter: Optional[int], top_k: int) -> str:
        raw = (f"{normalize_question(question)}|{max_chapter}|{top_k}|{config.PIPELINE_VERSION}"
               f"|{provider_name()}")
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, question: str, max_chapter: Optional[int], top_k: int) -> Optional[Dict[str, Any]]:
        """Cached answer dict, or None."""
        with self._lock:
            row = self._db.execute(
                "SELECT value FROM answers WHERE key = ?", (self._key(question, max_chapter, top_k),)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, question: str, max_chapter: Optional[int], top_k: int,
            response: Dict[str, Any]) -> None:
        """Stores (or replaces) the answer dict."""
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO answers (key, value) VALUES (?, ?)",
                (self._key(question, max_chapter, top_k), json.dumps(response, ensure_ascii=False)),
            )
            self._db.commit()
