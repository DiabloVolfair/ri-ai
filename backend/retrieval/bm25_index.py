"""Keyword (BM25) index over chunk texts, used alongside the FAISS vector index."""

import pickle
import re
from typing import List, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

_WORD = re.compile(r"\w+", re.UNICODE)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "did", "do", "does", "for", "from",
    "had", "has", "have", "he", "her", "his", "how", "i", "in", "is", "it", "its", "of", "on",
    "or", "she", "so", "that", "the", "their", "them", "then", "there", "they", "this", "to",
    "was", "were", "what", "when", "where", "which", "who", "whom", "why", "with", "you",
}


def tokenize(text: str) -> List[str]:
    """Lowercased word tokens (Unicode-aware) without English stopwords."""
    return [w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS]


class BM25Index:
    """BM25 ranking over chunk texts, keyed by chunk_id."""

    def __init__(self, chunk_ids: List[str], bm25: BM25Okapi):
        self.chunk_ids = chunk_ids
        self.bm25 = bm25

    @classmethod
    def build(cls, chunk_ids: List[str], texts: List[str]) -> "BM25Index":
        """Builds the index from parallel lists of ids and texts."""
        return cls(list(chunk_ids), BM25Okapi([tokenize(t) or ["<empty>"] for t in texts]))

    def save(self, path: str) -> None:
        """Pickles the index to path."""
        with open(path, "wb") as f:
            pickle.dump({"chunk_ids": self.chunk_ids, "bm25": self.bm25}, f)

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        """Loads an index written by save() (a local, trusted build artifact)."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        return cls(data["chunk_ids"], data["bm25"])

    def scores(self, query: str) -> np.ndarray:
        """BM25 score per chunk; chunks sharing no query token get -inf."""
        tokens = tokenize(query)
        result = np.full(len(self.chunk_ids), -np.inf)
        if not tokens:
            return result
        raw = self.bm25.get_scores(tokens)
        for i, freqs in enumerate(self.bm25.doc_freqs):
            if any(t in freqs for t in tokens):
                result[i] = raw[i]
        return result

    def search(self, query: str, k: int) -> List[Tuple[str, float]]:
        """Top-k (chunk_id, score) for chunks sharing a token with the query; [] if none."""
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")
        return [(self.chunk_ids[i], float(s[i])) for i in order[:k] if np.isfinite(s[i])]
