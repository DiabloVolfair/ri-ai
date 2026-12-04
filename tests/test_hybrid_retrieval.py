"""Tests for hybrid BM25 + vector retrieval, RRF fusion and the chapter filter."""

import hashlib

import faiss
import numpy as np

from backend.retrieval.bm25_index import BM25Index, tokenize
from backend.retrieval.fusion import rrf_fuse
from backend.retrieval.retriever import Retriever

DIM = 16


class HashEmbedder:
    """Deterministic bag-of-words embedding (no model download)."""

    def embed(self, texts):
        out = []
        for t in texts:
            v = np.zeros(DIM, dtype=np.float32)
            for w in tokenize(t) or ["<empty>"]:
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
            out.append((v / np.linalg.norm(v)).tolist())
        return out

    def get_dimension(self):
        return DIM

    def get_model_name(self):
        return "hash"


CHUNKS = [
    ("RI-0001-001", 1, "Spring Autumn Cicada rewinds time for Fang Yuan"),
    ("RI-0002-001", 2, "Fang Yuan drinks wine and hunts the Liquor worm"),
    ("RI-0050-001", 50, "Bai Ning Bing fights on the mountain path"),
]


def make_retriever() -> Retriever:
    emb = HashEmbedder()
    ids = [c[0] for c in CHUNKS]
    texts = [c[2] for c in CHUNKS]
    index = faiss.IndexFlatIP(DIM)
    index.add(np.array(emb.embed(texts), dtype=np.float32))
    chunks_map = {
        cid: {"chunk_id": cid, "chapter_number": ch, "content": t,
              "metadata": {"chapter_title": f"Chapter {ch}"}}
        for cid, ch, t in CHUNKS
    }
    return Retriever.from_parts(
        provider=emb, index=index, mappings=[{"chunk_id": i} for i in ids],
        chunks_map=chunks_map, bm25=BM25Index.build(ids, texts),
    )


def test_rrf_prefers_items_ranked_by_both():
    assert rrf_fuse([["a", "b", "c"], ["b", "d"]])[0] == "b"


def test_tokenize_drops_stopwords_and_keeps_unicode():
    assert tokenize("The Gu of Fang-Yuan, 蛊!") == ["gu", "fang", "yuan", "蛊"]


def test_bm25_finds_exact_name():
    idx = BM25Index.build(["c1", "c2", "c3"], ["Spring Autumn Cicada rewinds time",
                                               "a quiet valley", "wine and moonlight"])
    assert idx.search("spring autumn cicada", 1)[0][0] == "c1"


def test_bm25_save_load_roundtrip(tmp_path):
    idx = BM25Index.build(["c1", "c2"], ["liquor worm", "moonlight gu"])
    idx.save(str(tmp_path / "b.pkl"))
    assert BM25Index.load(str(tmp_path / "b.pkl")).search("liquor", 1)[0][0] == "c1"


def test_query_without_keywords_falls_back_to_vector():
    r = make_retriever()
    assert len(r.retrieve("???", top_k=2)) == 2


def test_results_carry_chapter_number():
    r = make_retriever()
    assert r.retrieve("Liquor worm", top_k=1)[0]["metadata"]["chapter_number"] == 2


def test_max_chapter_filters_and_tolerates_few_results():
    r = make_retriever()
    got = r.retrieve("Fang Yuan", 5, max_chapter=2)
    assert {c["metadata"]["chapter_number"] for c in got} <= {1, 2}
    assert len(r.retrieve("Fang Yuan", 5, max_chapter=1)) == 1
    assert len(r.retrieve("x", 5, max_chapter=99_999)) == len(r.retrieve("x", 5))


def test_build_bm25_uses_embed_text_with_content_fallback(tmp_path):
    import json
    from backend.retrieval.index_builder import build_bm25_index

    src = tmp_path / "chunks.json"
    src.write_text(json.dumps({"chunks": [
        {"chunk_id": "c1", "content": "valley", "embed_text": "Chapter 1. Characters: Fang Yuan."},
        {"chunk_id": "c2", "content": "liquor worm"},
    ]}))
    out = tmp_path / "bm25.pkl"
    build_bm25_index(str(src), str(out))
    idx = BM25Index.load(str(out))
    assert idx.search("fang yuan", 1)[0][0] == "c1"
    assert idx.search("liquor", 1)[0][0] == "c2"
