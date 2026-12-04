"""Tests for re-ranking inside Retriever.retrieve."""

from backend.retrieval.bm25_index import tokenize
from tests.test_hybrid_retrieval import make_retriever


class OverlapReranker:
    """Scores candidates by query-word overlap with embed_text."""

    def __init__(self):
        self.calls = []

    def rerank(self, query, candidates, top_n):
        self.calls.append(len(candidates))
        q = set(tokenize(query))
        scored = [dict(c, score=float(len(q & set(tokenize(c["embed_text"])))))
                  for c in candidates]
        return sorted(scored, key=lambda c: -c["score"])[:top_n]


def test_retrieve_uses_reranker_order_and_top_k():
    r = make_retriever()
    r.reranker = OverlapReranker()
    got = r.retrieve("Bai Ning Bing mountain path", top_k=2)
    assert len(got) == 2
    assert got[0]["chunk_id"] == "RI-0050-001"
    assert r.reranker.calls == [3]  # all fused candidates were scored


def test_retrieve_without_reranker_keeps_fused_order():
    r = make_retriever()
    assert [c["chunk_id"] for c in r.retrieve("Liquor worm", 3)] == \
        [c["chunk_id"] for c in r.candidates("Liquor worm")][:3]


def test_reranker_sees_only_chapter_filtered_candidates():
    r = make_retriever()
    r.reranker = OverlapReranker()
    got = r.retrieve("Bai Ning Bing", top_k=3, max_chapter=2)
    assert all(c["metadata"]["chapter_number"] <= 2 for c in got)


def test_cross_encoder_reranker_sorts_by_model_score():
    from backend.retrieval.reranker import CrossEncoderReranker

    class FakeModel:
        def predict(self, pairs, batch_size=32):
            return [len(text) for _, text in pairs]

    rr = CrossEncoderReranker.__new__(CrossEncoderReranker)
    rr.model = FakeModel()
    cands = [{"chunk_id": "a", "embed_text": "xx"}, {"chunk_id": "b", "embed_text": "xxxx"}]
    out = rr.rerank("q", cands, top_n=1)
    assert [c["chunk_id"] for c in out] == ["b"] and out[0]["score"] == 4.0
    assert rr.rerank("q", [], top_n=3) == []


def test_reranker_scores_at_most_rerank_limit_candidates(monkeypatch):
    from backend.retrieval import retriever as retriever_module

    r = make_retriever()
    r.reranker = OverlapReranker()
    monkeypatch.setattr(retriever_module, "RERANK_CANDIDATES", 2)
    r.retrieve("Fang Yuan", top_k=1)
    assert r.reranker.calls == [2]
