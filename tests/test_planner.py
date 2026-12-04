"""Tests for routing/planning broad questions into sub-queries."""

from backend.generation.llm_provider import RateLimitedError
from backend.generation.planner import QueryPlanner
from backend.generation.rag_engine import RAGEngine


def chunk(cid, ch):
    return {"chunk_id": cid, "content": cid, "embed_text": cid,
            "metadata": {"chapter_title": f"Chapter {ch}", "chapter_number": ch}}


class FakeRetriever:
    """candidates() returns overlapping chunks per query; reranker keeps given order."""

    def __init__(self):
        self.queries = []
        self.reranker = None

    def candidates(self, query, max_chapter=None):
        self.queries.append((query, max_chapter))
        base = {"early rank": 1, "late rank": 500}.get(query, 100)
        return [chunk(f"RI-{base + i:04d}-001", base + i) for i in range(6)] + \
            [chunk("RI-0100-001", 100)]

    def retrieve(self, query, top_k=8, max_chapter=None):
        return self.candidates(query, max_chapter)[:top_k]


class FakePlanner:
    def __init__(self, subqueries):
        self.subqueries, self.last_usage = subqueries, None

    def plan(self, question):
        return list(self.subqueries)


class CountingLLM:
    def __init__(self, text="answer [RI-0100-001]"):
        self.calls, self.text, self.last_usage = 0, text, None

    def generate(self, prompt):
        self.calls += 1
        return self.text

    def get_model_name(self):
        return "openai/gpt-oss-120b"


class RateLimitedLLM(CountingLLM):
    def generate(self, prompt):
        raise RateLimitedError("limited")


def make_engine(llm=None, planner=None, retriever=None):
    return RAGEngine(retriever or FakeRetriever(), llm or CountingLLM(), planner=planner,
                     retry_delay_s=0)


def test_simple_question_skips_planning_path():
    retriever = FakeRetriever()
    r = make_engine(planner=FakePlanner([]), retriever=retriever).answer_question("Who is X?")
    assert r["subqueries"] == []
    assert retriever.queries == [("Who is X?", None)]


def test_broad_question_merges_and_dedupes():
    retriever = FakeRetriever()
    eng = make_engine(planner=FakePlanner(["early rank", "late rank"]), retriever=retriever)
    r = eng.answer_question("How did his rank change?", top_k=8, max_chapter=900)
    ids = [c["chunk_id"] for c in r["retrieved_chunks"]]
    assert len(ids) == len(set(ids)) <= 10
    assert {q for q, _ in retriever.queries} == {"How did his rank change?", "early rank",
                                                  "late rank"}
    assert all(mc == 900 for _, mc in retriever.queries)
    chapters = {c["metadata"]["chapter_number"] for c in r["retrieved_chunks"]}
    assert chapters & set(range(1, 7)) and chapters & set(range(500, 506))


def test_planner_rate_limited_falls_back_to_simple():
    eng = make_engine(planner=QueryPlanner(RateLimitedLLM()))
    assert eng.answer_question("How did X change?")["subqueries"] == []


def test_planner_bad_json_returns_empty():
    assert QueryPlanner(CountingLLM("not json")).plan("x") == []


def test_planner_parses_json_and_caps_subqueries():
    text = 'Sure: {"broad": true, "subqueries": ["a", "b", "c", "d", "e"]}'
    assert QueryPlanner(CountingLLM(text)).plan("x") == ["a", "b", "c", "d"]
    assert QueryPlanner(CountingLLM('{"broad": false, "subqueries": ["a"]}')).plan("x") == []


def test_exactly_one_primary_llm_call_per_question():
    primary = CountingLLM()
    eng = make_engine(llm=primary, planner=FakePlanner(["early rank", "late rank"]))
    eng.answer_question("broad?")
    assert primary.calls == 1


def test_planner_usage_is_reported():
    planner = FakePlanner(["early rank", "late rank"])
    planner.last_usage = {"prompt_tokens": 5, "completion_tokens": 5,
                          "model": "openai/gpt-oss-20b"}
    r = make_engine(planner=planner).answer_question("broad?")
    assert planner.last_usage in r["usage"]


def test_broad_path_caps_candidates_sent_to_reranker():
    class CountingReranker:
        def __init__(self):
            self.sizes = []

        def rerank(self, query, candidates, top_n):
            self.sizes.append(len(candidates))
            return candidates[:top_n]

    class ManyCandidates(FakeRetriever):
        def candidates(self, query, max_chapter=None):
            return [chunk(f"RI-{i:04d}-{len(query):03d}", i) for i in range(1, 41)]

    retriever = ManyCandidates()
    retriever.reranker = CountingReranker()
    eng = make_engine(planner=FakePlanner(["early rank", "late rank"]), retriever=retriever)
    eng.answer_question("broad?", top_k=8)
    per_query = -(-10 // 3) + 1  # limit 10 over 3 queries, +1 spare
    assert retriever.reranker.sizes == [per_query * 4] * 3


def test_planner_recovers_from_missing_bracket():
    text = '{"broad": true, "subqueries": ["start of arc", "middle events", "end of arc"}'
    assert QueryPlanner(CountingLLM(text)).plan("x") == ["start of arc", "middle events",
                                                         "end of arc"]


def test_planner_recovery_respects_broad_false():
    text = '{"broad": false, "subqueries": ["a", "b"}'
    assert QueryPlanner(CountingLLM(text)).plan("x") == []
