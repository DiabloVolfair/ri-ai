"""Tests for chunk context headers (chapter + characters)."""

from backend.chunking.headers import build_character_lexicon, build_header, characters_in


def test_header_lists_present_characters():
    lex = {"Fang Yuan", "Bai Ning Bing"}
    names = characters_in("Fang Yuan looked at Bai Ning Bing. Fang Yuan smiled.", lex)
    assert names == ["Fang Yuan", "Bai Ning Bing"]
    assert build_header("Chapter 3: X", names) == (
        "Chapter 3: X. Characters: Fang Yuan, Bai Ning Bing."
    )


def test_header_without_characters():
    assert build_header("Chapter 3: X", []) == "Chapter 3: X."


def test_characters_in_respects_limit_and_word_boundaries():
    lex = {"Ke Bo", "Shi Di", "Mo Fu", "Fang Yuan"}
    assert characters_in("Ke Bo met Shi Di and Mo Fu", lex, limit=2) == ["Ke Bo", "Shi Di"]
    assert characters_in("Fang Yuanxi arrived", lex) == []


def test_lexicon_ignores_sentence_starts():
    lex = build_character_lexicon(["The Gu flew. The Gu died."] * 50, [], min_count=30)
    assert "The Gu" not in lex


def test_lexicon_finds_frequent_names_and_keeps_seeds():
    texts = ["Then Gu Yue Bo spoke to Tie Ruo Nan quietly."] * 40
    lex = build_character_lexicon(texts, ["Spring Autumn Cicada"], min_count=30)
    assert {"Gu Yue Bo", "Tie Ruo Nan", "Spring Autumn Cicada"} <= lex


def test_embedding_engine_prefers_embed_text():
    from backend.embeddings.embedding_engine import EmbeddingEngine

    class Recorder:
        seen = []

        def embed(self, texts):
            self.seen.extend(texts)
            return [[0.0] for _ in texts]

        def get_dimension(self):
            return 1

        def get_model_name(self):
            return "fake"

    rec = Recorder()
    EmbeddingEngine(rec).generate_embeddings([
        {"chunk_id": "a", "content": "body", "embed_text": "Header.\n\nbody"},
        {"chunk_id": "b", "content": "plain"},
    ])
    assert rec.seen == ["Header.\n\nbody", "plain"]
