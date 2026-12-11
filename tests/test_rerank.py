"""Offline tests for re-ranking: no model download, no LLM call."""

from utils import rag_pipeline as rp
from utils import reranker


class FakeStore:
    def __init__(self, scores):
        self.hits = [{"text": f"chunk {i}", "metadata": {"source": f"f{i}.txt"}, "score": s}
                     for i, s in enumerate(scores)]

    def search(self, query, k=4):
        return [dict(h) for h in self.hits[:k]]


class FakeModel:
    """Cross-encoder stand-in: prefers the LAST chunk, and gives huge scores."""
    def predict(self, pairs):
        return [100.0 + i for i in range(len(pairs))]


def make_pipeline(scores, monkeypatch):
    monkeypatch.setattr(reranker, "get_reranker", lambda name=None: FakeModel())
    monkeypatch.setattr(rp.RAGPipeline, "_generate",
                        lambda self, messages: ("ok", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}))
    return rp.RAGPipeline(FakeStore(scores))


def test_rerank_reorders_and_keeps_both_scores(monkeypatch):
    pipe = make_pipeline([0.5, 0.4, 0.3, 0.25, 0.22], monkeypatch)
    res = pipe.answer("q", k=2, min_score=0.2, rerank=True, fetch_k=5)
    assert [h["metadata"]["source"] for h in res["hits"]] == ["f4.txt", "f3.txt"]
    assert res["hits"][0]["score"] == 0.22            # original vector score kept
    assert res["hits"][0]["rerank_score"] == 104.0
    assert res["metrics"]["reranked"] is True
    assert res["confidence"] == 0.5                   # guard value = best FAISS score


def test_guard_uses_vector_score_not_rerank_score(monkeypatch):
    pipe = make_pipeline([0.1, 0.09, 0.08], monkeypatch)     # weak retrieval
    res = pipe.answer("q", k=2, min_score=0.2, rerank=True, fetch_k=3)
    assert res["grounded"] is False                   # refused despite huge rerank scores
    assert res["metrics"]["reranked"] is False        # and the cross-encoder was skipped
    assert res["metrics"]["total_tokens"] == 0        # LLM not called


def test_guard_result_is_same_with_rerank_on_or_off(monkeypatch):
    for scores in ([0.1, 0.05], [0.6, 0.3]):
        pipe = make_pipeline(scores, monkeypatch)
        off = pipe.answer("q", k=2, min_score=0.2, rerank=False)
        on = pipe.answer("q", k=2, min_score=0.2, rerank=True, fetch_k=5)
        assert off["grounded"] == on["grounded"]
        assert off["confidence"] == on["confidence"]


def test_rerank_off_is_unchanged(monkeypatch):
    pipe = make_pipeline([0.5, 0.4, 0.3], monkeypatch)
    res = pipe.answer("q", k=2, min_score=0.2)
    assert [h["metadata"]["source"] for h in res["hits"]] == ["f0.txt", "f1.txt"]
    assert "rerank_score" not in res["hits"][0]
