"""Item 3: API failures give a friendly message, never a traceback or raw API text."""

import groq
import httpx
import pytest

from utils import rag_pipeline as rp


class FakeStore:
    def search(self, query, k=4):
        return [{"text": "The payload is 1500 kg.", "metadata": {"source": "spec.docx"}, "score": 0.7}]


def status_error(cls, code):
    request = httpx.Request("POST", "https://api.groq.com/x")
    response = httpx.Response(code, request=request, json={"error": {"message": "secret internal detail"}})
    return cls("raw api text", response=response, body=None)


def pipeline_failing_with(exc):
    pipe = rp.RAGPipeline(FakeStore(), token="x")

    def boom(**kwargs):
        raise exc
    pipe.client.chat.completions.create = boom
    return pipe


@pytest.mark.parametrize("exc, kind, hint", [
    (status_error(groq.AuthenticationError, 401), "auth", "API key was rejected"),
    (status_error(groq.RateLimitError, 429), "rate_limit", "limiting requests"),
    (status_error(groq.InternalServerError, 503), "server", "had a problem"),
    (status_error(groq.BadRequestError, 400), "bad_request", "rejected the request"),
    (groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com/x")), "network", "internet connection"),
    (groq.APITimeoutError(request=httpx.Request("POST", "https://api.groq.com/x")), "network", "internet connection"),
    (RuntimeError("weird"), "unknown", "Something went wrong"),
])
def test_each_failure_gets_a_friendly_message(exc, kind, hint):
    res = rp.RAGPipeline.answer(pipeline_failing_with(exc), "How much can it carry?")
    assert res["error"] == kind
    assert res["answer"].startswith(rp.LLM_ERROR_PREFIX) and hint in res["answer"]
    assert "raw api text" not in res["answer"] and "secret internal detail" not in res["answer"]
    assert res["error_detail"]                     # kept for logs


def test_really_unreachable_server_is_a_network_error():
    pipe = rp.RAGPipeline(FakeStore(), token="x")
    pipe.client = groq.Groq(api_key="x", base_url="http://127.0.0.1:9", max_retries=0)
    res = pipe.answer("How much can it carry?")
    assert res["error"] == "network" and "internet" in res["answer"]


def test_missing_key_does_not_crash(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    pipe = rp.RAGPipeline(FakeStore())
    assert pipe.client is None
    res = pipe.answer("How much can it carry?")
    assert res["error"] == "missing_key" and "GROQ_API_KEY" in res["answer"]


class Msg:
    def __init__(self, text):
        self.choices = [type("C", (), {"message": type("M", (), {"content": text})()})()]
        self.usage = None


def test_empty_answer_is_retried_once_with_more_room():
    pipe = rp.RAGPipeline(FakeStore(), token="x")
    seen = []

    def create(**kwargs):
        seen.append(kwargs["max_tokens"])
        return Msg("" if len(seen) == 1 else "1500 kg")
    pipe.client.chat.completions.create = create
    res = pipe.answer("How much can it carry?")
    assert res["answer"] == "1500 kg" and res["error"] is None
    assert seen == [512, 1024]


def test_still_empty_after_retry_gives_a_message():
    pipe = rp.RAGPipeline(FakeStore(), token="x")
    pipe.client.chat.completions.create = lambda **kw: Msg("")
    res = pipe.answer("How much can it carry?")
    assert res["error"] == "empty" and "empty answer" in res["answer"]


def test_a_refusal_by_the_guard_has_no_error():
    res = rp.RAGPipeline(FakeStore(), token="x").answer("q", min_score=0.99)
    assert res["grounded"] is False and res["error"] is None
