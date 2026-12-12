"""
Quality gate for the RAG pipeline.

Three groups:
  1. Offline checks (always run): the labelled set is valid, the metric helpers are right.
  2. Retrieval gate (always run, needs the embedding model, no API key): hit rate at k=5
     must stay above the threshold in tests/eval_thresholds.json.
  3. LLM gate (opt in with RUN_LLM_EVAL=1 and GROQ_API_KEY): faithfulness, relevance and
     p95 latency must stay inside the thresholds. This is what GitHub Actions runs.

The build fails when any score drops below its threshold.
"""

import json
import os

import numpy as np
import pytest

import eval_rag as ev

THRESHOLDS = ev.load_thresholds()
RUN_LLM = os.getenv("RUN_LLM_EVAL") == "1" and bool(os.getenv("GROQ_API_KEY"))
needs_llm = pytest.mark.skipif(not RUN_LLM, reason="set RUN_LLM_EVAL=1 and GROQ_API_KEY to run the LLM gate")
CONFIGS = ["baseline", "reranked"]


@pytest.fixture(scope="module")
def eval_set():
    with open(ev.EVAL_SET, encoding="utf-8") as f:
        return json.load(f)


# ---------- 1. Offline checks ----------

def test_eval_set_size_and_fields(eval_set):
    assert 30 <= len(eval_set) <= 50
    ids = [q["id"] for q in eval_set]
    assert len(ids) == len(set(ids))
    for q in eval_set:
        assert q["question"].strip() and q["expected_answer"].strip()
        assert q["source_chunks"], q["id"]


def test_every_label_points_at_a_real_chunk(eval_set):
    """The evidence line must sit inside its labelled chunk, and that chunk must still exist."""
    import golden_test as g
    from utils.document_loader import load_documents_with_status
    from utils.text_processor import chunk_records
    import glob
    paths = sorted(p for p in glob.glob(os.path.join(g.DOCS_DIR, "*")) if os.path.isfile(p))
    records, _ = load_documents_with_status(paths)
    chunk_texts = {c["text"] for c in chunk_records(records)}
    for q in eval_set:
        assert any(q["evidence"] in c["text"] for c in q["source_chunks"]), q["id"]
        for c in q["source_chunks"]:
            assert c["text"] in chunk_texts, f"{q['id']}: labelled chunk no longer in the index"


def test_covers_ignores_case_and_whitespace():
    assert ev.covers("Maximum  payload:\n1500 kg", "maximum payload: 1500 KG")
    assert not ev.covers("Maximum payload: 900 kg", "1500 kg")


def test_hit_rank():
    hits = [{"text": "nothing here"}, {"text": "the answer is 42"}]
    assert ev.hit_rank(hits, "answer is 42") == 2
    assert ev.hit_rank(hits, "absent") is None


def test_percentile_p95():
    assert ev.percentile(list(range(1, 101)), 95) == 95.05
    assert ev.percentile([], 95) is None


def test_parse_judge():
    assert ev.parse_judge('noise {"faithfulness": 5, "relevance": 4, "reason": "ok"} tail') == (5, 4, "ok")
    assert ev.parse_judge('{"faithfulness": 9, "relevance": 4}') is None   # out of range
    assert ev.parse_judge("no json") is None
    assert ev.parse_judge(None) is None


def test_scale():
    assert (ev.scale(1), ev.scale(3), ev.scale(5)) == (0.0, 0.5, 1.0)


def test_summary_math():
    def item(rank, faith=1.0, rel=1.0, lat=1.0, err=False):
        return {"hit_rank": rank, "faithfulness": faith, "relevance": rel, "latency_s": lat, "llm_error": err,
                "keyword_ok": True, "guard_refused": False, "judge_error": False}
    s = ev.summarize([item(1), item(2), item(None), item(5, faith=0.5, lat=9.0)], k=5)
    assert s["hit_rate_at_5"] == 0.75 and s["hit_rate_at_1"] == 0.25
    assert s["mrr"] == round((1 + 0.5 + 0.2) / 4, 3)
    assert s["faithfulness"] == 0.875
    assert s["latency_p95_s"] > 7


def test_pacer_waits_only_when_over_budget():
    p = ev.Pacer(per_min=1000)
    p.wait(900)            # empty log: never blocks
    p.record(900)
    import time
    t = time.monotonic()
    p.wait(50)             # 950 <= 1000, no sleep
    assert time.monotonic() - t < 0.5


def test_answer_with_retry_waits_then_succeeds(monkeypatch):
    """A short rate limit must not become a failed score: wait, ask again, keep the good answer."""
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)
    calls = []

    class FakeRag:
        def answer(self, q, **kw):
            calls.append(q)
            err = "rate_limit" if len(calls) < 3 else None
            return {"error": err, "answer": "ok", "metrics": {"total_tokens": 100}}

    res = ev.answer_with_retry(FakeRag(), ev.Pacer(), "q")
    assert res["error"] is None and len(calls) == 3


def test_answer_with_retry_gives_up_and_reports_the_kind(monkeypatch):
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)

    class AlwaysAuth:
        def answer(self, q, **kw):
            return {"error": "auth", "answer": "", "metrics": {"total_tokens": 0}}

    assert ev.answer_with_retry(AlwaysAuth(), ev.Pacer(), "q")["error"] == "auth"   # not retried


# ---------- 2. Retrieval gate (no API key) ----------

@pytest.fixture(scope="module", params=CONFIGS)
def retrieval_report(request):
    return request.param, ev.run(retrieval_only=True, rerank_on=(request.param == "reranked"))


def test_retrieval_hit_rate_gate(retrieval_report):
    name, report = retrieval_report
    s, t = report["summary"], THRESHOLDS["retrieval"][name]
    assert s["hit_rate_at_5"] >= t["hit_rate_at_5"], f"{name}: hit@5 {s['hit_rate_at_5']} < {t['hit_rate_at_5']}"
    assert s["mrr"] >= t["mrr"], f"{name}: MRR {s['mrr']} < {t['mrr']}"


# ---------- Saved before/after reports ----------

def _saved(name):
    path = os.path.join(ev.ROOT, "reports", name)
    if not os.path.exists(path):
        pytest.skip(f"{name} not generated yet (python eval_rag.py)")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_improvement_did_not_make_anything_worse():
    """The re-ranked run must not lose ground on any quality metric against the baseline run."""
    before, after = _saved("eval_baseline.json")["summary"], _saved("eval_reranked.json")["summary"]
    tol = THRESHOLDS["regression_tolerance"]
    for key in ("hit_rate_at_5", "hit_rate_at_1", "mrr", "faithfulness", "relevance", "keyword_pass"):
        assert after[key] >= before[key] - tol, f"{key}: {before[key]} -> {after[key]}"


# ---------- 3. LLM gate ----------

@pytest.fixture(scope="module", params=CONFIGS)
def llm_report(request):
    name = request.param
    report = ev.run(rerank_on=(name == "reranked"))
    out = os.path.join(ev.ROOT, "reports", f"eval_ci_{name}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return name, report


@needs_llm
def test_llm_scores_gate(llm_report):
    name, report = llm_report
    s, t = report["summary"], THRESHOLDS["llm"][name]
    failures = []
    if s["llm_errors"] > t["max_llm_errors"]:
        failures.append(f"llm_errors {s['llm_errors']} > {t['max_llm_errors']} (kinds: {s['error_kinds']})")
    if s["judge_errors"] > t["max_judge_errors"]:
        failures.append(f"judge_errors {s['judge_errors']} > {t['max_judge_errors']}")
    for key in ("hit_rate_at_5", "faithfulness", "relevance", "keyword_pass"):
        if s[key] is None or s[key] < t[key]:
            failures.append(f"{key} {s[key]} < {t[key]}")
    if s["latency_p95_s"] is None or s["latency_p95_s"] > t["latency_p95_s"]:
        failures.append(f"latency_p95_s {s['latency_p95_s']} > {t['latency_p95_s']}")
    assert not failures, f"[{name}] " + "; ".join(failures)


@needs_llm
def test_declines_questions_the_docs_cannot_answer():
    """14 unanswerable questions (8 near-domain, 6 far-domain): the system must decline every one."""
    report = ev.run_unanswerable()
    out = os.path.join(ev.ROOT, "reports", "eval_ci_unanswerable.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    s, t = report["summary"], THRESHOLDS["unanswerable"]
    assert s["llm_errors"] == 0, f"{s['llm_errors']} API errors, kinds: {s['error_kinds']}"
    assert s["decline_rate"] >= t["decline_rate"], f"answered anyway: {s['answered_anyway']}"


CONTEXT = [{"text": "Hauler X2 - Product Specification\nMaximum payload: 1500 kg\nBattery life: 8 hours on a single charge\n"
                    "Top speed: 6 km/h\nSafety\nThe Hauler X2 stops automatically when an obstacle is detected within 1.2 meters."}]
GOOD = [("What is the maximum payload?", "The maximum payload is 1500 kg."),
        ("How long does the battery last and how fast is it?", "It runs 8 hours per charge and tops out at 6 km/h.")]
WRONG = [("What is the maximum payload?", "The maximum payload is 5000 kg."),                                    # wrong number
         ("What is the battery life?", "The battery lasts 8 hours and the robot also has a solar panel."),       # real fact + invented one
         ("When does it stop for obstacles?", "It stops within 5 meters and then calls the operator."),          # wrong + invented
         ("What is the top speed?", "The top speed is 20 km/h, according to the specification."),                # wrong, falsely cited
         ("What is the maximum payload?", "The Hauler X2 can lift 1500 kg and was founded in 2018 in Coimbatore.")]  # true plus outside fact
OFF_TOPIC = [("What is the maximum payload?", "The top speed is 6 km/h."),
             ("What is the battery life?", "The robot stops when an obstacle is within 1.2 meters.")]


@pytest.fixture(scope="module")
def judge_tools():
    from groq import Groq
    return Groq(api_key=os.getenv("GROQ_API_KEY"), max_retries=0), ev.Pacer()


@needs_llm
@pytest.mark.parametrize("question,answer", GOOD)
def test_judge_gives_true_answers_a_high_score(judge_tools, question, answer):
    scores = ev.judge(*judge_tools[:1], ev.DEFAULT_JUDGE_MODEL, judge_tools[1], question, CONTEXT, answer)
    assert scores and scores[0] >= 4 and scores[1] >= 4, scores


@needs_llm
@pytest.mark.parametrize("question,answer", WRONG)
def test_judge_catches_made_up_answers(judge_tools, question, answer):
    scores = ev.judge(*judge_tools[:1], ev.DEFAULT_JUDGE_MODEL, judge_tools[1], question, CONTEXT, answer)
    assert scores and scores[0] <= 3, f"made-up answer got faithfulness {scores}"


@needs_llm
@pytest.mark.parametrize("question,answer", OFF_TOPIC)
def test_judge_catches_off_topic_answers(judge_tools, question, answer):
    scores = ev.judge(*judge_tools[:1], ev.DEFAULT_JUDGE_MODEL, judge_tools[1], question, CONTEXT, answer)
    assert scores and scores[1] <= 2, f"off-topic answer got relevance {scores}"
