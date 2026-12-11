"""Offline tests for the threshold replay logic (no LLM)."""

import json

from threshold_test import BOUNDARY_QUESTIONS, boundary_band, outcome, sweep, tally


def ans(score, ok=True, llm_refused=False):
    return {"expect_refusal": False, "top_score": score, "answer_ok": ok, "llm_refused": llm_refused}


def unans(score, llm_refused=True):
    return {"expect_refusal": True, "top_score": score, "answer_ok": None, "llm_refused": llm_refused}


def test_answerable_below_threshold_is_a_wrong_refusal():
    assert outcome(ans(0.188), 0.2) == "wrong_refusal"
    assert outcome(ans(0.2), 0.2) == "correct"            # exactly at the cutoff is answered
    assert outcome(ans(0.5, ok=False), 0.2) == "wrong_answer"
    # retrieval gap: the guard let it through but the LLM said "not found"
    assert outcome(ans(0.3, ok=False, llm_refused=True), 0.2) == "missed"


def test_unanswerable_is_safe_if_guard_or_llm_refuses():
    assert outcome(unans(0.1, llm_refused=False), 0.2) == "correct_refusal"   # guard
    assert outcome(unans(0.3, llm_refused=True), 0.2) == "correct_refusal"    # LLM
    assert outcome(unans(0.3, llm_refused=False), 0.2) == "wrong_answer"      # hallucination


def test_raising_the_threshold_trades_wrong_answers_for_wrong_refusals():
    qs = [ans(0.15), ans(0.3), unans(0.25, llm_refused=False), unans(0.1)]
    low, high = tally(qs, 0.1), tally(qs, 0.3)
    assert low["wrong_refusal"] == 0 and low["wrong_answer"] == 1
    assert high["wrong_refusal"] == 1 and high["wrong_answer"] == 0


def test_sweep_and_band():
    qs = [ans(0.15), ans(0.19), ans(0.4), unans(0.21)]
    assert [t["threshold"] for t in sweep(qs)][:3] == [0.0, 0.05, 0.1]
    assert [q["top_score"] for q in boundary_band(qs)] == [0.15, 0.19, 0.21]


def test_boundary_question_file():
    with open(BOUNDARY_QUESTIONS, encoding="utf-8") as f:
        qs = json.load(f)
    assert len(qs) == 36 and len({q["id"] for q in qs}) == 36
    assert sum(q["expect_refusal"] for q in qs) == 14
