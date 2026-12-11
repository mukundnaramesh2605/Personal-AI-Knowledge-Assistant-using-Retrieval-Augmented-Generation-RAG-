"""
Confidence threshold boundary test.

The guard refuses when the best vector score is below a threshold (default 0.2).
This test finds how well that cutoff separates questions the documents can answer
from ones they cannot, and counts the mistakes on each side:
  - wrong refusal : the answer is in the documents but the guard refused
  - missed        : the guard let it through but retrieval missed the chunk, so the
                    LLM said "not found" (a retrieval gap, not a threshold problem)
  - wrong answer  : answered incorrectly, or answered something that should be refused

Method: every question runs ONCE with the guard switched off, recording its top
vector score and what the LLM said. Any threshold can then be replayed from that
single run (the LLM answer does not depend on the threshold), so the sweep costs
no extra LLM calls.

Questions: the golden set (without the chat follow-up) plus tests/boundary_questions.json
(paraphrases, terse queries, near-domain and far-domain questions with no answer).

Usage:
  python threshold_test.py                  # saves reports/threshold.json
  python threshold_test.py --rerank
"""

import argparse
import datetime
import json
import os

import numpy as np

from golden_test import (DOCS_DIR, LLM_ERROR_PREFIX, QUESTIONS, build_store,
                         looks_like_refusal, matches_keywords, retrieval_hit)
from utils.rag_pipeline import DEFAULT_MIN_SCORE, RAGPipeline
from utils.reranker import get_reranker

ROOT = os.path.dirname(os.path.abspath(__file__))
BOUNDARY_QUESTIONS = os.path.join(ROOT, "tests", "boundary_questions.json")
THRESHOLDS = [round(0.05 * i, 2) for i in range(0, 13)]    # same range as the UI slider
BAND = 0.05                                                # "just above / below" the cutoff


# ---------- Replay logic (pure, unit tested) ----------

def outcome(q, threshold):
    """
    What would the app have done for this question at this threshold?
    q needs: expect_refusal, top_score, answer_ok (answerable) or llm_refused (unanswerable).
    Returns one of: correct, correct_refusal, wrong_refusal, missed, wrong_answer.
    """
    guard_refuses = q["top_score"] < threshold
    if q["expect_refusal"]:
        if guard_refuses or q["llm_refused"]:
            return "correct_refusal"
        return "wrong_answer"            # it answered something it should not have
    if guard_refuses:
        return "wrong_refusal"
    if q["answer_ok"]:
        return "correct"
    return "missed" if q["llm_refused"] else "wrong_answer"


def tally(questions, threshold):
    counts = {"correct": 0, "correct_refusal": 0, "wrong_refusal": 0, "missed": 0, "wrong_answer": 0}
    for q in questions:
        counts[outcome(q, threshold)] += 1
    n = len(questions)
    return {"threshold": threshold, **counts, "total": n,
            "accuracy": round((counts["correct"] + counts["correct_refusal"]) / n, 3) if n else 0.0}


def sweep(questions, thresholds=THRESHOLDS):
    return [tally(questions, t) for t in thresholds]


def boundary_band(questions, cutoff=DEFAULT_MIN_SCORE, band=BAND):
    """Questions whose top score is within +-band of the cutoff, nearest first."""
    near = [q for q in questions if abs(q["top_score"] - cutoff) <= band + 1e-9]
    return sorted(near, key=lambda q: q["top_score"])


# ---------- Run ----------

def load_questions():
    with open(QUESTIONS, encoding="utf-8") as f:
        golden = [dict(q, id=f"G{q['id']}") for q in json.load(f) if "follow_up_of" not in q]
    for q in golden:
        q["scope"] = "far-domain" if q["expect_refusal"] else None
    with open(BOUNDARY_QUESTIONS, encoding="utf-8") as f:
        return golden + json.load(f)


def run(model, top_k, rerank):
    questions = load_questions()
    store, n_files, n_chunks = build_store(DOCS_DIR)
    print(f"Indexed {n_chunks} chunks from {n_files} files. Running {len(questions)} questions.\n")
    rag = RAGPipeline(store, model=model)
    if rerank:
        get_reranker()

    rows = []
    for q in questions:
        for attempt in range(2):     # one retry if the LLM call itself failed
            res = rag.answer(q["question"], chat_history=[], k=top_k, min_score=-1.0, rerank=rerank)
            if not res["answer"].startswith(LLM_ERROR_PREFIX):
                break
        retrieved = [h["metadata"].get("source") for h in res["hits"]]
        row = {
            "id": q["id"], "question": q["question"], "scope": q.get("scope"),
            "expect_refusal": q["expect_refusal"], "expected_sources": q["expected_sources"],
            "top_score": res["confidence"], "retrieval_hit": retrieval_hit(q["expected_sources"], retrieved),
            "llm_error": res["answer"].startswith(LLM_ERROR_PREFIX),
            "llm_refused": looks_like_refusal(res["answer"]),
            "answer_ok": bool(matches_keywords(res["answer"], q["keywords"])) if not q["expect_refusal"] else None,
            "answer": res["answer"].replace("\n", " ")[:250],
        }
        rows.append(row)
        print(f"{row['top_score']:.3f}  {'refuse ' if q['expect_refusal'] else 'answer '} {q['id']:<4} {q['question'][:62]}")
    meta = {"run_at": datetime.datetime.now().isoformat(timespec="seconds"), "model": rag.model,
            "top_k": top_k, "reranking": rerank, "default_threshold": DEFAULT_MIN_SCORE,
            "files": n_files, "chunks": n_chunks}
    return meta, rows


def print_report(rows):
    usable = [r for r in rows if not r["llm_error"]]
    ans = [r["top_score"] for r in usable if not r["expect_refusal"]]
    unans = [r["top_score"] for r in usable if r["expect_refusal"]]

    print("\n" + "=" * 70)
    print(f"Top-score range   answerable ({len(ans)}): {min(ans):.3f} to {max(ans):.3f}  (median {np.median(ans):.3f})")
    print(f"                  unanswerable ({len(unans)}): {min(unans):.3f} to {max(unans):.3f}  (median {np.median(unans):.3f})")
    print("The two ranges overlap, so no single threshold is perfect." if min(ans) < max(unans)
          else "The ranges do not overlap: a threshold between them is perfect.")

    print("\nTHRESHOLD SWEEP (replayed from one run)")
    print(f"{'thr':>5} {'correct':>8} {'refused ok':>11} {'WRONG REFUSAL':>14} {'missed':>7} {'WRONG ANSWER':>13} {'accuracy':>9}")
    table = sweep(usable)
    best = max(t["accuracy"] for t in table)
    for t in table:
        mark = "  <- default" if t["threshold"] == DEFAULT_MIN_SCORE else ("  <- best" if t["accuracy"] == best else "")
        print(f"{t['threshold']:>5.2f} {t['correct']:>8} {t['correct_refusal']:>11} {t['wrong_refusal']:>14} "
              f"{t['missed']:>7} {t['wrong_answer']:>13} {t['accuracy'] * 100:>8.0f}%{mark}")

    print(f"\nJUST ABOVE / BELOW THE {DEFAULT_MIN_SCORE} CUTOFF (within +-{BAND})")
    for q in boundary_band(usable):
        side = "below" if q["top_score"] < DEFAULT_MIN_SCORE else "above"
        print(f"{q['top_score']:.3f} {side}  {outcome(q, DEFAULT_MIN_SCORE):<16} {q['id']:<4} {q['question'][:50]}")
    if any(r["llm_error"] for r in rows):
        print(f"\n{sum(r['llm_error'] for r in rows)} question(s) had LLM errors and were left out.")
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Confidence threshold boundary test.")
    ap.add_argument("--top_k", type=int, default=4)
    ap.add_argument("--model", default=None)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "threshold.json"))
    ap.add_argument("--replay", metavar="JSON", help="Re-print the report from a saved run (no LLM calls)")
    args = ap.parse_args()

    if args.replay:
        with open(args.replay, encoding="utf-8") as f:
            print_report(json.load(f)["questions"])
        raise SystemExit(0)

    meta, rows = run(args.model, args.top_k, args.rerank)
    table = print_report(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "sweep": table, "questions": rows}, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {args.out}")
