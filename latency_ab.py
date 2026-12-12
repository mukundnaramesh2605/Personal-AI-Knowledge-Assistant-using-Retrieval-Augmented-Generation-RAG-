"""
Fair latency comparison: re-ranking off vs on.

LLM speed changes a lot from minute to minute, so two separate runs cannot be
compared. This runs each question with BOTH settings back to back (alternating
which goes first) and compares the pairs.

Usage:  python latency_ab.py     # saves reports/latency_ab.json
"""

import json
import os
import time

import numpy as np

from golden_test import DOCS_DIR, QUESTIONS, build_store
from utils.rag_pipeline import RAGPipeline
from utils.reranker import get_reranker

ROOT = os.path.dirname(os.path.abspath(__file__))
PAUSE_S = 8          # free tier allows 8000 tokens/min; one call is about 730 tokens
RATE_WAITS = (20, 30, 40)


def ask(rag, question, rerank):
    """One call; if the API says rate limit, wait and try again (measurement only)."""
    for wait in (0,) + RATE_WAITS:
        time.sleep(wait)
        res = rag.answer(question, chat_history=[], rerank=rerank)
        if res["error"] != "rate_limit":
            break
    time.sleep(PAUSE_S)
    return res

if __name__ == "__main__":
    with open(QUESTIONS, encoding="utf-8") as f:
        questions = [q for q in json.load(f) if "follow_up_of" not in q]
    store, _, _ = build_store(DOCS_DIR)
    rag = RAGPipeline(store)
    get_reranker()

    pairs, errors = [], []
    for i, q in enumerate(questions):
        order = [False, True] if i % 2 == 0 else [True, False]
        t, failed = {}, False
        for rerank in order:
            res = ask(rag, q["question"], rerank)
            t[rerank] = res["metrics"]
            failed = failed or bool(res["error"])
            if res["error"]:
                errors.append(res["error"])
        if failed or not t[False]["generation_time"] or not t[True]["generation_time"]:
            continue    # the guard refused one of them, so there is no LLM time to compare
        print(f"{len(pairs) + 1:>2}. off {t[False]['total_time']}s  on {t[True]['total_time']}s  {q['question'][:50]}", flush=True)
        pairs.append({"question": q["question"], "off_total": t[False]["total_time"], "on_total": t[True]["total_time"],
                      "rerank_time": t[True]["rerank_time"], "off_llm": t[False]["generation_time"],
                      "on_llm": t[True]["generation_time"]})

    def avg(key):
        # median, so a few rate-limit waits do not skew the result
        return round(float(np.median([p[key] for p in pairs])), 3)

    summary = {"pairs": len(pairs), "llm_errors": len(errors), "error_kinds": sorted(set(errors)), "median_total_off_s": avg("off_total"), "median_total_on_s": avg("on_total"),
               "median_rerank_time_s": avg("rerank_time"), "median_llm_off_s": avg("off_llm"), "median_llm_on_s": avg("on_llm")}
    summary["extra_end_to_end_s"] = round(summary["median_total_on_s"] - summary["median_total_off_s"], 3)
    print(json.dumps(summary, indent=2))
    out = os.path.join(ROOT, "reports", "latency_ab.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "pairs": pairs}, f, indent=2)
    print("Saved:", out)
