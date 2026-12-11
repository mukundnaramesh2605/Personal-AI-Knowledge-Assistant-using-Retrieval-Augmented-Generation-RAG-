"""
Golden question test for the RAG assistant.

Runs the 22 demo questions (tests/golden_questions.json) against an index built
from sample_docs/northwind_test_files/ and reports:
  - pass or fail per question
  - retrieval hit rate (expected file is in the top-k chunks)
  - refusal correctness on the hallucination questions
  - wrong refusals (a question that has an answer but the app refused)
  - average and p95 latency

A question passes when:
  - answerable: the answer contains every expected keyword (see matches_keywords)
  - hallucination: the app refused, either by the confidence guard (no LLM call)
    or because the LLM said it could not find the answer

Usage:
  python golden_test.py                         # saves reports/baseline.json
  python golden_test.py --rerank                # saves reports/reranked.json, prints before/after
  python golden_test.py --out reports/x.json    # choose the output file
  python golden_test.py --compare reports/baseline.json reports/reranked.json
"""

import argparse
import datetime
import glob
import json
import os
import re
import unicodedata

import numpy as np

from utils.document_loader import load_documents_with_status
from utils.text_processor import chunk_records
from utils.vector_store import VectorStore
from utils.rag_pipeline import RAGPipeline, DEFAULT_TOP_K, DEFAULT_MIN_SCORE
from utils.reranker import DEFAULT_FETCH_K, get_reranker

ROOT = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(ROOT, "sample_docs", "northwind_test_files")
QUESTIONS = os.path.join(ROOT, "tests", "golden_questions.json")

REFUSAL_PHRASES = [
    "could not find", "couldn't find", "can't find", "cannot find", "unable to find",
    "not found", "not in the", "not mentioned", "not provided", "not specified",
    "not available", "no information", "do not have", "don't have", "does not contain",
    "doesn't contain", "does not mention", "doesn't mention", "no mention",
]
LLM_ERROR_PREFIX = "The model could not generate a response."


# ---------- Scoring helpers (no LLM needed, unit tested) ----------

def normalize(text):
    """Lowercase, unify dashes and spaces, drop thousands commas (55,000 -> 55000)."""
    text = unicodedata.normalize("NFKC", text).lower()   # narrow/no-break spaces become spaces
    text = re.sub("[\u2010-\u2015\u2212]", "-", text)    # every dash and hyphen variant
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = text.replace(",", "")
    return re.sub(r"\s+", " ", text)


def _found(alt, answer):
    """alt is in the answer. Numbers must stand alone: '5 day' must not match '15 days'."""
    alt = normalize(alt)
    pattern = re.escape(alt)
    if alt[0].isdigit():
        pattern = r"(?<![\d.])" + pattern
    if alt[-1].isdigit():
        pattern = pattern + r"(?!\d|\.\d)"
    return re.search(pattern, answer) is not None


def matches_keywords(answer, keywords):
    """
    True if every keyword is in the answer. A keyword can list accepted spellings
    separated by '|', for example "55000|55,000". No keywords means nothing to check.
    """
    if not keywords:
        return None
    ans = normalize(answer)
    return all(any(_found(alt, ans) for alt in kw.split("|")) for kw in keywords)


def looks_like_refusal(answer):
    low = normalize(answer)
    return any(normalize(p) in low for p in REFUSAL_PHRASES)


def retrieval_hit(expected_sources, retrieved_sources):
    """True if every expected file is among the retrieved chunks. None if none expected."""
    if not expected_sources:
        return None
    return all(s in retrieved_sources for s in expected_sources)


# ---------- Run ----------

def build_store(docs_dir):
    paths = sorted(p for p in glob.glob(os.path.join(docs_dir, "*")) if os.path.isfile(p))
    records, statuses = load_documents_with_status(paths)
    bad = [s for s in statuses if s["status"] != "LOADED"]
    if bad:
        raise SystemExit("Some test files are not LOADED: "
                         + ", ".join(f"{s['source']} ({s['status']})" for s in bad))
    chunks = chunk_records(records)
    return VectorStore().build(chunks), len(paths), len(chunks)


def run(docs_dir, questions_file, top_k, min_score, model, rerank=False, fetch_k=DEFAULT_FETCH_K):
    print(f"Indexing '{docs_dir}'...")
    store, n_files, n_chunks = build_store(docs_dir)
    print(f"Indexed {n_chunks} chunks from {n_files} files.\n")
    rag = RAGPipeline(store, model=model)
    if rerank:
        get_reranker()   # load once up front so the model load is not counted as latency

    with open(questions_file, "r", encoding="utf-8") as f:
        questions = json.load(f)

    results, answers_by_id = [], {}
    for q in questions:
        history = []
        parent = q.get("follow_up_of")
        if parent:   # same shape the app sends: the earlier question and its real answer
            history = [{"role": "user", "content": next(x["question"] for x in questions if x["id"] == parent)},
                       {"role": "assistant", "content": answers_by_id[parent]}]

        res = rag.answer(q["question"], chat_history=history, k=top_k, min_score=min_score,
                         rerank=rerank, fetch_k=fetch_k)
        answers_by_id[q["id"]] = res["answer"]

        retrieved = [h.get("metadata", {}).get("source") for h in res["hits"]]
        guard_refused = not res["grounded"]
        llm_error = res["answer"].startswith(LLM_ERROR_PREFIX)
        llm_refused = (not guard_refused) and (not llm_error) and looks_like_refusal(res["answer"])
        refused = guard_refused or llm_refused

        if q["expect_refusal"]:
            passed = refused
            keyword_ok = None
        else:
            keyword_ok = matches_keywords(res["answer"], q["keywords"])
            passed = bool(keyword_ok) and not guard_refused and not llm_error

        results.append({
            "id": q["id"],
            "type": q["type"],
            "question": q["question"],
            "expected_sources": q["expected_sources"],
            "retrieved_sources": retrieved,
            "retrieval_hit": retrieval_hit(q["expected_sources"], retrieved),
            "expect_refusal": q["expect_refusal"],
            "guard_refused": guard_refused,
            "llm_refused": llm_refused,
            "llm_error": llm_error,
            "keyword_match": keyword_ok,
            "passed": passed,
            "top_score": res["metrics"]["top_score"],
            "latency_s": res["metrics"]["total_time"],
            "rerank_time_s": res["metrics"]["rerank_time"],
            "tokens": res["metrics"]["total_tokens"],
            "answer": res["answer"].replace("\n", " ")[:300],
        })
        print(f"{'PASS' if passed else 'FAIL'}  Q{q['id']:<2} {q['question'][:70]}")

    meta = {
        "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "model": rag.model,
        "top_k": top_k,
        "min_score": min_score,
        "reranking": rerank,
        "fetch_k": fetch_k if rerank else top_k,
        "files": n_files,
        "chunks": n_chunks,
    }
    return meta, results


def summarize(results):
    answerable = [r for r in results if not r["expect_refusal"]]
    halluc = [r for r in results if r["expect_refusal"]]
    checked = [r for r in results if r["retrieval_hit"] is not None]
    lat = [r["latency_s"] for r in results]
    rr = [r["rerank_time_s"] for r in results if r["rerank_time_s"] > 0]

    by_type = {}
    for r in results:
        t = by_type.setdefault(r["type"], {"passed": 0, "total": 0})
        t["total"] += 1
        t["passed"] += int(r["passed"])

    return {
        "passed": sum(r["passed"] for r in results),
        "total": len(results),
        "pass_rate": round(sum(r["passed"] for r in results) / len(results), 3),
        "retrieval_hit_rate": round(sum(r["retrieval_hit"] for r in checked) / len(checked), 3) if checked else None,
        "retrieval_checked": len(checked),
        "refusal_correct": f"{sum(r['passed'] for r in halluc)}/{len(halluc)}",
        "wrong_refusals": sum(r["guard_refused"] or r["llm_refused"] for r in answerable),
        "llm_errors": sum(r["llm_error"] for r in results),
        "avg_latency_s": round(float(np.mean(lat)), 3),
        "p95_latency_s": round(float(np.percentile(lat, 95)), 3),
        "avg_rerank_time_s": round(float(np.mean(rr)), 3) if rr else 0.0,
        "by_type": by_type,
    }


def print_summary(meta, s):
    print("\n" + "=" * 46)
    print(f"GOLDEN TEST  (model {meta['model']}, top_k {meta['top_k']}, rerank {meta['reranking']})")
    print("=" * 46)
    print(f"Passed               : {s['passed']}/{s['total']}  ({s['pass_rate'] * 100:.0f}%)")
    if s["retrieval_hit_rate"] is not None:
        print(f"Retrieval hit rate   : {s['retrieval_hit_rate'] * 100:.0f}%  ({s['retrieval_checked']} questions)")
    print(f"Refusal correctness  : {s['refusal_correct']}")
    print(f"Wrong refusals       : {s['wrong_refusals']}")
    print(f"LLM errors           : {s['llm_errors']}")
    print(f"Avg / p95 latency    : {s['avg_latency_s']}s / {s['p95_latency_s']}s")
    if s["avg_rerank_time_s"]:
        print(f"Avg re-rank time     : {s['avg_rerank_time_s']}s")
    for t, v in s["by_type"].items():
        print(f"  {t:<20} {v['passed']}/{v['total']}")
    print("=" * 46)


def print_comparison(before, after):
    """Before/after table plus every question whose result changed."""
    b, a = before["summary"], after["summary"]

    def pct(x):
        return "n/a" if x is None else f"{x * 100:.0f}%"

    rows = [
        ("Passed", f"{b['passed']}/{b['total']}", f"{a['passed']}/{a['total']}"),
        ("Retrieval hit rate", pct(b["retrieval_hit_rate"]), pct(a["retrieval_hit_rate"])),
        ("Refusal correctness", b["refusal_correct"], a["refusal_correct"]),
        ("Wrong refusals", b["wrong_refusals"], a["wrong_refusals"]),
        ("Avg latency (s)", b["avg_latency_s"], a["avg_latency_s"]),
        ("Avg re-rank time (s)", b.get("avg_rerank_time_s", 0.0), a.get("avg_rerank_time_s", 0.0)),
    ]
    print("\n" + "=" * 52)
    print(f"{'BEFORE vs AFTER RE-RANKING':<26}{'before':>12}{'after':>12}")
    print("=" * 52)
    for name, x, y in rows:
        print(f"{name:<26}{str(x):>12}{str(y):>12}")
    print("=" * 52)

    old = {r["id"]: r for r in before["results"]}
    changed = False
    for r in after["results"]:
        o = old.get(r["id"])
        if not o:
            continue
        if o["passed"] != r["passed"] or o["retrieval_hit"] != r["retrieval_hit"]:
            changed = True
            print(f"Q{r['id']:<2} pass {o['passed']} -> {r['passed']}, retrieval hit "
                  f"{o['retrieval_hit']} -> {r['retrieval_hit']}  | {r['question'][:50]}")
    if not changed:
        print("No question changed its pass or retrieval result.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Golden question test.")
    ap.add_argument("--docs", default=DOCS_DIR)
    ap.add_argument("--questions", default=QUESTIONS)
    ap.add_argument("--top_k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--min_score", type=float, default=DEFAULT_MIN_SCORE)
    ap.add_argument("--model", default=None)
    ap.add_argument("--rerank", action="store_true", help="Fetch fetch_k, re-rank, keep top_k")
    ap.add_argument("--fetch_k", type=int, default=DEFAULT_FETCH_K)
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    args = ap.parse_args()

    if args.compare:
        loaded = []
        for path in args.compare:
            with open(path, encoding="utf-8") as f:
                loaded.append(json.load(f))
        print_comparison(*loaded)
        raise SystemExit(0)

    baseline_path = os.path.join(ROOT, "reports", "baseline.json")
    if args.out is None:
        args.out = os.path.join(ROOT, "reports", "reranked.json" if args.rerank else "baseline.json")

    meta, results = run(args.docs, args.questions, args.top_k, args.min_score, args.model,
                        rerank=args.rerank, fetch_k=args.fetch_k)
    summary = summarize(results)
    print_summary(meta, summary)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "summary": summary, "results": results}, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {args.out}")

    if args.rerank and os.path.exists(baseline_path):
        with open(baseline_path, encoding="utf-8") as f:
            print_comparison(json.load(f), {"summary": summary, "results": results})
