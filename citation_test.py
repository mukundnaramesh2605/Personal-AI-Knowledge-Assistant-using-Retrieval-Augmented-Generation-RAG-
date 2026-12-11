"""
Citation check: does the cited page, slide or sheet really contain the answer?

For every answerable question the assistant answers correctly, look at the sources
shown to the user (file plus page, slide or sheet) and test the chunks behind each
label against the expected answer keywords:
  - supporting source : the label has a chunk containing at least one keyword group
  - supported answer  : the shown sources together contain every keyword group
  - precision         : share of shown sources that are supporting

It compares two lists from the same run:
  - retrieved : every chunk sent to the model (what "Sources" used to show)
  - cited     : only the sources the answer points to (what it shows now)

Usage:
  python citation_test.py            # saves reports/citation.json
"""

import argparse
import datetime
import json
import os
import re

import numpy as np

from golden_test import DOCS_DIR, _found, build_store, matches_keywords, normalize
from threshold_test import load_questions
from utils.rag_pipeline import RAGPipeline, source_label

ROOT = os.path.dirname(os.path.abspath(__file__))


def chunk_has(text, keywords):
    """
    Do all keyword groups appear in this chunk text? Commas become spaces first, so
    CSV rows like "30,55000,VoltCore" are not glued into "3055000".
    """
    t = normalize(text.replace(",", " "))

    def core(alt):
        # "5 days" in an answer is just "5" in a table row: judge the number alone
        m = re.match(r"^(\d[\d.]*)\s*[a-z-]+$", normalize(alt))
        return m.group(1) if m else alt

    return all(any(_found(core(alt), t) for alt in kw.split("|")) for kw in keywords)


def label_support(hits, keywords):
    """
    {label: bool} saying whether each source label has a chunk with any keyword group,
    and whether the labels together cover every keyword group.
    """
    by_label = {}
    for h in hits:
        by_label.setdefault(source_label(h), []).append(h["text"])
    support = {label: any(chunk_has(t, [kw]) for t in texts for kw in keywords)
               for label, texts in by_label.items()}
    return by_label, support


def score_sources(shown, by_label, support, keywords):
    """Precision and coverage for one list of shown source labels."""
    shown = [s for s in shown if s in by_label]
    if not shown:
        return {"shown": 0, "supporting": 0, "precision": 0.0, "supported": False}
    good = sum(support[s] for s in shown)
    combined = " ".join(t for s in shown for t in by_label[s])
    return {"shown": len(shown), "supporting": good, "precision": round(good / len(shown), 3),
            "supported": chunk_has(combined, keywords)}


def run(model, top_k):
    questions = [q for q in load_questions() if not q["expect_refusal"]]
    store, n_files, n_chunks = build_store(DOCS_DIR)
    rag = RAGPipeline(store, model=model)
    rows = []
    for q in questions:
        res = rag.answer(q["question"], chat_history=[], k=top_k)
        correct = (not res["error"]) and res["grounded"] and bool(matches_keywords(res["answer"], q["keywords"]))
        if not correct:
            print(f"skip  {q['id']:<4} answer not correct ({q['question'][:55]})")
            continue
        by_label, support = label_support(res["hits"], q["keywords"])
        before = score_sources(res["retrieved_sources"], by_label, support, q["keywords"])
        after = score_sources(res["sources"], by_label, support, q["keywords"])
        wrong = [s for s in res["sources"] if s in support and not support[s]]
        rows.append({"id": q["id"], "question": q["question"], "retrieved_sources": res["retrieved_sources"],
                     "cited_sources": res["sources"], "before": before, "after": after,
                     "cited_but_no_evidence": wrong, "answer": res["answer"].replace("\n", " ")[:200]})
        print(f"{'ok  ' if after['supported'] and not wrong else 'CHECK'}  {q['id']:<4} precision {before['precision']:.2f} -> {after['precision']:.2f}   {q['question'][:50]}")
    meta = {"run_at": datetime.datetime.now().isoformat(timespec="seconds"), "model": rag.model, "top_k": top_k}
    return meta, rows


def summarize(rows):
    def avg(key, side):
        return round(float(np.mean([r[side][key] for r in rows])), 3)
    return {
        "questions_checked": len(rows),
        "avg_sources_shown": {"before": avg("shown", "before"), "after": avg("shown", "after")},
        "avg_precision": {"before": avg("precision", "before"), "after": avg("precision", "after")},
        "answer_supported": {"before": f"{sum(r['before']['supported'] for r in rows)}/{len(rows)}",
                             "after": f"{sum(r['after']['supported'] for r in rows)}/{len(rows)}"},
        "cited_but_no_evidence": sum(bool(r["cited_but_no_evidence"]) for r in rows),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Citation check.")
    ap.add_argument("--top_k", type=int, default=4)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "citation.json"))
    args = ap.parse_args()

    meta, rows = run(args.model, args.top_k)
    s = summarize(rows)
    print("\n" + "=" * 56)
    print(f"Correctly answered questions checked : {s['questions_checked']}")
    print(f"{'':36}{'before':>10}{'after':>10}")
    print(f"{'Sources shown per answer (avg)':36}{s['avg_sources_shown']['before']:>10}{s['avg_sources_shown']['after']:>10}")
    print(f"{'Share that really contain the answer':36}{s['avg_precision']['before']:>10}{s['avg_precision']['after']:>10}")
    print(f"{'Answer fully backed by shown sources':36}{s['answer_supported']['before']:>10}{s['answer_supported']['after']:>10}")
    print(f"Answers citing a source with no evidence: {s['cited_but_no_evidence']}")
    print("=" * 56)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "summary": s, "questions": rows}, f, indent=2, ensure_ascii=False)
    print(f"Saved: {args.out}")
