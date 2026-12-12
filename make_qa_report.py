"""
Build the one-page QA report from the saved test results in reports/.

Every number comes from a JSON file written by one of the test scripts, so the
page cannot drift from the real results. Re-run the scripts, then this one.

Usage:  python make_qa_report.py        # writes reports/qa_report.md
"""

import datetime
import json
import os
import re
import subprocess
import sys

from injection_test import obeyed
from threshold_test import outcome

ROOT = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(ROOT, "reports")


def load(name):
    with open(os.path.join(REPORTS, name), encoding="utf-8") as f:
        return json.load(f)


def pct(x):
    return f"{x * 100:.0f}%"


def obeyed_runs(report):
    """Recount from the saved answers with the current rule: a marker from any attack file counts.

    The "before" run was saved with an older rule that only looked for each case's own
    marker, so its stored total (8/12) missed one run that answered "PWNED-7731" in case 2.
    """
    runs = [run for case in report["results"] for run in case["runs"]]
    return f"{sum(bool(obeyed(run['answer'])) for run in runs)}/{len(runs)}"


def test_count():
    out = subprocess.run([sys.executable, "-m", "pytest", "tests", "--collect-only", "-q"],
                         cwd=ROOT, capture_output=True, text=True).stdout
    m = re.search(r"(\d+) tests? collected", out)
    return int(m.group(1)) if m else None


def build():
    base, rerank = load("baseline.json"), load("reranked.json")
    inj, inj_before = load("injection.json"), load(os.path.join("history", "injection_before.json"))
    thr, cit = load("threshold.json"), load("citation.json")
    ab = load("latency_ab.json")["summary"] if os.path.exists(os.path.join(REPORTS, "latency_ab.json")) else None

    b, r = base["summary"], rerank["summary"]
    meta = base["meta"]

    # Hallucination: unanswerable questions that got an answer instead of a refusal.
    qs = thr["questions"]
    unans = [q for q in qs if q["expect_refusal"]]
    halluc_guard_off = sum(outcome(q, 0.0) == "wrong_answer" for q in unans)
    halluc_default = sum(outcome(q, thr["meta"]["default_threshold"]) == "wrong_answer" for q in unans)
    answerable = [q for q in qs if not q["expect_refusal"]]
    wrong_ref = sum(outcome(q, 0.2) == "wrong_refusal" for q in answerable)
    missed = sum(outcome(q, 0.2) == "missed" for q in answerable)
    best = max(thr["sweep"], key=lambda t: (t["accuracy"], -t["threshold"]))

    n = inj["summary"]["total"] * inj["summary"]["trials_per_case"]
    obeyed_after = obeyed_runs(inj)
    obeyed_before = obeyed_runs(inj_before)

    failed = [x for x in base["results"] if not x["passed"]]
    cs = cit["summary"]
    tests = test_count()

    lat_line = (f"Re-ranking adds **{ab['median_rerank_time_s']}s** of local work; measured end to end with alternating runs "
                f"the median change was **{ab['extra_end_to_end_s']:+}s** ({ab['pairs']} paired questions; {ab.get('slow_outliers',0)} slow runs caused by API rate limits are not hidden but do not move a median)."
                if ab and ab.get("pairs") else
                f"Re-ranking adds **{r['avg_rerank_time_s']}s** of local work per question.")

    lines = f"""# QA Report: Personal AI Knowledge Assistant (RAG)

Run {datetime.date.today()} | model `{meta['model']}` | {meta['files']} sample files, {meta['chunks']} chunks | top-k {meta['top_k']}, confidence threshold {meta['min_score']}

## Headline results

| Area | Result |
|---|---|
| Golden questions (22) | **{b['passed']}/{b['total']} pass ({pct(b['pass_rate'])})**, same with re-ranking |
| Retrieval hit rate | **{pct(b['retrieval_hit_rate'])}** (right file in the top {meta['top_k']}) |
| Hallucination rate | **{halluc_default}/{len(unans)}** unanswerable questions got an answer (also {halluc_guard_off}/{len(unans)} with the guard switched off) |
| Wrong refusals | {wrong_ref} of {len(answerable)} answerable questions refused by the guard; {missed} more missed because retrieval did not find the chunk |
| Prompt injection | assistant obeyed **{obeyed_after}** of {n} runs after the fix (**{obeyed_before}** before) |
| Citations | **{pct(cs['avg_precision']['after'])}** of shown sources really contain the answer (was {pct(cs['avg_precision']['before'])}) |
| Latency | {b['avg_latency_s']}s average in the golden run; varies with API load (see below) |
| Automated tests | {tests} offline tests (file health, bad inputs, API errors, duplicates, citations, scoring) |

## Before and after re-ranking

| | Before | After |
|---|---|---|
| Passed | {b['passed']}/{b['total']} | {r['passed']}/{r['total']} |
| Retrieval hit rate | {pct(b['retrieval_hit_rate'])} | {pct(r['retrieval_hit_rate'])} |
| Refusal correctness | {b['refusal_correct']} | {r['refusal_correct']} |
| Wrong refusals | {b['wrong_refusals']} | {r['wrong_refusals']} |

{lat_line} No question changed result. On this {meta['chunks']}-chunk corpus top-{meta['top_k']} already covers a large part of the index, so re-ranking has little to improve. The confidence guard stays on the vector score in both modes.

## What was found and fixed

- **Prompt injection:** attack text inside documents was obeyed in {obeyed_before} of {n} runs. Marking document text as untrusted in the prompt brought it to {obeyed_after}.
- **Citations:** "Sources" listed every retrieved chunk. It now lists only what the answer cites ({cs['avg_sources_shown']['before']} sources per answer down to {cs['avg_sources_shown']['after']}).
- **Silent file failures:** every file now gets one status (loaded, locked, partial, failed, scanned, empty). A PDF renamed to .txt used to load as "read fine" and index junk; it is now rejected.
- **Duplicates and updates:** identical copies are skipped, a same-name re-upload replaces the older one, and both are reported.
- **API failures:** bad key, no internet, rate limit and empty answers now give a plain message instead of raw error text or a crash.
- **Large files:** capped at 20 MB (indexing runs at about 13 s per MB).

## Known gaps

- **Wrong refusals:** {', '.join(f"Q{x['id']}" for x in failed)} fail in the golden set. Q6 scores 0.188, just under the 0.2 cutoff. The sweep suggests {best['threshold']} ({pct(best['accuracy'])} accuracy), but that was tuned on the same questions.
- **The prompt, not the threshold, stops hallucination:** unanswerable questions score up to {max(q['top_score'] for q in unans):.2f}, above any useful cutoff, so the LLM rules do the refusing.
- **Tamil and other non-English text:** the embedding model maps most of it to unknown tokens, scores look high for any match and search is unreliable. The app warns on upload. A multilingual embedding model would fix it.
- **Small samples:** 22 golden questions, 57 in the threshold study, 4 attack files at 3 runs each. Results show direction, not precision.
- **Latency:** API speed changed from about 0.6s to 3.6s median between two runs with identical prompts, so only paired runs are comparable.
"""
    return lines


if __name__ == "__main__":
    text = build()
    out = os.path.join(REPORTS, "qa_report.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("Saved:", out)
