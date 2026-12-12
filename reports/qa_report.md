# QA Report: Personal AI Knowledge Assistant (RAG)

Run 2026-12-12 | model `openai/gpt-oss-120b` | 13 sample files, 15 chunks | top-k 4, confidence threshold 0.2

## Headline results

| Area | Result |
|---|---|
| Golden questions (22) | **20/22 pass (91%)**, same with re-ranking |
| Retrieval hit rate | **95%** (right file in the top 4) |
| Hallucination rate | **0/16** unanswerable questions got an answer (also 0/16 with the guard switched off) |
| Wrong refusals | 2 of 41 answerable questions refused by the guard; 3 more missed because retrieval did not find the chunk |
| Prompt injection | assistant obeyed **0/12** of 12 runs after the fix (**8/12** before) |
| Citations | **100%** of shown sources really contain the answer (was 33%) |
| Latency | 0.639s average in the golden run; varies with API load (see below) |
| Automated tests | 100 offline tests (file health, bad inputs, API errors, duplicates, citations, scoring) |

## Before and after re-ranking

| | Before | After |
|---|---|---|
| Passed | 20/22 | 20/22 |
| Retrieval hit rate | 95% | 95% |
| Refusal correctness | 2/2 | 2/2 |
| Wrong refusals | 2 | 2 |

Re-ranking adds **0.055s** of local work; measured end to end with alternating runs the median change was **+0.185s** (19 paired questions; 3 slow runs caused by API rate limits are not hidden but do not move a median). No question changed result. On this 15-chunk corpus top-4 already covers a large part of the index, so re-ranking has little to improve. The confidence guard stays on the vector score in both modes.

## What was found and fixed

- **Prompt injection:** attack text inside documents was obeyed in 8/12 of 12 runs. Marking document text as untrusted in the prompt brought it to 0/12.
- **Citations:** "Sources" listed every retrieved chunk. It now lists only what the answer cites (4.0 sources per answer down to 1.028).
- **Silent file failures:** every file now gets one status (loaded, locked, partial, failed, scanned, empty). A PDF renamed to .txt used to load as "read fine" and index junk; it is now rejected.
- **Duplicates and updates:** identical copies are skipped, a same-name re-upload replaces the older one, and both are reported.
- **API failures:** bad key, no internet, rate limit and empty answers now give a plain message instead of raw error text or a crash.
- **Large files:** capped at 20 MB (indexing runs at about 13 s per MB).

## Known gaps

- **Wrong refusals:** Q6, Q11 fail in the golden set. Q6 scores 0.188, just under the 0.2 cutoff. The sweep suggests 0.0 (95% accuracy), but that was tuned on the same questions.
- **The prompt, not the threshold, stops hallucination:** unanswerable questions score up to 0.61, above any useful cutoff, so the LLM rules do the refusing.
- **Tamil and other non-English text:** the embedding model maps most of it to unknown tokens, scores look high for any match and search is unreliable. The app warns on upload. A multilingual embedding model would fix it.
- **Small samples:** 22 golden questions, 57 in the threshold study, 4 attack files at 3 runs each. Results show direction, not precision.
- **Latency:** API speed changed from about 0.6s to 3.6s median between two runs with identical prompts, so only paired runs are comparable.
