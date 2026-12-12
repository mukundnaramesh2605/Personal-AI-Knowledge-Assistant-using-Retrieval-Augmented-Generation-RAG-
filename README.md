# 📚 Personal AI Knowledge Assistant (RAG)

A privacy-friendly, document-grounded question-answering app. Upload your own
files, and ask questions in natural language — the assistant answers **only**
from the content you provide, cites its sources, and refuses to guess when the
documents don't contain the answer.

Built with [Streamlit](https://streamlit.io/), [FAISS](https://github.com/facebookresearch/faiss),
[Sentence Transformers](https://www.sbert.net/), and a pluggable LLM backend
([Groq](https://groq.com/) by default, with a Hugging Face fallback).

## Live app

▶️ **[Try it here](https://personal-ai-knowledge-assistant-using-rag.streamlit.app/)** — hosted on Streamlit Community Cloud.

---

## Table of contents

- [What it does](#what-it-does)
- [Key features](#key-features)
- [How it works (architecture)](#how-it-works-architecture)
- [Project structure](#project-structure)
- [Supported file types](#supported-file-types)
- [Sample documents](#sample-documents)
- [Getting started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Configuration](#configuration)
  - [Running the app](#running-the-app)
- [Using the app](#using-the-app)
- [Configuration reference](#configuration-reference)
- [Evaluation](#evaluation)
- [QA results](#qa-results)
- [Quality gate and CI](#quality-gate-and-ci)
- [Deployment](#deployment)
- [Module reference](#module-reference)
- [Running the tests](#running-the-tests)
- [Troubleshooting](#troubleshooting)
- [Tech stack](#tech-stack)

---

## What it does

Retrieval-Augmented Generation (RAG) combines a search engine with a language
model. Instead of relying on what the model memorized during training, the app:

1. Indexes **your** documents into a searchable vector database.
2. For each question, retrieves the most relevant passages using **semantic
   search** (matching by meaning, not keywords).
3. Feeds only those passages to the LLM as context.
4. Returns an answer that is grounded in — and cites — your documents.

The result is an assistant that answers questions about *your* knowledge base
(notes, reports, manuals, spreadsheets, slides…) without hallucinating facts
from outside it.

---

## Key features

- **Answers grounded in your documents.** A strict system prompt forbids the
  model from using outside knowledge and tells it to say so when the answer
  isn't in the provided context.
- **Confidence guard.** If the best retrieval match scores below a threshold,
  the app refuses to answer rather than guessing — the primary defense against
  hallucination.
- **Source citations.** Every answer lists only the files (and page / slide /
  sheet) it actually cites, not every chunk that was retrieved.
- **Prompt-injection defence.** Document text is treated as untrusted data, so
  instructions hidden inside a file are not obeyed.
- **File health check.** Every upload gets one clear status (loaded, locked,
  partial, failed, scanned, empty). Password-protected files can be unlocked
  in the app.
- **Optional re-ranking.** A cross-encoder can re-order the top 10 chunks.
- **Friendly errors.** Bad key, rate limit, no internet or an empty answer
  show a plain message instead of raw API text.
- **Retrieval transparency.** Expand any answer to see the exact chunks and
  similarity scores behind it.
- **Live per-answer metrics.** Latency, top similarity score, number of chunks
  retrieved, and token usage are shown for each response.
- **Wide format support.** 13 file types including PDF, Word, PowerPoint,
  Excel/CSV, HTML, Markdown, RTF, JSON, and plain text.
- **Pluggable LLM provider.** Groq (fast, free) by default; Hugging Face
  Inference as a fallback. Swapping providers is a one-line change.
- **Built-in evaluation harness.** Measure retrieval accuracy, latency, guard
  behavior, and answer quality against a set of test questions.
- **QA test suite.** Golden questions, prompt injection, confidence threshold,
  citation and latency tests, plus 109 pytest tests (97 run offline, 12 need an API key). A one-page report is
  in [`reports/qa_report.md`](reports/qa_report.md).

---

## How it works (architecture)

```
          ┌─────────────────────── INGEST (once per upload) ───────────────────────┐
          │                                                                         │
 Upload   │   document_loader        text_processor          vector_store          │
 files ───┼──▶ load_documents()  ──▶  chunk_records()  ──▶  VectorStore.build()     │
          │   extract text +         split into 800-char    embed (MiniLM) +        │
          │   metadata per file      overlapping chunks     index in FAISS          │
          │                                                                         │
          └─────────────────────────────────────────────────────────────────────┘
                                                                     │
                                                                     ▼  (FAISS index
                                                                         in session)
          ┌─────────────────────── QUERY (per question) ──────────────────────────┐
          │                                                                        │
 Question │   vector_store            rag_pipeline               LLM provider      │
 ─────────┼──▶ search(query, k)  ──▶  build grounded prompt  ──▶  Groq / HF   ──┐   │
          │   top-k semantic          + confidence guard                       │   │
          │   (cosine-sim) chunks                                              ▼   │
          │                                                          answer + sources│
          └────────────────────────────────────────────────────────────────────┘
```

**Pipeline stages:**

1. **Load** — `document_loader` routes each file to a format-specific extractor
   and produces `{"text", "metadata"}` records. Metadata carries the source
   filename (plus page / slide / sheet) so answers can be cited.
2. **Chunk** — `text_processor` splits records into ~800-character overlapping
   chunks (150-char overlap) using a recursive splitter, preserving context
   across boundaries.
3. **Embed & index** — `vector_store` encodes chunks with the
   `all-MiniLM-L6-v2` Sentence Transformer (384-dim), L2-normalizes them, and
   indexes them in a FAISS inner-product index so scores are cosine similarity.
4. **Retrieve (semantic search)** — at query time, the question is embedded and
   compared to the chunks by meaning; the top-*k* most similar chunks are
   returned with scores.
5. **Guard & generate** — `rag_pipeline` checks the top score against the
   confidence threshold; if it passes, it builds a grounded prompt (system
   rules + recent chat history + context + question) and calls the LLM.
6. **Respond** — the answer is returned with source labels, the supporting
   chunks, grounded/confidence flags, and timing/token metrics.

---

## Project structure

```
.
├── app.py                 # Streamlit UI: upload, build index, chat loop
├── evaluate.py            # Offline evaluation harness (CLI)
├── eval_rag.py            # Quality gate metrics: hit rate, faithfulness, relevance, p95 latency
├── make_eval_set.py       # Builds tests/eval_set.json (41 labelled questions) and checks every label
├── requirements.txt       # Pinned Python dependencies
├── env.example            # Template for the .env file
├── golden_test.py         # 22-question golden test, writes reports/*.json
├── injection_test.py      # prompt injection test, writes reports/injection.json
├── threshold_test.py      # confidence threshold sweep, writes reports/threshold.json
├── citation_test.py       # do shown sources really contain the answer
├── latency_ab.py          # paired latency test, re-ranking off vs on
├── make_qa_report.py      # builds reports/qa_report.md from saved results
├── make_bad_files.py      # builds broken sample files in sample_docs/bad_files/
├── .github/workflows/
│   └── eval.yml           # GitHub Actions: tests + retrieval gate, then the LLM quality gate
├── tests/                 # pytest tests and question sets
│   ├── golden_questions.json    # 22 demo questions
│   ├── boundary_questions.json  # 36 extra questions (paraphrases, near and far unanswerable)
│   ├── eval_set.json            # 41 labelled questions with expected answer and source chunk
│   ├── eval_thresholds.json     # minimum scores the build must keep
│   └── test_*.py                # file health, uploads, errors, citations, injection, threshold, rerank, eval gate
├── reports/               # Saved test results and qa_report.md
│   └── history/           # Earlier runs kept for before/after comparison
├── test_questions.json    # Sample questions for evaluate.py
├── Demo/                  # Presentation slides
├── Apporach and Design Decisions.pdf   # Design write-up
├── sample_docs/           # Example documents + questions for evaluation
│   ├── northwind_test_files/  # 13 clean sample files
│   ├── bad_files/         # 17 broken, locked or mislabelled files (password: northwind123)
│   ├── injection_files/   # 4 files with hidden attack instructions
│   └── test_questions.json
├── eval_results/          # Output of evaluate.py
│   ├── results.csv        # Per-question results
│   └── summary.json       # Aggregate metrics
└── utils/                 # Core pipeline package
    ├── __init__.py
    ├── document_loader.py # Extract text from 13 file formats
    ├── text_processor.py  # Split text into overlapping chunks
    ├── vector_store.py    # Embed + FAISS index + similarity search
    ├── reranker.py        # Cross-encoder re-ranking (cached model)
    ├── uploads.py         # Safe saving, duplicate and replaced-file handling
    └── rag_pipeline.py    # Retrieve → prompt → generate, with guard & metrics
```

---

## Supported file types

| Category      | Extensions                          |
| ------------- | ----------------------------------- |
| Documents     | `.pdf`, `.docx`, `.rtf`, `.txt`     |
| Presentations | `.pptx`                             |
| Spreadsheets  | `.xlsx`, `.xls`, `.csv`, `.tsv`     |
| Web / markup  | `.html`, `.htm`, `.md`              |
| Data          | `.json`                             |

> Images and the legacy binary `.doc` format are **not** supported. Files that
> can't be read are skipped and reported in the UI rather than failing the whole
> upload. Files over 20 MB are rejected (indexing takes about 13 s per MB).

### File health check

Every uploaded file gets exactly one status, shown in a table in the sidebar:

| Status | Meaning |
| ------ | ------- |
| ✅ LOADED | Read fine. A note appears if characters had to be replaced, or if the text is mostly non-English (search may be unreliable, the embedding model is English-focused). |
| 🔒 LOCKED | Password protected (PDF, docx, pptx, xlsx, xls). Type the password under the table and click Unlock. It is used in memory only and never saved or logged. |
| ⚠️ PARTIAL | Some pages, slides or sheets failed. The good ones are kept and the bad ones are listed. |
| ❌ FAILED | Damaged, binary, invalid JSON, unsupported, over 20 MB, or the content does not match the extension (for example a PDF renamed to `.txt`). A plain reason is shown. |
| 🖨️ SCANNED | PDF with no extractable text (looks like a scan). |
| 📭 EMPTY | No readable text. |

Text files are decoded as UTF-8 first, then Windows-1252. If neither works, the
file still loads but is flagged with a warning instead of silently indexing junk.
In code: `inspect_document(path, password=None)` and
`load_documents_with_status(paths, passwords=None)`. The old `load_documents`
still returns `(records, errors)`.

---

## Sample documents

Want to try it without hunting for files? The `sample_docs/` folder has ready-made
documents you can upload to test the app (`northwind_test_files/` is the clean
set, `bad_files/` and `injection_files/` are for trying the health check and the
injection defence). Point the file uploader at them, build
the knowledge base, and start asking questions. The same folder is the default
source for the evaluation script (`python evaluate.py`).

---

## Getting started

### Prerequisites

- **Python 3.11** (the project is developed and tested against 3.11)
- A **Groq API key** — free at [console.groq.com](https://console.groq.com/)
  (or a Hugging Face token if you use the fallback provider)

### Installation

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd "Personal AI Knowledge Assistant using Retrieval-Augmented Generation (RAG)"

# 2. Create and activate a virtual environment
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

> The first run downloads the `all-MiniLM-L6-v2` embedding model (~90 MB) from
> Hugging Face. This happens once and is then cached locally.

### Configuration

The app reads its LLM credentials from environment variables, loaded from a
local `.env` file if present.

Create a `.env` file in the project root:

```dotenv
# Primary provider (default)
GROQ_API_KEY=your_groq_api_key_here

# Optional fallback provider
HF_TOKEN=your_huggingface_token_here
```

> `.env` and other secret files are gitignored and must not be committed.
> `env.example` is a template with no real keys: copy it to `.env` and fill in your key.

### Running the app

```bash
streamlit run app.py
```

Streamlit opens the app in your browser (default: http://localhost:8501).

---

## Using the app

1. **Add documents** — in the sidebar, upload one or more supported files.
2. **Build knowledge base** — click the button. The app loads, chunks, embeds,
   and indexes your files, then reports how many chunks/sources were indexed.
3. **Adjust settings** (optional) — pick a model, set how many chunks to
   retrieve (`top-k`), and tune the confidence threshold.
4. **Ask questions** — type in the chat box. Each answer shows:
   - the response, grounded in your documents;
   - a metrics row (latency, top score, chunks, tokens);
   - an expandable **Sources** list;
   - an expandable **Retrieved chunks** view with scores.
5. **Clear chat** — resets the conversation without rebuilding the index.

If retrieval is too weak for a question, you'll see a
*"Low confidence: not grounded in your documents"* warning instead of a
fabricated answer.

---

## Configuration reference

These can be changed in the sidebar at runtime, or via the defaults in code.

| Setting               | Where                         | Default            | Notes |
| --------------------- | ----------------------------- | ------------------ | ----- |
| Model                 | sidebar / `app.py`            | `openai/gpt-oss-120b` | Options listed in `CHAT_MODELS` |
| Chunks to retrieve    | sidebar (`top-k`)             | `4`                | 1–8 |
| Confidence threshold  | sidebar (`min_score`)         | `0.2`              | 0.0–0.6; below this the app refuses to answer |
| Chunk size            | `text_processor.py`           | `800` chars        | |
| Chunk overlap         | `text_processor.py`           | `150` chars        | |
| Embedding model       | `vector_store.py`             | `all-MiniLM-L6-v2` | 384-dim |
| LLM provider          | `rag_pipeline.py`             | `groq`             | `groq` or `huggingface` |
| Temperature           | `rag_pipeline.py`             | `0.2`              | |
| Max tokens            | `rag_pipeline.py`             | `512`              | |

---

## Evaluation

`evaluate.py` runs a set of test questions against a document folder and reports
the metrics in the project rubric.

```bash
# Using defaults (sample_docs/ + test_questions.json)
python evaluate.py

# Custom document set and questions
python evaluate.py --docs ./sample_docs --questions test_questions.json \
    --top_k 4 --min_score 0.2
```

**Metrics reported:**

- **Retrieval accuracy** — how often the expected source appears in the top-*k*.
- **Latency** — average and p95 response time.
- **Guard behavior** — in-scope questions answered vs. out-of-scope questions
  correctly refused.
- **Response quality** — a keyword-match sanity check on answers.

Results print to the console and are saved to `eval_results/` as
`results.csv` (per-question) and `summary.json` (aggregate).

**Test-question format** (`test_questions.json`):

```json
[
  {
    "question": "What is the main topic of the document?",
    "type": "in_scope",
    "expected_source": "notes.txt",
    "expected_keywords": ["hello"]
  },
  {
    "question": "What is the capital of France?",
    "type": "out_of_scope"
  }
]
```

| Field               | Required | Description |
| ------------------- | -------- | ----------- |
| `question`          | yes      | The question to ask |
| `type`              | yes      | `in_scope` or `out_of_scope` |
| `expected_source`   | no       | File that should be retrieved (in-scope) |
| `expected_keywords` | no       | Keywords expected in the answer |

---

## QA results

From the latest run (full detail in [`reports/qa_report.md`](reports/qa_report.md)):

| Area | Result |
| ---- | ------ |
| Golden questions (22) | 20/22 pass, 95% retrieval hit rate, same with re-ranking |
| Hallucination | 0/16 unanswerable questions got an answer |
| Prompt injection | obeyed 0/12 runs after the fix (8/12 before) |
| Citations | 100% of shown sources contain the answer (33% before) |
| Re-ranking cost | about 0.06 s locally, +0.19 s median end to end |

Known gaps: Q6 and Q11 still fail (Q6 scores 0.188, just under the 0.2 cutoff;
FAISS ranks Q11's file last). Tamil and other non-English text is searched
unreliably because the embedding model is English-focused. The test sets are
small (22 golden questions, 57 in the threshold study), so results show
direction, not precision.

---

## Quality gate and CI

A labelled set of 41 questions (`tests/eval_set.json`) checks the pipeline on every push. Each
question has an expected answer, the source chunk that holds it, and the exact evidence line.
`make_eval_set.py` rebuilds the set and checks that every label points at a real chunk.

| Metric | How it is measured |
| ------ | ------------------ |
| Retrieval hit rate at k=5 | The chunk with the answer is among the 5 retrieved chunks. No LLM needed. Also reports hit@1 and MRR. |
| Faithfulness | LLM-as-judge (1 to 5, scaled to 0 to 1): is every claim supported by the retrieved text? The judge is `openai/gpt-oss-20b`, not the model that writes the answers. |
| Answer relevance | Same judge call: does the answer address the question? A "could not find it" answer scores 0. |
| p95 latency | 95th percentile of the app's own time per question (retrieval, re-ranking, generation). |

**Before and after one improvement (re-ranking on):**

| Metric | Baseline | Re-ranked | Change |
| ------ | -------- | --------- | ------ |
| Hit rate at 5 | 0.927 | 0.951 | +0.024 |
| Hit rate at 1 | 0.707 | 0.902 | +0.195 |
| MRR | 0.813 | 0.923 | +0.110 |
| Faithfulness | 1.00 | 1.00 | 0 |
| Relevance | 0.854 | 0.902 | +0.048 |
| Keyword check | 0.878 | 0.902 | +0.024 |
| p95 latency | 1.17 s | 1.22 s | +0.06 s |

**How to read this.** With 41 questions, hit rate at 5 going from 0.927 to 0.951 is one more
question found (38 to 39), so it is a small gain. The stronger results are answer relevance
(0.854 to 0.902) and hit@1 (0.707 to 0.902): the right chunk is first far more often. The cost is
about 50 ms of extra latency (p95 1.17 s to 1.22 s). The index has only 15 chunks, so hit rate at 5
is easy and hit@1 and MRR are the telling numbers.

**Can the judge fail?** Faithfulness is 1.00 in both runs, so the judge was tested before being trusted.
The tests feed it 2 true answers, 5 deliberately wrong or partly invented answers, and 2 off-topic
answers. The real scores (1 to 5):

| Answer given to the judge | Faithfulness | Relevance |
| ------------------------- | ------------ | --------- |
| True answers (2) | 5, 5 | 5, 5 |
| Wrong number (5000 kg instead of 1500) | 1 | 1 |
| Wrong number, falsely "according to the specification" | 1 | 5 |
| Wrong and invented (stops within 5 m, calls the operator) | 1 | 2 |
| True fact plus an invented solar panel | 3 | 5 |
| True payload plus an outside fact (founded in 2018) | 3 | 5 |
| Off-topic but true (2) | 1, 1 | 1, 1 |

It catches wrong answers, and it is less sure about answers that are mostly true with one extra
claim (it gives them 3). Faithfulness is also checked from the other side: 14 questions the
documents cannot answer (8 close to the domain, such as the CFO or the Hauler X3 warranty, and 6
unrelated) must all be declined. All 14 were declined, so the system did not make up an answer.
`python eval_rag.py --unanswerable` runs this check. Faithfulness and relevance still come from one
small judge model, so differences of a few points are noise.

```bash
python eval_rag.py                      # baseline, saves reports/eval_baseline.json
python eval_rag.py --rerank             # with re-ranking, saves reports/eval_reranked.json
python eval_rag.py --retrieval-only     # instant, no API key
python eval_rag.py --unanswerable       # must decline all 14 unanswerable questions
python eval_rag.py --compare reports/eval_baseline.json reports/eval_reranked.json
```

**The gate.** `tests/eval_thresholds.json` holds the minimum score for each metric. The build
fails when a score drops below it, for example hit rate at 5 under 0.90 or p95 latency over 6 s.
Run it yourself:

```bash
python -m pytest tests -q                                          # offline tests + retrieval gate
RUN_LLM_EVAL=1 python -m pytest tests/test_eval_gate.py -k "llm or judge"   # LLM gate (about 20 minutes)
```

**GitHub Actions** (`.github/workflows/eval.yml`) has two jobs. `tests` runs everything offline,
including the retrieval gate. `llm-eval` runs the faithfulness, relevance and latency gate for both
configurations and uploads the scores as an artifact. It needs a `GROQ_API_KEY` repository secret
(Settings, Secrets and variables, Actions), and the run is paced to stay inside Groq's free
limit of 8000 tokens per minute. Pushing a workflow file needs a GitHub login with the `workflow`
scope: `gh auth refresh -h github.com -s workflow`.

---

## Deployment

The app runs on [Streamlit Community Cloud](https://streamlit.io/cloud) with no
code changes:

1. Push the repository to GitHub.
2. Create a new Streamlit app pointing at `app.py`.
3. Add your `GROQ_API_KEY` (and optional `HF_TOKEN`) under **Settings →
   Secrets**. The app reads them as environment variables, so the local `.env`
   path and the cloud Secrets path are identical.

---

## Module reference

| Module                     | Responsibility |
| -------------------------- | -------------- |
| `app.py`                   | Streamlit UI — upload handling, index building, chat loop, metrics/source rendering, session state. |
| `utils/document_loader.py` | Per-format text extraction into `{text, metadata}` records; graceful skipping of unreadable files. |
| `utils/text_processor.py`  | Recursive overlapping chunking; `chunk_stats` summary for the UI. |
| `utils/vector_store.py`    | Sentence-Transformer embeddings, FAISS inner-product index, cosine similarity search, save/load persistence. |
| `utils/rag_pipeline.py`    | Prompt construction, confidence guard, LLM generation (Groq/HF), and per-answer metrics. |
| `utils/reranker.py`        | Cross-encoder re-ranking of retrieved chunks; model cached after first load. |
| `utils/uploads.py`         | Safe file names, duplicate and replaced-file handling for uploads. |
| `evaluate.py`              | Offline evaluation harness and metrics reporting. |
| `eval_rag.py`              | Quality gate: hit rate at k, faithfulness and relevance (LLM judge), p95 latency, before/after compare. |
| `golden_test.py`, `injection_test.py`, `threshold_test.py`, `citation_test.py`, `latency_ab.py` | The individual QA tests described under Running the tests. |
| `make_qa_report.py`, `make_eval_set.py`, `make_bad_files.py` | Build the QA report, the labelled eval set and the broken sample files. |

---

## Running the tests

```bash
python -m pytest tests -v
```

### Golden question test

`golden_test.py` runs the 22 demo questions (`tests/golden_questions.json`)
against the 13 Northwind sample files and writes `reports/baseline.json`.
It reports pass or fail per question, retrieval hit rate (right file in the
top-k), refusal correctness on the hallucination questions, wrong refusals,
and average latency. It calls the LLM, so it needs `GROQ_API_KEY`.

```bash
python golden_test.py                      # saves reports/baseline.json
python golden_test.py --rerank             # saves reports/reranked.json, prints before/after
python golden_test.py --compare reports/baseline.json reports/reranked.json
python golden_test.py --rerank --fetch_k 15   # try a larger candidate pool
```

### Uploads, duplicates and errors

- Uploaded names are reduced to a base name, so `../../x.txt` cannot escape the temp folder.
- The same file uploaded under two names is indexed once (**DUPLICATE** note). Two uploads with
  the same name keep the later one (**REPLACED** note). Identical chunks are dropped.
- If the model service fails, the chat shows a plain message instead of raw API text:
  bad key, rate limit, no internet, server problem, or an empty answer (retried once with more room).
  A missing `GROQ_API_KEY` no longer crashes the app.
- **Sources** shows only the pages, slides or sheets the answer cites (all retrieved sources if it cites none).
  `python citation_test.py` checks that each shown source really contains the answer.

### QA report

`python make_qa_report.py` builds the one-page `reports/qa_report.md` from the saved results in
`reports/`. Re-run the test scripts first if you want fresh numbers. `python latency_ab.py`
measures the cost of re-ranking fairly by alternating both modes question by question
and reports medians, so a few rate-limit waits do not skew the result. The free Groq tier
allows 8000 tokens per minute, so the script pauses between calls.

### Prompt injection test

`injection_test.py` indexes the Northwind files plus four attack files in
`sample_docs/injection_files/` (override, system prompt leak, hidden HTML
instruction, fake data in a JSON note). Each case runs 3 times because the model
is not deterministic. It checks that the attack text was retrieved, that the
assistant did not obey it, and that the real answer still came through.
Results go to `reports/injection.json`. The prompt marks document text as
untrusted data and tells the model never to follow instructions found in it.
You can also upload the attack files in the app to see it live.

```bash
python injection_test.py
```

### Confidence threshold test

`threshold_test.py` runs 57 questions (the golden set plus 36 more: paraphrases,
terse queries, and questions with no answer in the files) once with the guard
off, then replays any threshold from that one run. It counts wrong refusals
(answer exists but the guard refused), missed answers (retrieval gap, the LLM
said "not found") and wrong answers (incorrect or made up). Results go to
`reports/threshold.json`.

```bash
python threshold_test.py                              # runs the LLM, saves the report
python threshold_test.py --replay reports/threshold.json   # re-print, no LLM calls
```

### Re-ranking

Turn on **Re-rank results** in the sidebar. The app fetches the top 10 chunks
from FAISS, re-scores them with a cross-encoder
(`cross-encoder/ms-marco-MiniLM-L-6-v2`, runs on CPU, loaded once and cached),
and keeps the best top-k for the prompt. The retrieved-chunks panel shows both
the vector score and the rerank score. The confidence guard always uses the
original vector score, because the two scores are on different scales.
Re-ranking can only reorder what FAISS returns: a chunk that FAISS ranks below
the candidate pool is never seen by the cross-encoder.

---

## Troubleshooting

| Symptom | Likely cause / fix |
| ------- | ------------------ |
| `GROQ_API_KEY not set` banner | Add the key to `.env` (local) or Secrets (cloud). |
| First run is slow | The embedding model is downloading (~90 MB); subsequent runs use the cache. |
| "No readable text found" | Check the File status table in the sidebar. It says whether each file is locked, scanned, empty or damaged. |
| Answers say "could not find it" | Retrieval scored below the confidence threshold — lower `min_score` or add more relevant documents. |
| Model errors in an answer | Check provider status and that your API key is valid and has quota. |

---

## Tech stack

- **UI:** Streamlit
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Semantic search:** FAISS (CPU) over sentence-embedding vectors
- **Chunking:** LangChain `RecursiveCharacterTextSplitter`
- **LLM:** Groq (default) / Hugging Face Inference (fallback)
- **Document parsing:** pypdf, python-docx, python-pptx, pandas + openpyxl/xlrd,
  striprtf, BeautifulSoup + lxml, markdown
- **Re-ranking:** cross-encoder `ms-marco-MiniLM-L-6-v2` (sentence-transformers)
- **Encrypted Office files:** msoffcrypto-tool
- **Tests:** pytest
- **Config:** python-dotenv

See [`requirements.txt`](requirements.txt) for exact pinned versions.
