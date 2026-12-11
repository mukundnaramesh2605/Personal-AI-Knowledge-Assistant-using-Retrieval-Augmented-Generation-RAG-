"""
Cross-encoder re-ranking.

FAISS gives a fast first pass (bi-encoder similarity). A cross-encoder reads the
question and each chunk together, which is slower but more accurate, so we use
it only on the top candidates and keep the best few for the prompt.

Scores are on different scales and must not be mixed:
  - "score"        : FAISS cosine similarity (about 0 to 1). The confidence guard uses this.
  - "rerank_score" : cross-encoder logit (can be negative). Used only to order chunks.
"""

import time
from functools import lru_cache

DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"   # small, runs on CPU
DEFAULT_FETCH_K = 10    # candidates pulled from FAISS before re-ranking


@lru_cache(maxsize=2)
def get_reranker(model_name=DEFAULT_RERANK_MODEL):
    """Load the cross-encoder once per process and reuse it."""
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name)


def rerank(query, hits, top_n, model_name=DEFAULT_RERANK_MODEL):
    """
    Re-score hits with the cross-encoder and keep the best top_n.

    Args:
        query:  the user's question
        hits:   FAISS results, [{"text", "metadata", "score"}, ...]
        top_n:  how many chunks to keep

    Returns:
        (kept_hits, seconds)
        Each kept hit keeps its original FAISS "score" and gets a "rerank_score".
    """
    if not hits:
        return [], 0.0
    t0 = time.perf_counter()
    model = get_reranker(model_name)
    scores = model.predict([(query, h["text"]) for h in hits])
    ranked = []
    for hit, s in zip(hits, scores):
        h = dict(hit)
        h["rerank_score"] = float(s)
        ranked.append(h)
    ranked.sort(key=lambda h: h["rerank_score"], reverse=True)
    return ranked[:top_n], time.perf_counter() - t0
