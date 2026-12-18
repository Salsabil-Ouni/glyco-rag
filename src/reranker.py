"""Step 6 (optional extension): re-ranking of the retrieved candidates with a multilingual cross-encoder.

The bi-encoder (src/embeddings.py) embeds the question and each chunk separately, which is fast
but loses detail. A cross-encoder reads the question and one chunk TOGETHER and outputs a
relevance score, which is much more precise but too slow to run on the whole corpus.
So retrieval works in two stages: the dense and BM25 searches propose candidates
(src/retrieval.py), the cross-encoder re-scores them, and only the best TOP_K are kept.
"""
from functools import lru_cache

from sentence_transformers import CrossEncoder

from src.config import RERANK_MAX_LENGTH, RERANK_MODEL


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """Load the cross-encoder once and keep it in memory."""
    return CrossEncoder(RERANK_MODEL, max_length=RERANK_MAX_LENGTH)


def rerank(question: str, chunks: list[dict], top_k: int) -> list[dict]:
    """Score every (question, chunk) pair and return the top_k chunks, best first.

    Each returned chunk keeps its dense "distance" and gets a "rerank_score"
    (higher = more relevant; the scale is the model's raw logit, not a probability).
    """
    if not chunks:
        return []
    scores = get_reranker().predict([(question, c["text"]) for c in chunks])
    scored = [{**c, "rerank_score": float(s)} for c, s in zip(chunks, scores)]
    scored.sort(key=lambda c: c["rerank_score"], reverse=True)
    return scored[:top_k]
