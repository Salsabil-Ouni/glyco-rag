"""Step 6: retrieval of the Top-k most relevant chunks for a question.

Required step: dense search (cosine similarity in Chroma), see dense_search().
Optional extensions, each switchable in src/config.py:
- hybrid retrieval: BM25 keyword search runs next to the dense search (USE_HYBRID);
- re-ranking: a cross-encoder re-scores the candidates of both searches (USE_RERANKER).
"""
import numpy as np

from src.config import (CANDIDATES_PER_RETRIEVER, NEIGHBOR_WINDOW, RRF_K, TOP_K, USE_HYBRID,
                        USE_RERANKER)
from src.embeddings import embed_query
from src.lexical import get_bm25_corpus
from src.vectorstore import get_collection


def dense_search(question: str, n: int) -> list[dict]:
    """Embed the question and return the n closest chunks in Chroma, closest first.

    Each result: {"text", "source", "page", "chunk_index", "distance"}
    (distance = Chroma cosine distance, 0 = identical, larger = less similar).
    """
    collection = get_collection()
    query_vector = embed_query(question)
    res = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=n,
        include=["documents", "metadatas", "distances"],
    )
    results = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        results.append({
            "text": text,
            "source": meta["source"],
            "page": meta["page"],
            "chunk_index": meta["chunk_index"],
            "distance": float(dist),
        })
    return results


def keyword_search(question: str, n: int) -> list[dict]:
    """BM25 keyword search: the n chunks sharing the most (rare) words with the question.

    Each result has the same fields as dense_search(), including the cosine "distance"
    (computed from the stored vectors) so that the refusal threshold works the same way,
    plus "bm25_score".
    """
    ids, texts, metas, index = get_bm25_corpus()
    scores = index.scores(question)
    best = [i for i in np.argsort(scores)[::-1][:n] if scores[i] > 0]
    if not best:
        return []
    stored = get_collection().get(ids=[ids[i] for i in best], include=["embeddings"])
    vectors = dict(zip(stored["ids"], stored["embeddings"]))
    q = embed_query(question)
    results = []
    for i in best:
        m = metas[i]
        results.append({
            "text": texts[i], "source": m["source"], "page": m["page"], "chunk_index": m["chunk_index"],
            "distance": float(1.0 - np.dot(q, np.asarray(vectors[ids[i]]))),
            "bm25_score": float(scores[i]),
        })
    return results


def _key(c: dict) -> tuple[str, int]:
    return c["source"], c["chunk_index"]


def hybrid_candidates(question: str, n: int) -> list[dict]:
    """Union of the n best dense chunks and the n best BM25 chunks (no duplicates).
    "found_by" tells which search found each chunk: dense, keyword or both."""
    dense = dense_search(question, n)
    keyword = keyword_search(question, n)
    pool: dict[tuple[str, int], dict] = {}
    for c in dense:
        pool[_key(c)] = {**c, "found_by": "dense"}
    for c in keyword:
        if _key(c) in pool:
            pool[_key(c)].update(found_by="both", bm25_score=c["bm25_score"])
        else:
            pool[_key(c)] = {**c, "found_by": "keyword"}
    return list(pool.values())


def rrf_fusion(question: str, k: int, n: int = 30) -> list[dict]:
    """Hybrid retrieval WITHOUT the re-ranker: Reciprocal Rank Fusion of the dense and BM25 rankings
    (score = sum of 1 / (RRF_K + rank) over both lists)."""
    rankings = [dense_search(question, n), keyword_search(question, n)]
    fused: dict[tuple[str, int], dict] = {}
    for ranking in rankings:
        for rank, c in enumerate(ranking, start=1):
            entry = fused.setdefault(_key(c), {**c, "rrf_score": 0.0})
            entry["rrf_score"] += 1.0 / (RRF_K + rank)
    return sorted(fused.values(), key=lambda c: c["rrf_score"], reverse=True)[:k]


def retrieve(question: str, k: int = TOP_K, use_reranker: bool = USE_RERANKER,
             use_hybrid: bool = USE_HYBRID) -> list[dict]:
    """Return the Top-k chunks for the question, each with source, page and cosine distance.

    - plain (both options off): the k closest chunks by cosine distance;
    - hybrid only: dense and BM25 rankings fused with RRF, best k kept;
    - hybrid + re-ranker (default): the CANDIDATES_PER_RETRIEVER best chunks of each search are
      re-scored by the cross-encoder and the best k kept (each then has a "rerank_score");
    - re-ranker only: the 30 closest dense chunks are re-scored.
    """
    if not use_reranker:
        return rrf_fusion(question, k) if use_hybrid else dense_search(question, k)
    from src.reranker import rerank  # imported lazily: the cross-encoder is only loaded if used
    if use_hybrid:
        candidates = hybrid_candidates(question, max(k, CANDIDATES_PER_RETRIEVER))
    else:
        candidates = dense_search(question, max(k, 30))
    return rerank(question, candidates, top_k=k)


def expand_with_neighbors(chunks: list[dict], window: int = NEIGHBOR_WINDOW) -> list[dict]:
    """Context expansion: add the chunks just before/after each retrieved chunk (same document).

    Returns the passages to put in the prompt, ordered by document and chunk_index so that
    neighbours are adjacent and read as continuous text. Retrieved chunks are marked
    "retrieved": True, added neighbours "retrieved": False. Each keeps its own page number.
    """
    if window <= 0 or not chunks:
        return [{**c, "retrieved": True} for c in chunks]
    wanted: dict[tuple[str, int], dict] = {(c["source"], c["chunk_index"]): {**c, "retrieved": True} for c in chunks}
    collection = get_collection()
    for c in chunks:
        indices = [c["chunk_index"] + d for d in range(-window, window + 1) if d != 0 and c["chunk_index"] + d >= 0]
        missing = [i for i in indices if (c["source"], i) not in wanted]
        if not missing:
            continue
        res = collection.get(
            where={"$and": [{"source": c["source"]}, {"chunk_index": {"$in": missing}}]},
            include=["documents", "metadatas"],
        )
        for text, meta in zip(res["documents"], res["metadatas"]):
            wanted[(meta["source"], meta["chunk_index"])] = {
                "text": text, "source": meta["source"], "page": meta["page"],
                "chunk_index": meta["chunk_index"], "retrieved": False,
            }
    return [wanted[key] for key in sorted(wanted)]
