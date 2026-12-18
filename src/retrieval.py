"""Step 6: retrieval of the Top-k most relevant chunks for a question (+ optional re-ranking)."""
from src.config import NEIGHBOR_WINDOW, RERANK_CANDIDATES, TOP_K, USE_RERANKER
from src.embeddings import embed_query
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


def retrieve(question: str, k: int = TOP_K, use_reranker: bool = USE_RERANKER) -> list[dict]:
    """Return the Top-k chunks for the question, with source, page and distance.

    Without re-ranking: the k closest chunks by cosine distance.
    With re-ranking: RERANK_CANDIDATES closest chunks, re-scored by the cross-encoder,
    best k kept (each chunk then also has a "rerank_score").
    """
    if not use_reranker:
        return dense_search(question, k)
    from src.reranker import rerank  # imported lazily: the cross-encoder is only loaded if used
    candidates = dense_search(question, max(k, RERANK_CANDIDATES))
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
