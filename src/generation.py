"""Step 8: answer generation with the Groq API."""
import re
from functools import lru_cache

from groq import Groq

from src.config import (DISTANCE_THRESHOLD, GROQ_API_KEY, GROQ_MODEL, MAX_TOKENS,
                        REASONING_EFFORT, REFUSAL_MESSAGE, TEMPERATURE, TOP_K, USE_RERANKER)
from src.prompt import build_messages, doc_name
from src.retrieval import expand_with_neighbors, retrieve


@lru_cache(maxsize=1)
def get_groq_client() -> Groq:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing. Copy .env.example to .env and add your key.")
    return Groq(api_key=GROQ_API_KEY)


def call_llm(messages: list[dict]) -> str:
    """Send the messages to Groq (model from config, temperature 0)."""
    extra = {}
    if GROQ_MODEL.startswith("openai/gpt-oss"):
        # Reasoning model: keep reasoning short and out of the returned text.
        extra = {"reasoning_effort": REASONING_EFFORT, "include_reasoning": False}
    response = get_groq_client().chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        **extra,
    )
    return response.choices[0].message.content.strip()


def unique_sources(chunks: list[dict]) -> list[str]:
    """'[document, p. X]' labels of the retrieved chunks, without duplicates, in rank order."""
    seen = []
    for c in chunks:
        label = f"[{doc_name(c['source'])}, p. {c['page']}]"
        if label not in seen:
            seen.append(label)
    return seen


CITATION = re.compile(r"\[\s*([^\[\],]+?)\s*,\s*p\.\s*(\d+)\s*\]")


def check_citations(answer: str, context: list[dict]) -> tuple[list[str], list[str]]:
    """Split the '[document, p. X]' citations of the answer into (valid, invalid), in order of first use.
    A citation is valid only if that document page is one of the passages sent to the LLM."""
    allowed = {(doc_name(c["source"]), str(c["page"])) for c in context}
    valid, invalid = [], []
    for doc, page in CITATION.findall(answer):
        label = f"[{doc}, p. {page}]"
        target = valid if (doc, page) in allowed else invalid
        if label not in target:
            target.append(label)
    return valid, invalid


def answer_question(question: str, k: int = TOP_K, threshold: float = DISTANCE_THRESHOLD,
                    use_reranker: bool = USE_RERANKER) -> dict:
    """Full RAG answer.

    Returns {"answer", "sources", "invalid_citations", "chunks", "context", "refused", "refusal_reason", "best_distance"}.
    - chunks: the Top-k retrieved chunks (used for the threshold and the diagnostic view);
    - context: those chunks plus their neighbours, as sent to the LLM;
    - sources: the valid citations found in the answer (falls back to the Top-k labels if none);
    - invalid_citations: citations pointing to a page that was not in the context (hallucinated).
    If the best chunk is farther than `threshold`, the LLM is NOT called.
    """
    chunks = retrieve(question, k=k, use_reranker=use_reranker)
    best = min((c["distance"] for c in chunks), default=1.0)

    if not chunks or best > threshold:
        return {"answer": REFUSAL_MESSAGE, "sources": [], "invalid_citations": [], "chunks": chunks, "context": [], "refused": True,
                "refusal_reason": f"threshold (best distance {best:.3f} > {threshold})",
                "best_distance": best}

    context = expand_with_neighbors(chunks)
    answer = call_llm(build_messages(question, context))
    refused = REFUSAL_MESSAGE.split(" / ")[0] in answer or REFUSAL_MESSAGE.split(" / ")[1] in answer
    valid, invalid = check_citations(answer, context)
    sources = [] if refused else (valid or unique_sources(chunks))
    return {"answer": answer, "sources": sources, "invalid_citations": invalid, "chunks": chunks, "context": context,
            "refused": refused, "refusal_reason": "LLM (context lacks the answer)" if refused else None,
            "best_distance": best}
