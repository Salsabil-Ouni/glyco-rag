"""Step 8: answer generation with the Groq API."""
import re
import time
from functools import lru_cache

from groq import Groq

from src.config import (CITATION_MARGIN, CITATION_MIN_SUPPORT, DISTANCE_THRESHOLD, GROQ_API_KEY, GROQ_MODEL, MAX_TOKENS,
                        REASONING_EFFORT, REFUSAL_MESSAGE, TEMPERATURE, TOP_K, USE_HYBRID,
                        USE_RERANKER)
from src.lexical import coverage, get_bm25_corpus, tokenize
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


CITATION_GROUP = re.compile(r"(?:\s*\[\s*[^\[\],]+?\s*,\s*p\.\s*\d+\s*\])+")


def normalize_citations(answer: str) -> str:
    """Turn label copies such as '[SOURCE: [doc, p. 2]]' or '[SOURCE: doc, p. 2]' into '[doc, p. 2]'."""
    answer = re.sub(r"\[\s*SOURCE:\s*(\[[^\[\]]+\])\s*\]", r"\1", answer)
    return re.sub(r"\[\s*SOURCE:\s*", "[", answer)


def fix_citation_pages(answer: str, context: list[dict]) -> tuple[str, list[str]]:
    """Check that each cited sentence really comes from the cited page; correct it otherwise.

    The answer is cut into pieces: each piece is the text before a group of citations (or an
    uncited sentence/list item). For each piece, every context page gets a support score =
    share of the piece's content words found on that page, each word weighted by its rarity
    (src/lexical.py: coverage()).
    - The cited pages are kept if at least one of them contains CITATION_MIN_SUPPORT of the
      weighted words or scores within CITATION_MARGIN of the best page (a sentence may combine
      facts from several pages, so a citation is never dropped next to a supported one).
    - If none of the cited pages supports the piece (wrong page, or a document name that is
      not in the context, such as the placeholder "document"), it is replaced by the best page.
    - An uncited piece with clear support (>= CITATION_MIN_SUPPORT) gets the best page.
    - A line made only of citations (one block at the end of the answer) is removed only if
      EVERY piece above it now carries its own citation, so no source is lost.
    Pieces with fewer than 3 content words, or with no clearly supporting page (for example a
    French answer about English passages), keep the model's citations unchanged.
    Returns (corrected answer, list of the changes made).
    """
    pages: dict[tuple[str, str], set[str]] = {}
    for c in context:
        pages.setdefault((doc_name(c["source"]), str(c["page"])), set()).update(tokenize(c["text"]))
    if not pages:
        return answer, []

    idf = get_bm25_corpus()[3].idf

    def support(text: str) -> dict[tuple[str, str], float]:
        words = set(tokenize(text))
        return {key: coverage(words, toks, idf) for key, toks in pages.items()} if len(words) >= 3 else {}

    def label(key: tuple[str, str]) -> str:
        return f"[{key[0]}, p. {key[1]}]"

    changes, out_lines = [], []
    pending_uncited = False  # uncited pieces that received their own citation
    uncovered = False        # uncited pieces with no clearly supporting page
    for line in answer.split("\n"):
        pos, rebuilt, line_has_text = 0, "", False
        pieces = []
        for m in CITATION_GROUP.finditer(line):
            pieces.append((line[pos:m.start()], m.group()))
            pos = m.end()
        if pos < len(line) or not pieces:
            pieces.append((line[pos:], ""))
        for text, cites in pieces:
            if text.strip():
                line_has_text = True
            cited = [(d.strip(), p) for d, p in CITATION.findall(cites)]
            scores = support(text)
            best_key = max(scores, key=scores.get) if scores else None
            best = scores.get(best_key, 0.0) if best_key else 0.0
            known_docs = {d for d, _ in pages}
            if cited and any(d not in known_docs for d, _ in cited):
                # Unknown document name (e.g. the placeholder "document"): keep the page number the
                # model gave and pick, among the context documents having that page, the best match.
                fixed = []
                for d, p in cited:
                    if d in known_docs:
                        fixed.append((d, p))
                        continue
                    same_page = [k for k in pages if k[1] == p] or list(pages)
                    words = set(tokenize(text))
                    choice = max(same_page, key=lambda k: coverage(words, pages[k], idf))
                    fixed.append(choice)
                    changes.append(f"{label((d, p))} -> {label(choice)} (unknown document name) for: {text.strip()[:70]}")
                cited = list(dict.fromkeys(fixed))
                cites = " " + " ".join(label(k) for k in cited)
            if cited and scores and best >= CITATION_MIN_SUPPORT:
                # The model's pages are trusted unless NONE of them supports the sentence. A sentence can
                # combine facts from several pages, so a citation is never dropped next to a supported one.
                supported = any(scores.get(k, 0.0) >= CITATION_MIN_SUPPORT
                                or scores.get(k, 0.0) >= best - CITATION_MARGIN for k in cited)
                if not supported:
                    changes.append(f"{', '.join(label(k) for k in cited)} -> {label(best_key)} for: {text.strip()[:70]}")
                    cites = " " + label(best_key)
            elif not cited and scores and best >= CITATION_MIN_SUPPORT and text.strip():
                cites = " " + label(best_key)
                pending_uncited = True
                changes.append(f"added {label(best_key)} for: {text.strip()[:70]}")
            elif not cited and text.strip() and len(set(tokenize(text))) >= 3:
                uncovered = True
            rebuilt += text.rstrip() + cites if cites else text
        if not line_has_text and line.strip():
            if pending_uncited and not uncovered:
                changes.append(f"removed the grouped citation line: {line.strip()}")
                pending_uncited = False
                continue  # every piece above now carries its own, page-checked citation
            pending_uncited = uncovered = False
        out_lines.append(rebuilt)
    return "\n".join(out_lines), changes


def answer_question(question: str, k: int = TOP_K, threshold: float = DISTANCE_THRESHOLD,
                    use_reranker: bool = USE_RERANKER, use_hybrid: bool = USE_HYBRID,
                    fix_pages: bool = True) -> dict:
    """Full RAG answer.

    Returns {"answer", "sources", "invalid_citations", "citation_fixes", "chunks", "context", "refused",
    "refusal_reason", "best_distance", "timings"}.
    - chunks: the Top-k retrieved chunks (used for the threshold and the diagnostic view);
    - context: those chunks plus their neighbours, as sent to the LLM;
    - sources: the valid citations found in the answer (falls back to the Top-k labels if none);
    - invalid_citations: citations pointing to a page that was not in the context (hallucinated);
    - citation_fixes: page corrections made by fix_citation_pages().
    If the best chunk is farther than `threshold`, the LLM is NOT called.
    """
    start = time.perf_counter()
    chunks = retrieve(question, k=k, use_reranker=use_reranker, use_hybrid=use_hybrid)
    timings = {"retrieval_s": time.perf_counter() - start, "llm_s": 0.0}
    best = min((c["distance"] for c in chunks), default=1.0)

    if not chunks or best > threshold:
        return {"answer": REFUSAL_MESSAGE, "sources": [], "invalid_citations": [], "citation_fixes": [], "chunks": chunks, "context": [], "refused": True,
                "refusal_reason": f"threshold (best distance {best:.3f} > {threshold})",
                "best_distance": best, "timings": timings}

    context = expand_with_neighbors(chunks)
    start = time.perf_counter()
    answer = call_llm(build_messages(question, context))
    timings["llm_s"] = time.perf_counter() - start
    refused = REFUSAL_MESSAGE.split(" / ")[0] in answer or REFUSAL_MESSAGE.split(" / ")[1] in answer
    answer = normalize_citations(answer)
    fixes = []
    if fix_pages and not refused:
        answer, fixes = fix_citation_pages(answer, context)
    valid, invalid = check_citations(answer, context)
    sources = [] if refused else (valid or unique_sources(chunks))
    return {"answer": answer, "sources": sources, "invalid_citations": invalid, "citation_fixes": fixes,
            "chunks": chunks, "context": context,
            "refused": refused, "refusal_reason": "LLM (context lacks the answer)" if refused else None,
            "best_distance": best, "timings": timings}
