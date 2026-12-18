"""Five end-to-end tests of the RAG pipeline (retrieval + Groq generation).

Run from the project root:  python tests/run_tests.py
Options: --extra (2 former failure cases), --no-rerank, --no-hybrid (compare with simpler retrieval),
         --pace (25 s between questions, so the free Groq tier does not slow the timed calls down).
Requires: python ingest.py already run, and GROQ_API_KEY in .env.

Expected answers were written by reading the four PDFs in data/.
T5 is NOT in the corpus: no document gives an incubation temperature or time
for PNGase F (the enzyme is only named once, in glycopost_unicarbdr_2025 p. 1).
"""
import sys
import textwrap
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

from src.config import (CANDIDATES_PER_RETRIEVER, DISTANCE_THRESHOLD, RERANK_MODEL, TOP_K,  # noqa: E402
                        USE_HYBRID, USE_RERANKER)
from src.generation import answer_question  # noqa: E402
from src.prompt import doc_name  # noqa: E402

TESTS = [
    {
        "id": "T1",
        "type": "explicit question",
        "question": "Which proteomics repository system was GlycoPOST adapted from?",
        "expected": "The jPOST repository system, a stable MS data repository for proteomics [glycopost_2021, p. 2].",
        "should_refuse": False,
    },
    {
        "id": "T2",
        "type": "explicit question (French)",
        "question": "Comment s'appelle l'outil qui permet de visualiser les résultats d'identification dans GlycoPOST pendant la période d'embargo ?",
        "expected": "MiniCarb-Viewer, extracted from UniCarb-DR [glycopost_unicarbdr_2025, p. 3 / p. 7].",
        "should_refuse": False,
    },
    {
        "id": "T3",
        "type": "needs several passages",
        "question": "What roles do GlycoPOST, UniCarb-DR and GlyTouCan each play in the GlyCosmos portal?",
        "expected": "GlycoPOST: repository for raw MS data; UniCarb-DR: repository of peak lists / GlycoWorkbench "
                    "identification results; GlyTouCan: international glycan structure repository assigning accession "
                    "numbers [glycopost_2021, p. 2; glycopost_unicarbdr_2025, p. 2; mirage_guidelines_update_2025, p. 3/6].",
        "should_refuse": False,
    },
    {
        "id": "T4",
        "type": "reworded question",
        "question": "In which file types can the glycan array software developed at Imperial College save its processed results for reporting?",
        "expected": "CarbArrayART exports processed data and metadata as Excel, PDF and Word "
                    "[carbarrayart_2022, p. 1 / p. 3]; .csv and .xml are planned for future versions (p. 4).",
        "should_refuse": False,
    },
    {
        "id": "T5",
        "type": "absent from the corpus",
        "question": "At what temperature and for how long should PNGase F digestion be incubated to release N-glycans?",
        "expected": "REFUSAL (no incubation conditions are given in any document).",
        "should_refuse": True,
    },
]


# Former failures (run with:  python tests/run_tests.py --extra).
# With dense retrieval only (--no-rerank --no-hybrid) the gold chunk is NOT in the Top-4:
# X1 dense rank 28, X2 rank 6. BM25 finds the X1 chunk at rank 1; hybrid + re-ranker gives rank 1 (X1), 2 (X2).
# X2 also tests the citation page check: the sections are on p. 4, the subsections on p. 5.
EXTRA_CASES = [
    {
        "id": "X1",
        "type": "former failure: explicit",
        "question": "What are the five metadata presets that GlycoPOST uses to describe a mass spectrometry experiment?",
        "expected": "Sample preparation; General features; Ion sources; Ion transfer optics; "
                    "Spectrum and peak list generation and annotation [glycopost_2021, p. 2].",
        "should_refuse": False,
    },
    {
        "id": "X2",
        "type": "former failure: multi-passage",
        "question": "What are the four main sections of the updated MIRAGE MS guidelines, and which subsections make up the Quantification & Statistics section?",
        "expected": "General Features; Experimental Design; Data Processing & Identification; Quantification & Statistics "
                    "(mirage p. 4). Subsections: Quantification Method Description, Quantification Processing, Assessments "
                    "(mirage p. 5).",
        "should_refuse": False,
    },
]


def show(text: str, width: int = 100, indent: str = "    ") -> str:
    return "\n".join(textwrap.fill(line, width, initial_indent=indent, subsequent_indent=indent)
                     for line in text.splitlines() if line.strip())


def main() -> None:
    # Load the models before timing, as the app does at start-up (st.cache_resource).
    from src.embeddings import get_embedding_model
    from src.lexical import get_bm25_corpus
    from src.reranker import get_reranker
    get_embedding_model(); get_reranker(); get_bm25_corpus()

    use_reranker = USE_RERANKER and "--no-rerank" not in sys.argv
    use_hybrid = USE_HYBRID and "--no-hybrid" not in sys.argv
    print(f"Top-k = {TOP_K}, distance threshold = {DISTANCE_THRESHOLD}")
    print(f"Hybrid (dense + BM25): {f'ON ({CANDIDATES_PER_RETRIEVER} candidates per search)' if use_hybrid else 'OFF (dense only)'}")
    print(f"Re-ranking: {f'ON ({RERANK_MODEL})' if use_reranker else 'OFF'}\n")
    summary = []
    cases = TESTS + (EXTRA_CASES if "--extra" in sys.argv else [])
    pace = "--pace" in sys.argv  # wait between questions so Groq's free tier (8,000 tokens/min) does not throttle
    for n, t in enumerate(cases):
        if pace and n:
            time.sleep(25)
        start = time.perf_counter()
        r = answer_question(t["question"], use_reranker=use_reranker, use_hybrid=use_hybrid)
        elapsed = time.perf_counter() - start
        ok = r["refused"] == t["should_refuse"]
        summary.append((t["id"], t["type"], r["refused"], r["best_distance"], elapsed, r.get("timings", {}), ok))

        print("=" * 100)
        print(f"{t['id']}  ({t['type']})")
        print("=" * 100)
        print(f"QUESTION: {t['question']}")
        print(f"EXPECTED: {t['expected']}")
        print("ANSWER:")
        print(show(r["answer"]))
        print(f"SOURCES : {', '.join(r['sources']) if r['sources'] else '(none)'}")
        if r.get("citation_fixes"):
            print("CITATION PAGE CHECK:")
            print("\n".join("    " + f for f in r["citation_fixes"]))
        if r.get("invalid_citations"):
            print(f"WARNING invalid citations (page not in context): {', '.join(r['invalid_citations'])}")
        if r["refused"]:
            print(f"REFUSED BY: {r['refusal_reason']}")
        print(f"RETRIEVED CHUNKS (Top-{len(r['chunks'])}):")
        for i, c in enumerate(r["chunks"], start=1):
            score = f"  rerank score = {c['rerank_score']:.3f}" if "rerank_score" in c else ""
            score += f"  found by {c['found_by']}" if "found_by" in c else ""
            print(f"  #{i} [{doc_name(c['source'])}, p. {c['page']}] chunk {c['chunk_index']}  distance = {c['distance']:.4f}{score}")
            print(show(c["text"][:300] + (" [...]" if len(c["text"]) > 300 else ""), indent="      "))
        if r.get("context"):
            added = [c for c in r["context"] if not c.get("retrieved")]
            print(f"CONTEXT SENT TO LLM: {len(r['context'])} passages ({len(r['context']) - len(added)} retrieved + {len(added)} neighbours)")
        tm = r.get("timings", {})
        print(f"TIME: {elapsed:.2f} s (retrieval {tm.get('retrieval_s', 0):.2f} s, LLM {tm.get('llm_s', 0):.2f} s)")
        print(f"RESULT: {'PASS' if ok else 'FAIL'} (refusal expected: {t['should_refuse']}, got: {r['refused']})\n")

    print("=" * 100)
    print("SUMMARY")
    for tid, ttype, refused, best, elapsed, tm, ok in summary:
        print(f"  {tid}  {ttype:<30} best distance {best:.4f}  refused={str(refused):<5}  "
              f"{elapsed:5.2f} s (retrieval {tm.get('retrieval_s', 0):.2f}, LLM {tm.get('llm_s', 0):.2f})  {'PASS' if ok else 'FAIL'}")
    print("Note: PASS checks the refusal behaviour; read the answers above against EXPECTED for content.")


if __name__ == "__main__":
    main()
