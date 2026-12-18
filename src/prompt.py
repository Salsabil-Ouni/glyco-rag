"""Step 7: context augmentation (prompt construction)."""
from pathlib import Path

from src.config import REFUSAL_MESSAGE

SYSTEM_PROMPT = f"""You are an assistant for glycobiology (glycomics and glycoproteomics).
Rules:
1. Answer ONLY with information found in the CONTEXT below. Do not use outside knowledge.
2. If the CONTEXT contains nothing that answers the question, reply with exactly this sentence and nothing else:
"{REFUSAL_MESSAGE}"
   If the CONTEXT answers only part of the question, answer that part and say clearly which part is not covered by the documents.
3. Cite every fact with its source, copying exactly the "SOURCE:" label written above the passage the fact comes from,
   for example [glycopost_2021, p. 2]. Write only the bracketed part: the real document name and page,
   never the word "document" and never the word "SOURCE".
   Put the citation at the end of EACH sentence or list item it supports, never grouped once at the end of the answer.
   Facts from different passages get different citations, even when the passages follow each other.
4. Answer in the same language as the question (French or English). Be concise and factual."""

USER_PROMPT_TEMPLATE = """CONTEXT:
{context}

QUESTION: {question}

ANSWER (only from the CONTEXT, each sentence followed by its SOURCE label):"""


def doc_name(source: str) -> str:
    """Short document name used in citations: file name without extension."""
    return Path(source).stem


def format_context(chunks: list[dict]) -> str:
    """Join the context passages, each under its [document, p. X] header."""
    # No passage numbers in the headers: with "Passage 10" the model once cited "p. 10".
    return "\n\n".join(f"### SOURCE: [{doc_name(c['source'])}, p. {c['page']}]\n{c['text']}" for c in chunks)


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    """Chat messages for the LLM: system rules + context-augmented user prompt."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(context=format_context(chunks), question=question)},
    ]
