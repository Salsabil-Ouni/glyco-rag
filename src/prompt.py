"""Step 7: context augmentation (prompt construction)."""
from pathlib import Path

from src.config import REFUSAL_MESSAGE

SYSTEM_PROMPT = f"""You are an assistant for glycobiology (glycomics and glycoproteomics).
Rules:
1. Answer ONLY with information found in the CONTEXT below. Do not use outside knowledge.
2. If the CONTEXT contains nothing that answers the question, reply with exactly this sentence and nothing else:
"{REFUSAL_MESSAGE}"
   If the CONTEXT answers only part of the question, answer that part and say clearly which part is not covered by the documents.
3. Cite every fact with its source in the form [document, p. X], copying exactly the "SOURCE:" label written above the passage the fact comes from.
4. Answer in the same language as the question (French or English). Be concise and factual."""

USER_PROMPT_TEMPLATE = """CONTEXT:
{context}

QUESTION: {question}

ANSWER (only from the CONTEXT, with [document, p. X] citations):"""


def doc_name(source: str) -> str:
    """Short document name used in citations: file name without extension."""
    return Path(source).stem


def format_context(chunks: list[dict]) -> str:
    """Put the context passages in a numbered block, each with its [document, p. X] header."""
    # No passage numbers in the headers: with "Passage 10" the model once cited "p. 10".
    return "\n\n".join(f"### SOURCE: [{doc_name(c['source'])}, p. {c['page']}]\n{c['text']}" for c in chunks)


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    """Chat messages for the LLM: system rules + context-augmented user prompt."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(context=format_context(chunks), question=question)},
    ]
