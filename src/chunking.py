"""Step 3: chunking and metadata."""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE


def get_splitter(chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> RecursiveCharacterTextSplitter:
    """Build the LangChain splitter (paragraph > line > sentence > word > character)."""
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",  # a sentence's '. ' stays at the end of its chunk, not the start of the next
    )


def chunk_pages(pages: list[dict], chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Split cleaned pages into chunks.

    Each chunk is {"id", "text", "metadata": {"source", "page", "chunk_index"}}.
    chunk_index counts the chunks of one document from 0, across its pages.
    Chunks never cross a page boundary, so every chunk has exactly one page number.
    """
    splitter = get_splitter(chunk_size, chunk_overlap)
    chunks = []
    counters: dict[str, int] = {}
    for page in pages:
        if not page["text"].strip():
            continue
        for piece in splitter.split_text(page["text"]):
            idx = counters.get(page["source"], 0)
            counters[page["source"]] = idx + 1
            chunks.append({
                "id": f"{page['source']}::p{page['page']}::c{idx}",
                "text": piece,
                "metadata": {"source": page["source"], "page": page["page"], "chunk_index": idx},
            })
    return chunks
