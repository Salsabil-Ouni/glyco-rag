"""Ingestion, steps 1 to 5: loading, parsing & preprocessing, chunking & metadata, embeddings, indexing & storage.

Run:  python ingest.py
Prints readable intermediate results for every step.
"""
import sys
import textwrap

from src.chunking import chunk_pages
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, CHROMA_DIR, DATA_DIR, EMBEDDING_MODEL
from src.embeddings import embed_texts
from src.loader import list_pdfs, load_documents
from src.preprocess import clean_pages
from src.vectorstore import index_chunks

sys.stdout.reconfigure(encoding="utf-8")


def title(text: str) -> None:
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def sample(text: str, n: int = 600, width: int = 100) -> str:
    """First n characters, wrapped for a readable console output."""
    cut = text[:n] + (" [...]" if len(text) > n else "")
    lines = []
    for raw_line in cut.splitlines() or [""]:
        lines.extend(textwrap.wrap(raw_line, width) or [""])
    return textwrap.indent("\n".join(lines), "    | ")


def main() -> None:
    # Step 1. Loading
    title("STEP 1  LOADING          [src/loader.py : list_pdfs()]")
    pdfs = list_pdfs()
    print(f"Folder: {DATA_DIR}")
    for pdf in pdfs:
        print(f"  - {pdf.name:<38} {pdf.stat().st_size / 1024:>7.0f} KB")
    print(f"  {len(pdfs)} PDF files found")

    # Step 2. Parsing & Preprocessing
    title("STEP 2  PARSING & PREPROCESSING   [src/loader.py : load_documents()  +  src/preprocess.py : clean_pages()]")
    pages = load_documents()
    total_pages = 0
    for pdf in pdfs:
        doc_pages = [p for p in pages if p["source"] == pdf.name]
        chars = sum(len(p["text"]) for p in doc_pages)
        total_pages += len(doc_pages)
        print(f"  - {pdf.name:<38} {len(doc_pages):>3} pages  {chars:>7} characters extracted")
    print(f"  TOTAL: {len(pdfs)} documents, {total_pages} pages")

    raw_example = next(p for p in pages if p["source"] == "carbarrayart_2022.pdf" and p["page"] == 3)
    cleaned = clean_pages(pages)
    clean_example = next(p for p in cleaned if p["source"] == raw_example["source"] and p["page"] == raw_example["page"])
    raw_chars = sum(len(p["text"]) for p in pages)
    clean_chars = sum(len(p["text"]) for p in cleaned)
    start = raw_example["text"].find("Tag information")
    print(f"\nRAW text after PyMuPDF extraction ({raw_example['source']}, p. {raw_example['page']}):")
    print(sample(raw_example["text"][start:], 520))
    start = clean_example["text"].find("Tag information")
    print(f"\nCLEANED text after preprocessing (same passage):")
    print(sample(clean_example["text"][start:], 520))
    print(f"\nCharacters before cleaning: {raw_chars}  after: {clean_chars}  ({raw_chars - clean_chars} removed:"
          " headers/footers, reference lists, line breaks)")

    # Step 3. Chunking & Metadata
    title("STEP 3  CHUNKING & METADATA   [src/chunking.py : chunk_pages()]")
    chunks = chunk_pages(cleaned)
    sizes = [len(c["text"]) for c in chunks]
    print(f"RecursiveCharacterTextSplitter: chunk_size = {CHUNK_SIZE} characters, chunk_overlap = {CHUNK_OVERLAP} characters")
    print(f"Total chunks: {len(chunks)}  (min {min(sizes)}, mean {sum(sizes) / len(sizes):.0f}, max {max(sizes)} characters)")
    for c in (chunks[5], chunks[len(chunks) // 2]):
        print(f"\nChunk id : {c['id']}\nMetadata : {c['metadata']}")
        print(sample(c["text"], 800))

    # Step 4. Embeddings
    title("STEP 4  EMBEDDINGS   [src/embeddings.py : embed_texts()]")
    print(f"Model: {EMBEDDING_MODEL}")
    vectors = embed_texts([c["text"] for c in chunks])
    print(f"Embedding matrix shape: {vectors.shape}  (L2 norm of first vector = {float((vectors[0] ** 2).sum() ** 0.5):.3f})")

    # Step 5. Indexing & Storage
    title("STEP 5  INDEXING & STORAGE   [src/vectorstore.py : index_chunks()]")
    collection = index_chunks(chunks, vectors, reset=True)
    print(f"Vector store   : Chroma PersistentClient, directory {CHROMA_DIR}")
    print(f"Collection     : '{collection.name}'")
    print(f"Vectors indexed: {collection.count()}")
    print(f"Dimension      : {vectors.shape[1]}")
    print(f"Index          : HNSW, distance = {collection.metadata.get('hnsw:space')}")
    print("\nIngestion finished (steps 1 to 5).")


if __name__ == "__main__":
    main()
