"""Step 1 (Loading) and step 2, first half (Parsing): read the PDF files and extract per-page text."""
from pathlib import Path

import pymupdf

from src.config import DATA_DIR


def list_pdfs(data_dir: Path = DATA_DIR) -> list[Path]:
    """Step 1 (loading): return the PDF files found in data_dir, sorted by name."""
    return sorted(Path(data_dir).glob("*.pdf"))


def load_pdf(pdf_path: Path) -> list[dict]:
    """Step 2 (parsing): extract the text of every page of one PDF.

    Returns one dict per page: {"source": file name, "page": 1-based page number, "text": raw text}.
    """
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            # Default reading order (content stream) is kept on purpose:
            # sort=True would interleave the two columns of journal layouts.
            text = page.get_text("text")
            pages.append({"source": Path(pdf_path).name, "page": page_number, "text": text})
    return pages


def load_documents(data_dir: Path = DATA_DIR) -> list[dict]:
    """Load and parse every PDF in data_dir into a flat list of page records."""
    pages = []
    for pdf_path in list_pdfs(data_dir):
        pages.extend(load_pdf(pdf_path))
    return pages
