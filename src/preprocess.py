"""Step 2, second half (Preprocessing): cleaning of the extracted page text."""
import re
import unicodedata
from collections import Counter

# Characters that PDF extraction leaves behind and that hurt search and chunking.
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)
_HYPHENS = dict.fromkeys(map(ord, "‐‑‒−"), "-")


_ACUTE = {"a": "á", "e": "é", "i": "í", "ı": "í", "o": "ó", "u": "ú", "A": "Á", "E": "É", "I": "Í", "O": "Ó", "U": "Ú"}
_GLYCAN_RESIDUE = r"(Gal|Glc|Man|Fuc|Xyl|GlcNAc|GalNAc|ManNAc|GlcA|IdoA|Neu5Ac|Neu5Gc|NeuAc|NeuGc|Kdn)"


def normalize_unicode(text: str) -> str:
    """NFKC-normalize (ligatures such as 'ﬁ' -> 'fi', exotic spaces -> ' '),
    drop zero-width characters and soft hyphens, unify hyphen variants,
    and repair two PDF-specific glyph problems:
    - spacing accent before a letter ('Vizca´ıno' -> 'Vizcaíno'),
    - German sharp s used as beta in glycan names ('Galß' -> 'Galβ')."""
    text = re.sub(r"´([aeiouıAEIOU])", lambda m: _ACUTE[m.group(1)], text)
    text = text.replace("C⃝", "©")
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_INVISIBLE).translate(_HYPHENS)
    text = re.sub(_GLYCAN_RESIDUE + r"ß", r"\1β", text)
    return text.replace("\t", " ")


def dehyphenate(text: str) -> str:
    """Re-join words split across lines by a hyphen.

    - 'gly-\\ncomics'      -> 'glycomics'     (lowercase on both sides: word break)
    - 'NeuAcα-\\n3Galβ'    -> 'NeuAcα-3Galβ'  (digit after: glycan linkage / code, keep '-')
    - 'Glyco-\\nPOST'      -> 'GlycoPOST'     (joined form exists elsewhere in the text)
    - 'UniCarb-\\nDR'      -> 'UniCarb-DR'    (otherwise keep the hyphen, drop the break)
    - 'N-\\nand O-linked'  -> 'N- and O-linked'
    """
    flat = re.sub(r"\s+", " ", text)

    def fix(m: re.Match) -> str:
        left, right = m.group(1), m.group(2)
        if right in {"and", "or", "to", "et", "ou"}:
            return f"{left}- {right}"
        if right[0].isdigit():
            return f"{left}-{right}"
        if left[-1].islower() and right[0].islower():
            return left + right
        if re.search(rf"\b{re.escape(left + right)}\b", flat):
            return left + right
        return f"{left}-{right}"

    return re.sub(r"(\w+)-\n(\w+)", fix, text)


def _line_key(line: str) -> str:
    """Key used to detect repeated headers/footers: digits are masked so that
    'D1524 Nucleic Acids Research' and 'D1526 Nucleic Acids Research' match."""
    key = re.sub(r"\d+", "#", line.strip().lower())
    # Page numbers that sit before OR after the running title ('2 Mol Cell...' / 'Mol Cell... 3').
    return re.sub(r"^(d?#\s)+|(\sd?#)+$", "", key)


def find_repeated_lines(pages_text: list[str], edge_lines: int = 4, min_ratio: float = 0.5) -> set[str]:
    """Return the keys of lines that appear in the first/last `edge_lines` lines
    of at least `min_ratio` of the pages of one document (running headers/footers)."""
    if len(pages_text) < 3:
        return set()
    counts = Counter()
    for text in pages_text:
        lines = [l for l in text.splitlines() if l.strip()]
        edges = {_line_key(l) for l in lines[:edge_lines] + lines[-edge_lines:]}
        counts.update(edges)
    threshold = max(2, int(len(pages_text) * min_ratio))
    return {key for key, n in counts.items() if n >= threshold and len(key) > 1}


def clean_text(text: str, repeated_keys: set[str] | None = None) -> str:
    """Clean one page of text.

    1. Unicode normalization (ligatures, invisible chars, hyphen variants).
    2. Remove repeated headers/footers and bare page numbers.
    3. Re-join words split by end-of-line hyphenation (see dehyphenate).
    4. Merge hard line breaks inside paragraphs into spaces.
    5. Collapse repeated whitespace.
    """
    repeated_keys = repeated_keys or set()
    text = normalize_unicode(text)

    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            kept.append("")
            continue
        if _line_key(stripped) in repeated_keys:
            continue
        if re.fullmatch(r"[\dD]{1,6}", stripped):  # bare page numbers like '553' or 'D1524'
            continue
        kept.append(stripped)
    text = "\n".join(kept)

    # Words split by a hyphen at the end of a line.
    text = dehyphenate(text)
    # Paragraph breaks (blank lines) are kept, single line breaks become spaces.
    paragraphs = re.split(r"\n\s*\n", text)
    text = "\n\n".join(re.sub(r"\s+", " ", para).strip() for para in paragraphs if para.strip())
    return text.strip()


REFERENCES_HEADING = re.compile(r"^\s*(references|bibliography|références)\s*$", re.IGNORECASE | re.MULTILINE)


def drop_references(doc_pages: list[dict]) -> list[dict]:
    """Remove the bibliography: everything after a 'References' heading line, to the end of the document.
    Reference lists are dense with author names and titles and pollute retrieval."""
    out, cut = [], False
    for p in doc_pages:
        if cut:
            out.append({**p, "text": ""})
            continue
        m = REFERENCES_HEADING.search(p["text"])
        if m:
            cut = True
            out.append({**p, "text": p["text"][:m.start()]})
        else:
            out.append(p)
    return out


def clean_pages(pages: list[dict], remove_references: bool = True) -> list[dict]:
    """Apply clean_text to every page record, detecting headers/footers per document.
    Pages are kept even if empty after cleaning (e.g. pure reference pages), so page numbers stay true."""
    by_source: dict[str, list[dict]] = {}
    for p in pages:
        by_source.setdefault(p["source"], []).append(p)

    cleaned = []
    for source, doc_pages in by_source.items():
        if remove_references:
            doc_pages = drop_references(doc_pages)
        normalized = [normalize_unicode(p["text"]) for p in doc_pages]
        repeated = find_repeated_lines(normalized)
        for p in doc_pages:
            cleaned.append({**p, "text": clean_text(p["text"], repeated)})
    return cleaned
