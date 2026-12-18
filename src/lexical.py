"""Keyword (lexical) tools shared by step 6 (hybrid retrieval) and step 8 (citation check).

- tokenize(): lowercase words without stop words (English + French), light plural stripping.
- BM25Index: classic BM25 keyword ranking over all indexed chunks. It finds chunks that share
  rare exact terms with the question (e.g. "presets", "Ion transfer optics"), which the small
  multilingual embedding model tends to miss.
"""
import math
import re
from collections import Counter
from functools import lru_cache

STOP_WORDS = set("""
a an and are as at be been but by can could do does for from had has have how in into is it its
may of on or should such than that the their them then there these they this those to was were
what when where which while who why will with would each also not no other our we you your all
le la les un une des de du et ou en dans pour par sur au aux est sont que qui quel quelle quels
quelles comment ce cette ces il elle ils elles se sa son ses leur leurs ne pas plus avec l d s qu
""".split())

_WORD = re.compile(r"[a-z0-9À-ɏͰ-Ͽ]+")


def tokenize(text: str) -> list[str]:
    """Lowercase content words; a final 's' is dropped on words longer than 3 letters."""
    words = []
    for w in _WORD.findall(text.lower()):
        if len(w) < 2 or w in STOP_WORDS:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        words.append(w)
    return words


class BM25Index:
    """BM25 (k1 = 1.5, b = 0.75) over a fixed list of chunk texts."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.docs), 1)
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
            for w in terms:
                tf = doc.get(w)
                if tf:
                    s += self.idf[w] * tf * (self.k1 + 1) / (tf + norm)
            out.append(s)
        return out


@lru_cache(maxsize=1)
def get_bm25_corpus() -> tuple[list[str], list[str], list[dict], BM25Index]:
    """Build the BM25 index once from the chunks stored in Chroma: (ids, texts, metadatas, index).
    Restart the app after re-running ingest.py so the index is rebuilt."""
    from src.vectorstore import get_collection
    data = get_collection().get(include=["documents", "metadatas"])
    return data["ids"], data["documents"], data["metadatas"], BM25Index(data["documents"])


def coverage(sentence_tokens: set[str], passage_tokens: set[str], idf: dict[str, float] | None = None) -> float:
    """Share of the sentence's content words that appear in the passage (0 to 1).
    With idf, each word counts by its rarity in the corpus, so rare terms weigh more than
    words found everywhere (such as "glycopost")."""
    if not sentence_tokens:
        return 0.0
    if idf is None:
        return len(sentence_tokens & passage_tokens) / len(sentence_tokens)
    default = max(idf.values(), default=1.0)
    weight = {w: idf.get(w, default) for w in sentence_tokens}
    return sum(weight[w] for w in sentence_tokens & passage_tokens) / sum(weight.values())
