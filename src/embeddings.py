"""Step 4: embeddings with a multilingual sentence-transformers model (384 dimensions)."""
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MAX_SEQ_LENGTH, EMBEDDING_MODEL, NORMALIZE_EMBEDDINGS


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load the model once and keep it in memory (input limit raised to 256 tokens)."""
    model = SentenceTransformer(EMBEDDING_MODEL)
    model.max_seq_length = EMBEDDING_MAX_SEQ_LENGTH
    return model


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Embed a list of texts into L2-normalized vectors, shape (n, 384)."""
    model = get_embedding_model()
    return model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
        show_progress_bar=False,
        convert_to_numpy=True,
    )


def embed_query(question: str) -> np.ndarray:
    """Embed one question with the same model and normalization, shape (384,)."""
    return embed_texts([question])[0]
