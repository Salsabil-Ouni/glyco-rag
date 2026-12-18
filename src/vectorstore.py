"""Step 5: indexing and storage in a persistent Chroma collection (cosine distance)."""
import chromadb
import numpy as np

from src.config import CHROMA_DIR, COLLECTION_NAME, DISTANCE_METRIC


def get_client() -> chromadb.PersistentClient:
    """Persistent Chroma client stored in chroma_db/."""
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection(reset: bool = False):
    """Return the collection, optionally deleting it first (clean re-ingestion).

    embedding_function=None: vectors are always computed by src/embeddings.py,
    so Chroma never downloads or uses its own default model.
    """
    client = get_client()
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": DISTANCE_METRIC},
        embedding_function=None,
    )


def index_chunks(chunks: list[dict], embeddings: np.ndarray, reset: bool = True):
    """Store chunk texts, metadata and their vectors. Returns the collection."""
    collection = get_collection(reset=reset)
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
        embeddings=embeddings.tolist(),
    )
    return collection
