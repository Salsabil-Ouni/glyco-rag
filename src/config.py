"""Central configuration for the glycobiology RAG project.

Every tunable setting lives here. The Groq API key is NOT stored here:
it is read from the .env file (GROQ_API_KEY) with python-dotenv.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CHROMA_DIR = ROOT_DIR / "chroma_db"
SOURCES_CSV = DATA_DIR / "sources.csv"

load_dotenv(ROOT_DIR / ".env")

# ---------------------------------------------------------------- chunking
CHUNK_SIZE = 800          # characters
CHUNK_OVERLAP = 120       # characters

# ---------------------------------------------------------------- embeddings
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384
# The model truncates at 128 tokens by default, but an 800-character chunk is ~160 tokens
# (max ~310). 256 covers almost every chunk; the model supports up to 512 positions.
EMBEDDING_MAX_SEQ_LENGTH = 256
NORMALIZE_EMBEDDINGS = True

# ---------------------------------------------------------------- vector store
COLLECTION_NAME = "glycobiology"
DISTANCE_METRIC = "cosine"  # Chroma cosine distance = 1 - cosine similarity

# ---------------------------------------------------------------- retrieval
TOP_K = 4
# If the BEST retrieved chunk has a cosine distance above this value,
# the question is considered out of scope and the LLM is not called.
DISTANCE_THRESHOLD = 0.50

# ---------------------------------------------------------------- hybrid retrieval + re-ranking
# Stage 1 (hybrid): the dense search and a BM25 keyword search each propose
# CANDIDATES_PER_RETRIEVER chunks (union of about 10 to 12 chunks).
# Stage 2: a multilingual cross-encoder re-scores them and only the best TOP_K are kept.
# Measured: the X1 answer chunk is at dense rank 28 but BM25 rank 1. With dense search alone
# the re-ranker needed 30 candidates (1.55 s); with hybrid candidates it needs about 11 (0.6 s).
USE_HYBRID = True
CANDIDATES_PER_RETRIEVER = 6
RRF_K = 60               # Reciprocal Rank Fusion constant, used when the re-ranker is off
USE_RERANKER = True
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # ~55 ms per candidate on CPU
# Alternative, slightly better ranking but about 10 times slower on CPU:
# RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_MAX_LENGTH = 512

# ---------------------------------------------------------------- context expansion
# Each of the Top-k chunks also brings its neighbours (same document, chunk_index +/- window)
# into the prompt, so a sentence cut at a chunk boundary is still seen in full.
# 0 disables it. Retrieval, the threshold and the diagnostic view still use the Top-k only.
NEIGHBOR_WINDOW = 1

# ---------------------------------------------------------------- citation page check (step 8)
# After generation, each cited sentence is compared with the words of every context page.
CITATION_MIN_SUPPORT = 0.5   # a page must contain at least half of the sentence's content words
CITATION_MARGIN = 0.15       # a cited page within 0.15 of the best page's support is kept

# ---------------------------------------------------------------- generation
# llama-3.1-8b-instant was the first choice, but Groq has retired it (404 model_not_found
# in Dec 2026). gpt-oss-20b is the closest small, fast open model still served by Groq.
GROQ_MODEL = "openai/gpt-oss-20b"
TEMPERATURE = 0.0
MAX_TOKENS = 1500        # gpt-oss counts its (hidden) reasoning tokens in this budget
REASONING_EFFORT = "low" # only used for reasoning models (gpt-oss)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Fixed refusal sentence, used both by the threshold rule and by the LLM prompt.
REFUSAL_MESSAGE = (
    "Je ne trouve pas cette information dans les documents fournis. "
    "/ I cannot find this information in the provided documents."
)
