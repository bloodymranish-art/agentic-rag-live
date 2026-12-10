"""
Gemini embeddings, shared by conversational memory (memory.py) and the
historical Chroma index (build_historical_index.py / agent.search_historical).

Using an API for embeddings keeps the Docker image small (no PyTorch) at the
cost of one API call per embed. Vectors are L2-normalised so a dot product
is cosine similarity.

Rate limits: the Gemini free tier allows ~100 embedded texts per minute (each
text in a batch counts). embed_documents therefore sends small batches and,
on a 429 RESOURCE_EXHAUSTED, waits as long as Google asks and retries.
"""
import logging
import re
import time
from functools import lru_cache

import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings

import config

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _client() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL)


def normalize(vec) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(arr)
    return arr / norm if norm else arr


def _is_rate_limited(err: Exception) -> bool:
    text = str(err)
    return "RESOURCE_EXHAUSTED" in text or " 429" in text or text.startswith("429")


def _retry_delay(err: Exception, attempt: int) -> float:
    """Seconds to wait: Google's own 'retry in Xs' hint if present, else backoff."""
    match = re.search(r"retry in ([0-9.]+)\s*s", str(err), flags=re.IGNORECASE)
    if match:
        return float(match.group(1)) + 1.0
    return min(60.0, 10.0 * (2 ** attempt))


def embed_query(text: str) -> np.ndarray:
    """Embed a search query (asymmetric retrieval: query side)."""
    vec = _client().embed_query(
        text, task_type="RETRIEVAL_QUERY", output_dimensionality=config.EMBEDDING_DIM
    )
    return normalize(vec)


def embed_documents(texts: list[str]) -> list[np.ndarray]:
    """Embed content to be stored and searched later (document side).

    Sends batches of config.EMBED_BATCH_SIZE and retries rate-limited batches
    up to config.EMBED_MAX_RETRIES times. Other errors are raised immediately.
    """
    if not texts:
        return []

    vectors: list[np.ndarray] = []
    batch_size = max(1, config.EMBED_BATCH_SIZE)
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        for attempt in range(config.EMBED_MAX_RETRIES + 1):
            try:
                raw = _client().embed_documents(
                    batch,
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=config.EMBEDDING_DIM,
                )
                break
            except Exception as e:
                if not _is_rate_limited(e) or attempt == config.EMBED_MAX_RETRIES:
                    raise
                delay = _retry_delay(e, attempt)
                log.warning("Embedding rate limit hit; waiting %.0fs (attempt %d)", delay, attempt + 1)
                print(f"  Rate limited by Gemini, waiting {delay:.0f}s...", flush=True)
                time.sleep(delay)
        vectors.extend(normalize(v) for v in raw)
    return vectors
