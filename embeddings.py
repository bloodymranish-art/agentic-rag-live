"""
Gemini embeddings, shared by conversational memory (memory.py) and the
historical Chroma index (build_historical_index.py / agent.search_historical).

Using an API for embeddings keeps the Docker image small (no PyTorch) at the
cost of one API call per embed. Vectors are L2-normalised so a dot product
is cosine similarity.
"""
from functools import lru_cache

import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings

import config


@lru_cache(maxsize=1)
def _client() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL)


def normalize(vec) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(arr)
    return arr / norm if norm else arr


def embed_query(text: str) -> np.ndarray:
    """Embed a search query (asymmetric retrieval: query side)."""
    vec = _client().embed_query(
        text, task_type="RETRIEVAL_QUERY", output_dimensionality=config.EMBEDDING_DIM
    )
    return normalize(vec)


def embed_documents(texts: list[str]) -> list[np.ndarray]:
    """Embed content to be stored and searched later (document side)."""
    if not texts:
        return []
    vecs = _client().embed_documents(
        texts, task_type="RETRIEVAL_DOCUMENT", output_dimensionality=config.EMBEDDING_DIM
    )
    return [normalize(v) for v in vecs]
