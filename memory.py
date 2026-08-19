"""
Tiered memory system backed by Redis.

Episodic memory: raw, timestamped facts from conversations.
Semantic memory: durable, distilled facts extracted from episodic memory.

The agent only ever READS memory via recall_memory().
Writing happens through remember() (episodic) and consolidate() (semantic),
which are called explicitly — not on every single turn — to avoid
storing every sentence ever said.
"""
import json
import time
import uuid
from datetime import datetime, timedelta

import redis
import numpy as np
from sentence_transformers import SentenceTransformer

REDIS_URL = "redis://localhost:6379"
SIMILARITY_THRESHOLD = 0.90  # cosine similarity above this = treat as duplicate
EPISODIC_TTL_DAYS = 14        # raw episodic entries expire after this many days

_embedder = SentenceTransformer("all-MiniLM-L6-v2")
_r = redis.from_url(REDIS_URL, decode_responses=True)


def _embed(text: str) -> np.ndarray:
    return _embedder.encode(text, normalize_embeddings=True)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def _is_duplicate(new_text: str, existing_keys: list[str]) -> bool:
    """Check the new memory against existing ones for near-duplicates."""
    if not existing_keys:
        return False
    new_vec = _embed(new_text)
    for key in existing_keys:
        raw = _r.get(key)
        if not raw:
            continue
        entry = json.loads(raw)
        existing_vec = np.array(entry["embedding"])
        if _cosine_sim(new_vec, existing_vec) > SIMILARITY_THRESHOLD:
            return True
    return False


def remember(content: str, memory_type: str = "episodic", importance: float = 0.5) -> str | None:
    """
    Save a new memory. Returns the memory's key, or None if it was a duplicate.
    memory_type: "episodic" or "semantic"
    importance: 0.0-1.0, used later for retrieval ranking and pruning decisions
    """
    prefix = f"memory:{memory_type}:"
    existing_keys = list(_r.scan_iter(match=f"{prefix}*"))

    if _is_duplicate(content, existing_keys):
        return None

    key = f"{prefix}{uuid.uuid4().hex[:12]}"
    embedding = _embed(content).tolist()
    entry = {
        "content": content,
        "embedding": embedding,
        "type": memory_type,
        "importance": importance,
        "created_at": datetime.utcnow().isoformat(),
    }

    _r.set(key, json.dumps(entry))
    if memory_type == "episodic":
        _r.expire(key, timedelta(days=EPISODIC_TTL_DAYS))

    return key


def recall(query: str, memory_type: str | None = None, top_k: int = 5) -> list[dict]:
    """
    Retrieve the top_k most relevant memories for a query.
    If memory_type is None, searches both episodic and semantic.
    Ranked by a blend of similarity, recency, and importance.
    """
    pattern = f"memory:{memory_type}:*" if memory_type else "memory:*"
    query_vec = _embed(query)

    scored = []
    now = time.time()
    for key in _r.scan_iter(match=pattern):
        raw = _r.get(key)
        if not raw:
            continue
        entry = json.loads(raw)
        sim = _cosine_sim(query_vec, np.array(entry["embedding"]))

        created_ts = datetime.fromisoformat(entry["created_at"]).timestamp()
        age_days = (now - created_ts) / 86400
        recency_score = 1 / (1 + age_days)  # decays smoothly with age

        score = (0.6 * sim) + (0.25 * recency_score) + (0.15 * entry["importance"])
        scored.append((score, entry))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [entry for _, entry in scored[:top_k]]


def consolidate(llm, lookback_hours: int = 24) -> list[str]:
    """
    Distill recent episodic memories into durable semantic facts.
    Meant to be run periodically (e.g., a nightly job), not on every turn.
    Uses the provided LLM to summarize patterns across raw episodic entries.
    """
    cutoff = datetime.utcnow() - timedelta(hours=lookback_hours)
    recent_episodic = []
    for key in _r.scan_iter(match="memory:episodic:*"):
        raw = _r.get(key)
        if not raw:
            continue
        entry = json.loads(raw)
        if datetime.fromisoformat(entry["created_at"]) >= cutoff:
            recent_episodic.append(entry["content"])

    if not recent_episodic:
        return []

    prompt = (
        "Below are raw notes from recent conversations. Extract only durable, "
        "generally-useful facts worth remembering long-term (preferences, "
        "recurring topics, important context). Ignore one-off trivia. "
        "Return each fact on its own line, no numbering, no extra commentary.\n\n"
        + "\n".join(f"- {c}" for c in recent_episodic)
    )

    response = llm.invoke(prompt)
    facts = [line.strip("- ").strip() for line in response.content.split("\n") if line.strip()]

    saved_keys = []
    for fact in facts:
        key = remember(fact, memory_type="semantic", importance=0.7)
        if key:
            saved_keys.append(key)

    return saved_keys


def get_stats() -> dict:
    """Quick counts, useful for debugging what's actually stored."""
    episodic_count = sum(1 for _ in _r.scan_iter(match="memory:episodic:*"))
    semantic_count = sum(1 for _ in _r.scan_iter(match="memory:semantic:*"))
    return {"episodic": episodic_count, "semantic": semantic_count}
