"""Memory with REDIS_URL=memory:// — the in-process store used on Streamlit
Community Cloud, which has no Redis server. Embeddings are faked (no API)."""
import hashlib

import numpy as np
import pytest

import config
import memory


def _fake_vec(text: str) -> np.ndarray:
    seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
    vec = np.random.default_rng(seed).standard_normal(config.EMBEDDING_DIM)
    return (vec / np.linalg.norm(vec)).astype(np.float32)


@pytest.fixture
def in_memory_store(monkeypatch):
    monkeypatch.setattr(config, "REDIS_URL", "memory://")
    monkeypatch.setattr(memory, "embed_documents", lambda texts: [_fake_vec(t) for t in texts])
    monkeypatch.setattr(memory, "embed_query", _fake_vec)
    memory._redis.cache_clear()
    yield
    memory._redis.cache_clear()


def test_remember_and_recall_without_a_redis_server(in_memory_store):
    memory.remember("Sprint review moved to Friday", importance=0.8)
    memory.remember("Invoice INV-42 was paid", memory_type="semantic")

    assert memory.get_stats() == {"episodic": 1, "semantic": 1}
    top = memory.recall("Sprint review moved to Friday", top_k=1)
    assert top[0]["content"] == "Sprint review moved to Friday"


def test_duplicates_are_skipped(in_memory_store):
    assert memory.remember("Deploy is on Monday") is not None
    assert memory.remember("Deploy is on Monday") is None
    assert memory.get_stats()["episodic"] == 1


def test_episodic_memories_expire(in_memory_store):
    key = memory.remember("Temporary note")
    assert 0 < memory._redis().ttl(key) <= config.EPISODIC_TTL_DAYS * 86400
