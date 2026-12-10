"""Embedding batching + rate-limit retries, with a fake client (no API calls)."""
import numpy as np
import pytest

import config
import embeddings


class FakeClient:
    def __init__(self, fail_times=0, error="429 RESOURCE_EXHAUSTED. Please retry in 9.06s."):
        self.fail_times = fail_times
        self.error = error
        self.calls = []

    def embed_documents(self, texts, task_type=None, output_dimensionality=None):
        self.calls.append(list(texts))
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError(self.error)
        return [[1.0, 0.0, 0.0] for _ in texts]


@pytest.fixture
def sleeps(monkeypatch):
    recorded = []
    monkeypatch.setattr(embeddings.time, "sleep", recorded.append)
    return recorded


def _use(monkeypatch, client):
    monkeypatch.setattr(embeddings, "_client", lambda: client)


def test_batches_respect_batch_size(monkeypatch, sleeps):
    monkeypatch.setattr(config, "EMBED_BATCH_SIZE", 2)
    client = FakeClient()
    _use(monkeypatch, client)
    vecs = embeddings.embed_documents(["a", "b", "c", "d", "e"])
    assert [len(c) for c in client.calls] == [2, 2, 1]
    assert len(vecs) == 5
    assert np.isclose(np.linalg.norm(vecs[0]), 1.0)
    assert sleeps == []


def test_rate_limit_waits_as_google_asks_then_retries(monkeypatch, sleeps):
    client = FakeClient(fail_times=2)
    _use(monkeypatch, client)
    vecs = embeddings.embed_documents(["a", "b"])
    assert len(vecs) == 2
    assert len(client.calls) == 3          # 2 failures + 1 success
    assert sleeps == [pytest.approx(10.06), pytest.approx(10.06)]  # "retry in 9.06s" + 1s margin


def test_gives_up_after_max_retries(monkeypatch, sleeps):
    monkeypatch.setattr(config, "EMBED_MAX_RETRIES", 2)
    _use(monkeypatch, FakeClient(fail_times=99))
    with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
        embeddings.embed_documents(["a"])
    assert len(sleeps) == 2


def test_other_errors_are_not_retried(monkeypatch, sleeps):
    _use(monkeypatch, FakeClient(fail_times=1, error="400 INVALID_ARGUMENT: bad input"))
    with pytest.raises(RuntimeError, match="INVALID_ARGUMENT"):
        embeddings.embed_documents(["a"])
    assert sleeps == []


def test_backoff_without_hint():
    assert embeddings._retry_delay(RuntimeError("429 RESOURCE_EXHAUSTED"), attempt=0) == 10.0
    assert embeddings._retry_delay(RuntimeError("429 RESOURCE_EXHAUSTED"), attempt=5) == 60.0
