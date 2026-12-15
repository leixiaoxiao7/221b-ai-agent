"""HTTP contract for /memory/* without Agent PostgreSQL or OpenAI."""

import pytest

from config.settings import clear_settings_cache
from services.embedding_service import reset_embedder, set_embedder


@pytest.fixture(autouse=True)
def _block_openai():
    async def _embed(_text: str) -> list[float]:
        raise AssertionError("OpenAI embed called")

    set_embedder(_embed)
    yield
    reset_embedder()


@pytest.fixture
def memory_enabled(monkeypatch):
    monkeypatch.setenv("ENABLE_MEMORY", "true")
    clear_settings_cache()
    yield
    clear_settings_cache()


@pytest.fixture
def memory_disabled(monkeypatch):
    monkeypatch.setenv("ENABLE_MEMORY", "false")
    clear_settings_cache()
    yield
    clear_settings_cache()


class _Session:
    async def __aenter__(self):
        return object()

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _BoomSession:
    async def __aenter__(self):
        raise ConnectionError("db down")

    async def __aexit__(self, exc_type, exc, tb):
        return False


def _install_service(monkeypatch, **methods):
    class _Service:
        def __init__(self, db):
            self.db = db

    for name, fn in methods.items():
        setattr(_Service, name, fn)

    monkeypatch.setattr("api.memory.MemoryService", _Service)
    monkeypatch.setattr("api.memory.get_db_session", lambda: _Session())


@pytest.mark.unit
@pytest.mark.parametrize(
    "path,payload",
    [
        ("/memory/store", {"fact": "f", "scope_type": "case", "scope_id": "c"}),
        ("/memory/search", {"query": "q", "scope_type": "user", "scope_id": "u"}),
        ("/memory/decay", None),
        ("/memory/prune", None),
    ],
)
def test_memory_disabled_is_503(client, memory_disabled, monkeypatch, path, payload):
    def _db():
        raise AssertionError("db opened")

    monkeypatch.setattr("api.memory.get_db_session", _db)
    if payload is None:
        response = client.post(path)
    else:
        response = client.post(path, json=payload)
    assert response.status_code == 503
    assert response.json()["detail"] == "memory disabled"


@pytest.mark.unit
@pytest.mark.parametrize(
    "path,payload",
    [
        ("/memory/store", {"scope_type": "case", "scope_id": "c"}),
        ("/memory/store", {"fact": "f", "scope_id": "c"}),
        ("/memory/store", {"fact": "f", "scope_type": "case"}),
        ("/memory/store", {"fact": "", "scope_type": "case", "scope_id": "c"}),
        ("/memory/store", {"fact": "f", "scope_type": "analyst", "scope_id": "a"}),
        ("/memory/search", {"scope_type": "case", "scope_id": "c"}),
        ("/memory/search", {"query": "q", "scope_id": "c"}),
        ("/memory/search", {"query": "q", "scope_type": "global"}),
        ("/memory/search", {"query": "", "scope_type": "case", "scope_id": "c"}),
        ("/memory/search", {"query": "q", "scope_type": "analyst", "scope_id": "a"}),
    ],
)
def test_memory_missing_fact_scope_or_query_is_422(client, path, payload):
    response = client.post(path, json=payload)
    assert response.status_code == 422


@pytest.mark.unit
def test_store_uses_service(client, memory_enabled, monkeypatch):
    seen = {}

    async def store(self, fact, scope_type, scope_id, importance_score=0.5, memory_type="fact", metadata=None):
        seen["args"] = (fact, scope_type, scope_id, importance_score, memory_type, metadata)
        return "mem_abc123def456"

    _install_service(monkeypatch, store=store)
    response = client.post(
        "/memory/store",
        json={
            "fact": "transferred",
            "scope_type": "case",
            "scope_id": "case-1",
            "importance_score": 0.8,
            "memory_type": "fact",
            "metadata": {"src": "unit"},
        },
    )
    assert response.status_code == 200, response.text
    assert response.json() == {"memory_id": "mem_abc123def456"}
    assert seen["args"] == (
        "transferred",
        "case",
        "case-1",
        0.8,
        "fact",
        {"src": "unit"},
    )


@pytest.mark.unit
def test_search_uses_service(client, memory_enabled, monkeypatch):
    async def search(self, query, scope_type, scope_id, limit=10, min_similarity=0.7):
        assert query == "case-1"
        assert scope_type == "user"
        assert scope_id == "analyst_david"
        assert limit == 3
        assert min_similarity == 0.8
        return [{"memory_id": "mem_1", "memory_fact": "note", "similarity": 0.91}]

    _install_service(monkeypatch, search=search)
    response = client.post(
        "/memory/search",
        json={
            "query": "case-1",
            "scope_type": "user",
            "scope_id": "analyst_david",
            "limit": 3,
            "min_similarity": 0.8,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 1
    assert body["memories"][0]["memory_id"] == "mem_1"
    assert "embedding" not in body["memories"][0]


@pytest.mark.unit
def test_store_embedding_failure_is_503_with_type(client, memory_enabled, monkeypatch):
    async def store(self, *_args, **_kwargs):
        raise RuntimeError("openai down")

    _install_service(monkeypatch, store=store)
    response = client.post(
        "/memory/store",
        json={"fact": "f", "scope_type": "global", "scope_id": "g"},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "RuntimeError: openai down"


@pytest.mark.unit
def test_search_db_failure_is_503_with_type(client, memory_enabled, monkeypatch):
    monkeypatch.setattr("api.memory.get_db_session", lambda: _BoomSession())
    response = client.post(
        "/memory/search",
        json={"query": "q", "scope_type": "case", "scope_id": "c"},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "ConnectionError: db down"


@pytest.mark.unit
def test_decay_and_prune_use_service(client, memory_enabled, monkeypatch):
    async def apply_decay(self):
        return 4

    async def prune_low_importance(self, min_importance=0.1):
        assert min_importance == 0.2
        return 1

    _install_service(
        monkeypatch,
        apply_decay=apply_decay,
        prune_low_importance=prune_low_importance,
    )
    decay = client.post("/memory/decay")
    prune = client.post("/memory/prune", params={"min_importance": 0.2})
    assert decay.status_code == 200, decay.text
    assert decay.json() == {"updated": 4}
    assert prune.status_code == 200, prune.text
    assert prune.json() == {"deleted": 1}
