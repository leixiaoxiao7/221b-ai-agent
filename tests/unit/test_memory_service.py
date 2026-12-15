"""Unit tests for memory store/search. No Agent PostgreSQL."""

import re
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from models.memory import Memory
from services.embedding_service import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    embed,
    reset_embedder,
    set_embedder,
)
from services.memory_service import (
    ALLOWED_SCOPE_TYPES,
    DECAY_SQL,
    PRUNE_SQL,
    SEARCH_SQL,
    TOUCH_SQL,
    MemoryService,
)

_MEMORY_ID = re.compile(r"^mem_[0-9a-f]{12}$")


@pytest.fixture(autouse=True)
def _reset_embedder():
    reset_embedder()
    yield
    reset_embedder()


def _make_db() -> MagicMock:
    db = MagicMock(name="AsyncSession")
    db.add = MagicMock(name="add")
    db.flush = AsyncMock(name="flush")
    db.commit = AsyncMock(name="commit")
    db.execute = AsyncMock(name="execute")
    return db


def _write_result(rowcount: int) -> MagicMock:
    result = MagicMock(name="CursorResult")
    result.rowcount = rowcount
    return result


def _mappings(rows) -> MagicMock:
    result = MagicMock(name="Result")
    result.mappings.return_value.all.return_value = rows
    return result


def _vector(seed: float = 0.25) -> list[float]:
    values = [0.0] * EMBEDDING_DIM
    values[0] = seed
    return values


def _patch_openai(monkeypatch, *, vector=None, error=None, captured=None, api_key="test-key"):
    class _Embeddings:
        async def create(self, **kwargs):
            if captured is not None:
                captured.update(kwargs)
            if error is not None:
                raise error
            return SimpleNamespace(data=[SimpleNamespace(embedding=vector)])

    class _Client:
        def __init__(self, *, api_key):
            if captured is not None:
                captured["api_key"] = api_key
            self.embeddings = _Embeddings()

        async def close(self):
            return None

    monkeypatch.setattr("openai.AsyncOpenAI", _Client)
    monkeypatch.setattr(
        "services.embedding_service.get_settings",
        lambda: SimpleNamespace(openai_api_key=api_key),
    )


@pytest.mark.unit
def test_memory_model_maps_metadata_and_embedding_dim():
    column = Memory.__mapper__.attrs["meta"].columns[0]
    assert column.name == "metadata"
    assert Memory.__tablename__ == "mem0_memory"
    assert Memory.__table__.c.embedding.type.dim == 1536


@pytest.mark.unit
def test_embedding_constants_match_mem0_column():
    assert EMBEDDING_DIM == 1536
    assert EMBEDDING_MODEL == "text-embedding-3-small"
    assert set(ALLOWED_SCOPE_TYPES) == {"case", "user", "global"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_embed_override_skips_settings(monkeypatch):
    async def _fake(text: str) -> list[float]:
        assert text == "hello"
        return _vector(0.4)

    def _settings():
        raise AssertionError("settings")

    set_embedder(_fake)
    monkeypatch.setattr("services.embedding_service.get_settings", _settings)
    vector = await embed("hello")
    assert len(vector) == 1536
    assert vector[0] == 0.4


@pytest.mark.unit
@pytest.mark.asyncio
async def test_embed_override_rejects_wrong_length_and_zero_vector():
    async def _short(_text: str) -> list[float]:
        return [0.2, 0.3, 0.4]

    set_embedder(_short)
    with pytest.raises(ValueError, match="1536"):
        await embed("hello")

    async def _zero(_text: str) -> list[float]:
        return [0.0] * EMBEDDING_DIM

    set_embedder(_zero)
    with pytest.raises(RuntimeError, match="zero"):
        await embed("hello")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_embed_missing_key_does_not_construct_client(monkeypatch):
    def _client(*_args, **_kwargs):
        raise AssertionError("OpenAI client constructed")

    monkeypatch.setattr("openai.AsyncOpenAI", _client)
    monkeypatch.setattr(
        "services.embedding_service.get_settings",
        lambda: SimpleNamespace(openai_api_key=None),
    )
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        await embed("hello")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_embed_openai_error_is_raised(monkeypatch):
    _patch_openai(monkeypatch, error=RuntimeError("rate limit"))
    with pytest.raises(RuntimeError, match="rate limit"):
        await embed("hello")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_embed_openai_uses_model_key_and_dimensions(monkeypatch):
    captured: dict = {}
    _patch_openai(monkeypatch, vector=_vector(0.7), captured=captured, api_key="test-key")
    vector = await embed("case-1")
    assert vector[0] == 0.7
    assert len(vector) == 1536
    assert captured["model"] == "text-embedding-3-small"
    assert captured["dimensions"] == 1536
    assert captured["input"] == "case-1"
    assert captured["api_key"] == "test-key"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_reset_embedder_returns_to_openai(monkeypatch):
    async def _fake(_text: str) -> list[float]:
        return _vector(0.3)

    set_embedder(_fake)
    assert (await embed("a"))[0] == 0.3
    reset_embedder()
    _patch_openai(monkeypatch, vector=_vector(0.8))
    assert (await embed("a"))[0] == 0.8


@pytest.mark.unit
@pytest.mark.asyncio
async def test_store_flushes_embedding_without_commit():
    async def _fake(_text: str) -> list[float]:
        return _vector(0.42)

    set_embedder(_fake)
    db = _make_db()
    service = MemoryService(db)

    first = await service.store(
        "transferred offshore",
        "case",
        "case-1",
        0.8,
        "hypothesis",
        {"src": "t"},
    )
    second = await service.store("another", "user", "analyst_david")

    assert _MEMORY_ID.match(first)
    assert _MEMORY_ID.match(second)
    assert first != second
    row = db.add.call_args_list[0].args[0]
    assert isinstance(row, Memory)
    assert row.memory_id == first
    assert row.memory_fact == "transferred offshore"
    assert row.scope_type == "case"
    assert row.scope_id == "case-1"
    assert row.importance_score == 0.8
    assert row.memory_type == "hypothesis"
    assert row.meta == {"src": "t"}
    assert len(row.embedding) == 1536
    assert row.embedding[0] == 0.42
    assert db.flush.await_count == 2
    db.commit.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_store_rejects_analyst_and_blank_fact_before_embed():
    async def _fake(_text: str) -> list[float]:
        raise AssertionError("embed")

    set_embedder(_fake)
    db = _make_db()
    service = MemoryService(db)

    with pytest.raises(ValueError, match="scope_type"):
        await service.store("fact", "analyst", "someone")
    with pytest.raises(ValueError, match="fact"):
        await service.store("   ", "global", "g1")

    db.add.assert_not_called()
    db.flush.assert_not_awaited()
    db.commit.assert_not_awaited()


@pytest.mark.unit
def test_search_sql_has_cosine_expiry_threshold_and_rank():
    sql = SEARCH_SQL.text
    assert "1 - (embedding <=> CAST(:q AS vector)) AS similarity" in sql
    assert "expires_at IS NULL OR expires_at > NOW()" in sql
    assert ">= :min_similarity" in sql
    assert "(1 - (embedding <=> CAST(:q AS vector))) * importance_score DESC" in sql
    assert "created_at DESC" in sql
    decay = DECAY_SQL.text
    assert "importance_score * decay_rate" in decay
    assert "INTERVAL '30 days'" in decay
    assert "importance_score > 0.1" in decay
    prune = PRUNE_SQL.text
    assert "access_count = 0" in prune
    assert "INTERVAL '90 days'" in prune
    assert ":min_importance" in prune
    assert "access_count = access_count + 1" in TOUCH_SQL.text
    assert "last_accessed_at = NOW()" in TOUCH_SQL.text


@pytest.mark.unit
@pytest.mark.asyncio
async def test_search_filters_similarity_omits_vector_and_touches_hits():
    async def _fake(_text: str) -> list[float]:
        return _vector(0.5)

    set_embedder(_fake)
    created = datetime(2024, 6, 1, tzinfo=UTC)
    rows = [
        {
            "memory_id": "mem_keep_high",
            "scope_type": "case",
            "scope_id": "case-1",
            "memory_fact": "high",
            "memory_type": "fact",
            "importance_score": 0.9,
            "metadata": {"k": 1},
            "created_at": created,
            "access_count": 2,
            "similarity": 0.95,
            "embedding": _vector(0.9),
        },
        {
            "memory_id": "mem_drop",
            "scope_type": "case",
            "scope_id": "case-1",
            "memory_fact": "low",
            "memory_type": "fact",
            "importance_score": 1.0,
            "metadata": {},
            "created_at": created,
            "access_count": 0,
            "similarity": 0.699,
            "embedding": _vector(0.1),
        },
        {
            "memory_id": "mem_keep_edge",
            "scope_type": "case",
            "scope_id": "case-1",
            "memory_fact": "edge",
            "memory_type": "fact",
            "importance_score": 0.4,
            "metadata": None,
            "created_at": created,
            "access_count": 0,
            "similarity": 0.7,
        },
    ]
    db = _make_db()
    db.execute.side_effect = [_mappings(rows), _write_result(1), _write_result(1)]
    service = MemoryService(db)

    found = await service.search("query text", "case", "case-1", limit=4, min_similarity=0.7)

    assert [item["memory_id"] for item in found] == ["mem_keep_high", "mem_keep_edge"]
    assert "embedding" not in found[0]
    assert set(found[0]) == {
        "memory_id",
        "scope_type",
        "scope_id",
        "memory_fact",
        "memory_type",
        "importance_score",
        "metadata",
        "created_at",
        "access_count",
        "similarity",
    }
    assert found[0]["created_at"] == created.isoformat()
    assert found[0]["metadata"] == {"k": 1}
    assert found[0]["access_count"] == 2
    assert found[1]["metadata"] == {}
    select_call = db.execute.await_args_list[0]
    assert select_call.args[0] is SEARCH_SQL
    params = select_call.args[1]
    assert params["scope_type"] == "case"
    assert params["scope_id"] == "case-1"
    assert params["min_similarity"] == 0.7
    assert params["limit"] == 4
    assert params["q"].count(",") == EMBEDDING_DIM - 1
    touched = [call.args[1]["memory_id"] for call in db.execute.await_args_list[1:]]
    assert touched == ["mem_keep_high", "mem_keep_edge"]
    assert db.execute.await_args_list[1].args[0] is TOUCH_SQL
    db.flush.assert_awaited_once()
    db.commit.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_search_skips_touch_when_nothing_matches():
    async def _fake(_text: str) -> list[float]:
        return _vector(0.5)

    set_embedder(_fake)
    db = _make_db()
    db.execute.return_value = _mappings(
        [
            {
                "memory_id": "mem_drop",
                "scope_type": "user",
                "scope_id": "u1",
                "memory_fact": "nope",
                "memory_type": "fact",
                "importance_score": 0.2,
                "metadata": {},
                "created_at": "2024-01-01T00:00:00+00:00",
                "access_count": 0,
                "similarity": 0.1,
            }
        ]
    )
    service = MemoryService(db)

    assert await service.search("q", "user", "u1") == []
    db.execute.assert_awaited_once()
    db.flush.assert_not_awaited()
    db.commit.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_search_rejects_analyst_before_embed():
    async def _fake(_text: str) -> list[float]:
        raise AssertionError("embed")

    set_embedder(_fake)
    db = _make_db()
    service = MemoryService(db)

    with pytest.raises(ValueError, match="scope_type"):
        await service.search("q", "analyst", "someone")
    with pytest.raises(ValueError, match="query"):
        await service.search("  ", "case", "case-1")

    db.execute.assert_not_awaited()
    db.commit.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_apply_decay_flushes_without_commit():
    db = _make_db()
    db.execute.return_value = _write_result(3)
    updated = await MemoryService(db).apply_decay()
    assert updated == 3
    assert db.execute.await_args.args[0] is DECAY_SQL
    db.flush.assert_awaited_once()
    db.commit.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_prune_low_importance_flushes_without_commit():
    db = _make_db()
    db.execute.return_value = _write_result(2)
    service = MemoryService(db)

    deleted = await service.prune_low_importance()
    assert deleted == 2
    assert db.execute.await_args.args[0] is PRUNE_SQL
    assert db.execute.await_args.args[1] == {"min_importance": 0.1}

    await service.prune_low_importance(0.25)
    assert db.execute.await_args.args[1] == {"min_importance": 0.25}
    db.commit.assert_not_awaited()
