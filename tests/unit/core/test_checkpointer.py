"""Unit tests for core/checkpointer.py — the pool and saver are mocked."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

import core.checkpointer as checkpointer_mod
from core.checkpointer import (
    dispose_checkpointer,
    get_checkpoint_config,
    get_checkpointer,
)


@pytest.fixture(autouse=True)
def _reset_singleton():
    checkpointer_mod._checkpointer = None
    checkpointer_mod._pool = None
    yield
    checkpointer_mod._checkpointer = None
    checkpointer_mod._pool = None


@pytest.fixture()
def mock_async_saver(monkeypatch):
    """Patch pool + AsyncPostgresSaver. setup/open/close are async."""
    pool = MagicMock(name="AsyncConnectionPool")
    pool.open = AsyncMock()
    pool.close = AsyncMock()
    pool_cls = MagicMock(name="AsyncConnectionPoolClass", return_value=pool)

    saver = MagicMock(name="AsyncPostgresSaver")
    saver.setup = AsyncMock()
    saver_cls = MagicMock(name="AsyncPostgresSaverClass", return_value=saver)

    monkeypatch.setattr(checkpointer_mod, "AsyncConnectionPool", pool_cls)
    monkeypatch.setattr(checkpointer_mod, "AsyncPostgresSaver", saver_cls)
    return pool_cls, pool, saver_cls, saver


def _settings(url: str, pool_size: int = 10) -> MagicMock:
    stub = MagicMock(name="Settings")
    stub.agent_db_url_sync = url
    stub.agent_db_pool_size = pool_size
    return stub


@pytest.mark.unit
def test_get_checkpoint_config():
    config = get_checkpoint_config("case-123")
    assert config == {"configurable": {"thread_id": "case-123"}}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_checkpointer_returns_singleton_and_runs_setup(
    mock_async_saver, monkeypatch
):
    pool_cls, pool, saver_cls, saver = mock_async_saver
    monkeypatch.setattr(
        checkpointer_mod,
        "get_settings",
        lambda: _settings("postgresql+psycopg2://u:p@db:5433/agent"),
    )

    first = await get_checkpointer()
    second = await get_checkpointer()

    assert first is saver
    assert second is first
    pool_cls.assert_called_once()
    pool.open.assert_awaited_once()
    saver_cls.assert_called_once_with(pool)
    saver.setup.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_checkpointer_normalizes_sqlalchemy_scheme(
    mock_async_saver, monkeypatch
):
    pool_cls, _pool, _saver_cls, _saver = mock_async_saver
    monkeypatch.setattr(
        checkpointer_mod,
        "get_settings",
        lambda: _settings(
            "postgresql+psycopg2://u:p@db-host:5433/agent_db", pool_size=4
        ),
    )

    await get_checkpointer()

    kwargs = pool_cls.call_args.kwargs
    assert kwargs["conninfo"] == "postgresql://u:p@db-host:5433/agent_db"
    assert kwargs["min_size"] == 1
    assert kwargs["max_size"] == 4
    assert kwargs["open"] is False
    assert kwargs["kwargs"]["autocommit"] is True
    assert kwargs["kwargs"]["prepare_threshold"] == 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_pool_size_floor_is_one(mock_async_saver, monkeypatch):
    pool_cls, _pool, _saver_cls, _saver = mock_async_saver
    monkeypatch.setattr(
        checkpointer_mod,
        "get_settings",
        lambda: _settings("postgresql://u:p@db:5433/agent", pool_size=0),
    )

    await get_checkpointer()

    assert pool_cls.call_args.kwargs["max_size"] == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_concurrent_first_call_opens_pool_once(mock_async_saver, monkeypatch):
    """The second waiter reuses the saver created by the holder of the lock."""
    pool_cls, pool, _saver_cls, saver = mock_async_saver
    monkeypatch.setattr(
        checkpointer_mod,
        "get_settings",
        lambda: _settings("postgresql://u:p@db:5433/agent"),
    )
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_open() -> None:
        started.set()
        await release.wait()

    pool.open.side_effect = slow_open

    first = asyncio.create_task(get_checkpointer())
    await started.wait()
    second = asyncio.create_task(get_checkpointer())
    await asyncio.sleep(0)
    release.set()

    got = await asyncio.gather(first, second)
    assert got[0] is saver
    assert got[1] is saver
    assert pool_cls.call_count == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_setup_failure_closes_pool_and_does_not_cache(
    mock_async_saver, monkeypatch
):
    pool_cls, pool, _saver_cls, saver = mock_async_saver
    monkeypatch.setattr(
        checkpointer_mod,
        "get_settings",
        lambda: _settings("postgresql://u:p@db:5433/agent"),
    )
    saver.setup.side_effect = RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        await get_checkpointer()

    pool.close.assert_awaited_once()
    assert checkpointer_mod._checkpointer is None
    assert checkpointer_mod._pool is None

    saver.setup.side_effect = None
    await get_checkpointer()
    assert pool_cls.call_count == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_dispose_checkpointer_resets_singleton(mock_async_saver, monkeypatch):
    pool_cls, pool, _saver_cls, _saver = mock_async_saver
    monkeypatch.setattr(
        checkpointer_mod,
        "get_settings",
        lambda: _settings("postgresql://u:p@db:5433/agent"),
    )
    await get_checkpointer()

    await dispose_checkpointer()

    pool.close.assert_awaited_once()
    assert checkpointer_mod._checkpointer is None
    assert checkpointer_mod._pool is None

    await get_checkpointer()
    assert pool_cls.call_count == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_dispose_checkpointer_without_init_is_noop():
    await dispose_checkpointer()
    assert checkpointer_mod._checkpointer is None
    assert checkpointer_mod._pool is None
