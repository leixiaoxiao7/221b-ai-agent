"""Unit tests for services/session_service.py with a mocked AsyncSession."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest

from models.session import Session
from services.session_service import SessionService


def _make_db() -> MagicMock:
    """AsyncSession-shaped mock: add is sync; flush/refresh/execute are async."""
    db = MagicMock(name="AsyncSession")
    db.add = MagicMock(name="add")
    db.flush = AsyncMock(name="flush")
    db.refresh = AsyncMock(name="refresh")
    db.execute = AsyncMock(name="execute")
    return db


def _session(**overrides) -> Session:
    values = {
        "session_id": str(uuid4()),
        "user_id": "u1",
        "case_id": "c1",
        "thread_id": "c1",
        "meta": {},
    }
    values.update(overrides)
    return Session(**values)


def _select_result(value) -> MagicMock:
    """Sync SQLAlchemy Result mock for scalar_one_or_none() queries."""
    result = MagicMock(name="Result")
    result.scalar_one_or_none.return_value = value
    return result


def _list_result(rows) -> MagicMock:
    """Sync SQLAlchemy Result mock for scalars().all() queries."""
    result = MagicMock(name="Result")
    result.scalars.return_value.all.return_value = rows
    return result


def _write_result(rowcount: int) -> MagicMock:
    """Sync CursorResult mock for update/delete (rowcount is an attribute)."""
    result = MagicMock(name="CursorResult")
    result.rowcount = rowcount
    return result


@pytest.mark.unit
def test_session_model_maps_metadata_column_to_meta_attribute():
    """`metadata` is reserved in Declarative; ORM attribute must be `meta`."""
    column = Session.__mapper__.attrs["meta"].columns[0]
    assert column.name == "metadata"
    assert Session.__table__.name == "sessions"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_session_generates_uuid_and_thread_contract():
    db = _make_db()
    service = SessionService(db)

    session = await service.create_session(user_id="u1", case_id="case-abc")

    UUID(session.session_id)  # raises unless a valid UUID
    assert session.thread_id == session.case_id == "case-abc"
    assert session.session_id != session.thread_id
    assert session.meta == {}
    assert session.expires_at is None
    db.add.assert_called_once_with(session)
    db.flush.assert_awaited_once()
    db.refresh.assert_awaited_once_with(session)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_session_computes_timezone_aware_expiry():
    db = _make_db()
    service = SessionService(db)
    before = datetime.now(timezone.utc)

    session = await service.create_session(
        user_id="u1",
        case_id="c1",
        metadata={"graph_name": "QuickQueryGraph"},
        expires_in_seconds=3600,
    )

    assert session.meta == {"graph_name": "QuickQueryGraph"}
    assert session.expires_at.tzinfo is not None
    assert before + timedelta(seconds=3600) <= session.expires_at
    assert session.expires_at <= datetime.now(timezone.utc) + timedelta(seconds=3600)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_session_filters_expired_in_query():
    db = _make_db()
    expected = _session(session_id="s1")
    db.execute.return_value = _select_result(expected)
    service = SessionService(db)

    result = await service.get_session("s1")

    assert result is expected
    where = str(db.execute.await_args.args[0].whereclause)
    assert "expires_at" in where  # expired rows are filtered by the WHERE clause


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_session_returns_none_when_missing():
    db = _make_db()
    db.execute.return_value = _select_result(None)
    service = SessionService(db)
    assert await service.get_session("nope") is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_sessions_by_case_filters_expired_by_default():
    db = _make_db()
    db.execute.return_value = _list_result([])
    service = SessionService(db)

    assert await service.list_sessions_by_case("c9") == []
    where = str(db.execute.await_args.args[0].whereclause)
    assert "case_id" in where
    assert "expires_at" in where


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_sessions_by_case_include_expired_skips_filter():
    db = _make_db()
    db.execute.return_value = _list_result([])
    service = SessionService(db)

    assert await service.list_sessions_by_case("c9", include_expired=True) == []
    where = str(db.execute.await_args.args[0].whereclause)
    assert "case_id" in where
    assert "expires_at" not in where


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_metadata_merges_by_default():
    db = _make_db()
    existing = _session(session_id="s1", meta={"a": 1})
    db.execute.return_value = _select_result(existing)
    service = SessionService(db)

    updated = await service.update_metadata("s1", {"b": 2})

    assert updated.meta == {"a": 1, "b": 2}
    assert updated.updated_at.tzinfo is not None
    db.flush.assert_awaited_once()
    db.refresh.assert_awaited_once_with(existing)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_metadata_overwrites_when_merge_false():
    db = _make_db()
    existing = _session(session_id="s1", meta={"a": 1})
    db.execute.return_value = _select_result(existing)
    service = SessionService(db)

    updated = await service.update_metadata("s1", {"b": 2}, merge=False)

    assert updated.meta == {"b": 2}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_metadata_returns_none_when_missing():
    db = _make_db()
    db.execute.return_value = _select_result(None)
    service = SessionService(db)

    assert await service.update_metadata("nope", {"b": 2}) is None
    db.flush.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_delete_session_soft_deletes_and_returns_true():
    db = _make_db()
    db.execute.return_value = _write_result(1)
    service = SessionService(db)

    assert await service.delete_session("s1") is True
    sql = str(db.execute.await_args.args[0].compile())
    assert "expires_at" in sql  # soft delete stamps expires_at


@pytest.mark.unit
@pytest.mark.asyncio
async def test_delete_session_returns_false_when_missing():
    db = _make_db()
    db.execute.return_value = _write_result(0)
    service = SessionService(db)
    assert await service.delete_session("nope") is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cleanup_expired_sessions_returns_rowcount():
    db = _make_db()
    db.execute.return_value = _write_result(3)
    service = SessionService(db)

    assert await service.cleanup_expired_sessions() == 3
    sql = str(db.execute.await_args.args[0].compile())
    assert "expires_at" in sql
