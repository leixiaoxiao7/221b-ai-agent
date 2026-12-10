"""Integration tests: SessionService against the real Agent PG (:5433).

Test rows use case_id prefix "m3-it-" and are hard-deleted after each test.
"""

from uuid import uuid4

import pytest
from sqlalchemy import text

from core.database import dispose_engine, get_db_session
from services.session_service import SessionService


@pytest.fixture(autouse=True)
def _require_services(agent_db_available):
    if not agent_db_available:
        pytest.skip("Agent DB not reachable on localhost:5433")


@pytest.fixture(autouse=True)
async def _cleanup_test_sessions():
    yield
    try:
        async with get_db_session() as db:
            await db.execute(
                text("DELETE FROM sessions WHERE case_id LIKE 'm3-it-%'")
            )
    finally:
        # The global engine's connections are loop-bound; pytest-asyncio gives
        # each test its own loop, so dispose between tests.
        await dispose_engine()


def _case_id() -> str:
    return f"m3-it-{uuid4().hex[:12]}"


@pytest.mark.integration
@pytest.mark.session
@pytest.mark.asyncio
async def test_create_and_get_session():
    case_id = _case_id()
    async with get_db_session() as db:
        service = SessionService(db)

        session = await service.create_session(
            user_id="u1", case_id=case_id, metadata={"test": True}
        )
        assert session.thread_id == case_id
        assert session.created_at is not None  # server default via refresh
        assert session.created_at.tzinfo is not None

        fetched = await service.get_session(session.session_id)
        assert fetched is not None
        assert fetched.session_id == session.session_id
        assert fetched.meta == {"test": True}


@pytest.mark.integration
@pytest.mark.session
@pytest.mark.asyncio
async def test_get_session_filters_expired():
    case_id = _case_id()
    async with get_db_session() as db:
        service = SessionService(db)
        expired = await service.create_session(
            user_id="u1", case_id=case_id, expires_in_seconds=-1
        )
        assert await service.get_session(expired.session_id) is None


@pytest.mark.integration
@pytest.mark.session
@pytest.mark.asyncio
async def test_list_sessions_by_case():
    case_id = _case_id()
    async with get_db_session() as db:
        service = SessionService(db)
        await service.create_session(user_id="u1", case_id=case_id)
        await service.create_session(user_id="u2", case_id=case_id)
        await service.create_session(
            user_id="u3", case_id=case_id, expires_in_seconds=-1
        )

        sessions = await service.list_sessions_by_case(case_id)
        assert len(sessions) == 2
        assert all(s.case_id == case_id for s in sessions)

        with_expired = await service.list_sessions_by_case(
            case_id, include_expired=True
        )
        assert len(with_expired) == 3
        created = [s.created_at for s in with_expired]
        assert created == sorted(created, reverse=True)  # created_at DESC


@pytest.mark.integration
@pytest.mark.session
@pytest.mark.asyncio
async def test_update_metadata_merge_and_overwrite():
    case_id = _case_id()
    async with get_db_session() as db:
        service = SessionService(db)
        session = await service.create_session(
            user_id="u1", case_id=case_id, metadata={"a": 1}
        )

        merged = await service.update_metadata(session.session_id, {"b": 2})
        assert merged.meta == {"a": 1, "b": 2}

        overwritten = await service.update_metadata(
            session.session_id, {"c": 3}, merge=False
        )
        assert overwritten.meta == {"c": 3}

        refetched = await service.get_session(session.session_id)
        assert refetched.meta == {"c": 3}  # persisted, not just in memory

        missing = await service.update_metadata(str(uuid4()), {"x": 1})
        assert missing is None


@pytest.mark.integration
@pytest.mark.session
@pytest.mark.asyncio
async def test_delete_session_soft_deletes():
    case_id = _case_id()
    async with get_db_session() as db:
        service = SessionService(db)
        session = await service.create_session(user_id="u1", case_id=case_id)

        assert await service.delete_session(session.session_id) is True
        assert await service.get_session(session.session_id) is None
        # Row still there (soft delete), excluded from default listing.
        remaining = await service.list_sessions_by_case(case_id)
        assert remaining == []
        with_expired = await service.list_sessions_by_case(
            case_id, include_expired=True
        )
        assert len(with_expired) == 1

        assert await service.delete_session(str(uuid4())) is False


@pytest.mark.integration
@pytest.mark.session
@pytest.mark.asyncio
async def test_cleanup_expired_sessions():
    case_id = _case_id()
    async with get_db_session() as db:
        service = SessionService(db)
        await service.create_session(
            user_id="u1", case_id=case_id, expires_in_seconds=-3600
        )
        await service.create_session(user_id="u2", case_id=case_id)

        count = await service.cleanup_expired_sessions()
        assert count >= 1

        remaining = await service.list_sessions_by_case(
            case_id, include_expired=True
        )
        assert len(remaining) == 1
        assert remaining[0].user_id == "u2"


@pytest.mark.integration
@pytest.mark.session
@pytest.mark.asyncio
async def test_thread_id_equals_case_id_contract():
    case_id = _case_id()
    async with get_db_session() as db:
        service = SessionService(db)
        session = await service.create_session(user_id="u1", case_id=case_id)

        assert session.thread_id == session.case_id == case_id
        assert session.session_id != session.thread_id

        # Multiple sessions of one case share the same thread_id.
        other = await service.create_session(user_id="u2", case_id=case_id)
        assert other.thread_id == session.thread_id
        assert other.session_id != session.session_id
