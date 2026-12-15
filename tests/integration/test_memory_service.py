"""MemoryService against Agent PostgreSQL (:5433). Fake embedder, no OpenAI.

Rows use scope_id prefix ``m7-it-`` and are deleted afterwards.
"""

from uuid import uuid4

import pytest
from sqlalchemy import text

from core.database import dispose_engine, get_db_session
from services.embedding_service import EMBEDDING_DIM, reset_embedder, set_embedder
from services.memory_service import MemoryService


@pytest.fixture(autouse=True)
def _reset_embedder_after():
    yield
    reset_embedder()


@pytest.fixture(autouse=True)
async def _agent_db_or_skip(agent_db_available):
    if not agent_db_available:
        pytest.skip("Agent DB not reachable on localhost:5433")
    try:
        async with get_db_session() as db:
            result = await db.execute(
                text(
                    "SELECT 1 FROM information_schema.columns "
                    "WHERE table_schema = 'public' "
                    "AND table_name = 'mem0_memory' "
                    "AND column_name = 'embedding'"
                )
            )
            if result.first() is None:
                pytest.skip("mem0_memory.embedding missing; run alembic upgrade head")
    except Exception as exc:  # noqa: BLE001 — unreachable Agent DB skips, it does not error
        pytest.skip(f"Agent DB not reachable: {exc}")
    finally:
        await dispose_engine()


@pytest.fixture(autouse=True)
async def _cleanup_memories(_agent_db_or_skip, agent_db_available):
    yield
    if not agent_db_available:
        return
    try:
        async with get_db_session() as db:
            await db.execute(
                text("DELETE FROM mem0_memory WHERE scope_id LIKE 'm7-it-%'")
            )
    finally:
        await dispose_engine()


@pytest.fixture
def fake_embedder(_agent_db_or_skip):
    async def _embed(text: str) -> list[float]:
        vector = [0.0] * EMBEDDING_DIM
        if text.startswith("far-"):
            vector[1] = 1.0
        else:
            vector[0] = 1.0
        return vector

    set_embedder(_embed)
    yield
    reset_embedder()


def _scope(kind: str) -> str:
    return f"m7-it-{kind}-{uuid4().hex[:8]}"


async def _exact_scan(db) -> None:
    """ivfflat is approximate; these checks need the SQL filters themselves."""
    await db.execute(text("SET LOCAL enable_indexscan = off"))
    await db.execute(text("SET LOCAL enable_bitmapscan = off"))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_search_does_not_cross_case_scope(fake_embedder):
    case_a = _scope("a")
    case_b = _scope("b")
    user_id = _scope("u")
    global_id = _scope("g")
    async with get_db_session() as db:
        await _exact_scan(db)
        service = MemoryService(db)
        id_a = await service.store("near-alpha", "case", case_a, importance_score=0.8)
        id_b = await service.store("near-beta", "case", case_b, importance_score=0.8)
        id_user = await service.store("near-user", "user", user_id, importance_score=0.8)
        id_global = await service.store(
            "near-global", "global", global_id, importance_score=0.8
        )

        found = await service.search("near-query", "case", case_a)
        ids = {item["memory_id"] for item in found}
        assert id_a in ids
        assert id_b not in ids
        assert id_user not in ids
        assert id_global not in ids
        assert all(item["scope_type"] == "case" and item["scope_id"] == case_a for item in found)
        assert all("embedding" not in item for item in found)
        assert all(item["similarity"] >= 0.7 for item in found)

        count_b = (
            await db.execute(
                text("SELECT access_count FROM mem0_memory WHERE memory_id = :id"),
                {"id": id_b},
            )
        ).scalar_one()
        count_a = (
            await db.execute(
                text("SELECT access_count FROM mem0_memory WHERE memory_id = :id"),
                {"id": id_a},
            )
        ).scalar_one()
        assert count_a == 1
        assert count_b == 0

        found_b = await service.search("near-query", "case", case_b)
        ids_b = {item["memory_id"] for item in found_b}
        assert id_b in ids_b
        assert id_a not in ids_b


@pytest.mark.integration
@pytest.mark.asyncio
async def test_search_orders_by_similarity_times_importance(fake_embedder):
    case_id = _scope("rank")
    async with get_db_session() as db:
        await _exact_scan(db)
        service = MemoryService(db)
        high = await service.store("near-older", "case", case_id, importance_score=0.9)
        low = await service.store("near-newer", "case", case_id, importance_score=0.2)
        found = await service.search("near-query", "case", case_id)
        assert [item["memory_id"] for item in found][:2] == [high, low]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_search_excludes_expired(fake_embedder):
    case_id = _scope("exp")
    async with get_db_session() as db:
        await _exact_scan(db)
        service = MemoryService(db)
        live = await service.store("near-live", "case", case_id)
        expired = await service.store("near-expired", "case", case_id)
        await db.execute(
            text(
                "UPDATE mem0_memory SET expires_at = NOW() - INTERVAL '1 hour' "
                "WHERE memory_id = :id"
            ),
            {"id": expired},
        )
        await db.flush()
        found = await service.search("near-query", "case", case_id)
        ids = {item["memory_id"] for item in found}
        assert live in ids
        assert expired not in ids


@pytest.mark.integration
@pytest.mark.asyncio
async def test_search_excludes_below_min_similarity(fake_embedder):
    case_id = _scope("sim")
    async with get_db_session() as db:
        await _exact_scan(db)
        service = MemoryService(db)
        await service.store("far-offshore", "case", case_id, importance_score=0.99)
        near = await service.store("near-local", "case", case_id, importance_score=0.4)
        found = await service.search(
            "near-query", "case", case_id, min_similarity=0.7
        )
        ids = {item["memory_id"] for item in found}
        assert ids == {near}
        assert found[0]["similarity"] >= 0.7
