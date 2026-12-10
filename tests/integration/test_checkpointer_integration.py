"""Integration tests: M3 checkpointer against the real Agent PG (:5433).

Uses a minimal StateGraph(QuickQueryState) for a save/load smoke test.
Test rows use thread_id prefix "m3-it-" and are removed after each test.
"""

from uuid import uuid4

import pytest
from langgraph.graph import StateGraph
from sqlalchemy import text

import core.checkpointer as checkpointer_mod
from core.checkpointer import (
    dispose_checkpointer,
    get_checkpoint_config,
    get_checkpointer,
)
from core.database import dispose_engine, get_db_session
from models.states import QuickQueryState

# Children first; LangGraph creates these besides the alembic 001 table.
CHECKPOINT_TABLES = ("checkpoint_writes", "checkpoint_blobs", "checkpoints")


@pytest.fixture(autouse=True)
async def fresh_checkpointer(monkeypatch, test_settings, agent_db_available):
    """Bind the singleton to test settings; dispose and clean rows after."""
    if not agent_db_available:
        pytest.skip("Agent DB not reachable on localhost:5433")
    monkeypatch.setattr(checkpointer_mod, "get_settings", lambda: test_settings)
    yield
    await dispose_checkpointer()
    try:
        async with get_db_session() as db:
            for table in CHECKPOINT_TABLES:
                await db.execute(
                    text(f"DELETE FROM {table} WHERE thread_id LIKE 'm3-it-%'")
                )
    except Exception:  # noqa: BLE001 — tables may not exist if setup never ran
        pass
    finally:
        # The global engine's connections are loop-bound; pytest-asyncio gives
        # each test its own loop, so dispose between tests.
        await dispose_engine()


@pytest.mark.integration
@pytest.mark.checkpointer
@pytest.mark.asyncio
async def test_checkpointer_setup_ensures_langgraph_tables():
    """setup() is idempotent and all LangGraph checkpoint tables exist."""
    checkpointer = await get_checkpointer()
    await checkpointer.setup()  # second call must be a no-op

    async with get_db_session() as db:
        result = await db.execute(
            text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        )
        tables = {row[0] for row in result.fetchall()}
        result = await db.execute(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'checkpoints'"
            )
        )
        columns = {row[0] for row in result.fetchall()}

    for expected in CHECKPOINT_TABLES:
        assert expected in tables
    assert "type" in columns  # alembic 002
    assert "created_at" in columns  # alembic 001 audit column retained


def _echo(state: QuickQueryState) -> dict:
    return {"result": f"echo:{state.get('query', '')}"}


def _build_graph(checkpointer):
    graph = StateGraph(QuickQueryState)
    graph.add_node("echo", _echo)
    graph.set_entry_point("echo")
    graph.set_finish_point("echo")
    return graph.compile(checkpointer=checkpointer)


@pytest.mark.integration
@pytest.mark.checkpointer
@pytest.mark.asyncio
async def test_checkpoint_save_and_load():
    """Two ainvokes on one thread_id share persisted checkpoint state."""
    checkpointer = await get_checkpointer()
    compiled = _build_graph(checkpointer)
    thread_id = f"m3-it-{uuid4().hex[:12]}"
    config = get_checkpoint_config(thread_id)

    result1 = await compiled.ainvoke({"query": "first"}, config)
    assert result1["result"] == "echo:first"

    result2 = await compiled.ainvoke({"query": "second"}, config)
    assert result2["result"] == "echo:second"

    snapshot = await compiled.aget_state(config)
    assert snapshot.values["query"] == "second"
    assert snapshot.values["result"] == "echo:second"

    history = [item async for item in compiled.aget_state_history(config)]
    assert len(history) >= 2  # both invocations persisted under one thread
