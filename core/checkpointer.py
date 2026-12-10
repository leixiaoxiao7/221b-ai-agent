"""LangGraph PostgreSQL checkpointer factory (M3).

LangGraph 0.2.76 ``graph.ainvoke`` calls ``checkpointer.aget_tuple``. The sync
``PostgresSaver`` does not implement that method, and ``from_conn_string``
holds a single connection. This module exposes ``AsyncPostgresSaver`` on an
``AsyncConnectionPool`` so M4 can ``await graph.ainvoke(...)`` without blocking
the event loop or serializing every request on one connection.

    compiled = graph.compile(checkpointer=await get_checkpointer())
    await compiled.ainvoke(state, get_checkpoint_config(case_id))
"""

import asyncio
from typing import Optional

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from config.settings import get_settings

_pool: Optional[AsyncConnectionPool] = None
_checkpointer: Optional[AsyncPostgresSaver] = None
_init_lock = asyncio.Lock()


def _conninfo() -> str:
    """Return the Agent DB DSN in plain libpq form for psycopg.

    ``settings.agent_db_url_sync`` uses ``postgresql+psycopg2://``, which
    psycopg 3 cannot parse. Normalize here; do not change the Settings contract.
    """
    url = get_settings().agent_db_url_sync
    return url.replace("postgresql+psycopg2://", "postgresql://", 1)


async def get_checkpointer() -> AsyncPostgresSaver:
    """Return the shared async checkpointer, creating the pool on first call.

    ``setup()`` is idempotent (LangGraph checkpoint migrations). Safe for
    concurrent first callers.
    """
    global _pool, _checkpointer
    if _checkpointer is not None:
        return _checkpointer

    async with _init_lock:
        if _checkpointer is not None:
            return _checkpointer

        settings = get_settings()
        pool = AsyncConnectionPool(
            conninfo=_conninfo(),
            min_size=1,
            max_size=max(1, settings.agent_db_pool_size),
            open=False,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
        )
        try:
            await pool.open()
            saver = AsyncPostgresSaver(pool)
            await saver.setup()
        except Exception:
            await pool.close()
            raise

        _pool = pool
        _checkpointer = saver
        return saver


async def dispose_checkpointer() -> None:
    """Close the pool and drop the singleton. Safe when never initialized."""
    global _pool, _checkpointer
    pool = _pool
    _checkpointer = None
    _pool = None
    if pool is not None:
        await pool.close()


def get_checkpoint_config(thread_id: str) -> dict:
    """Build the LangGraph config. ``thread_id`` equals ``case_id``."""
    return {"configurable": {"thread_id": thread_id}}
