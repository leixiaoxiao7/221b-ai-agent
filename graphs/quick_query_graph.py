"""QuickQuery LangGraph — P0 single-node MCP path (M4)."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from core.checkpointer import get_checkpointer
from models.states import QuickQueryState
from nodes.quick_query_nodes import mcp_call_node

_compiled: Optional[CompiledStateGraph] = None
_compile_lock = asyncio.Lock()


def build_quick_query_graph() -> StateGraph:
    """Uncompiled graph: START → mcp_call → END."""
    workflow = StateGraph(QuickQueryState)
    workflow.add_node("mcp_call", mcp_call_node)
    workflow.set_entry_point("mcp_call")
    workflow.add_edge("mcp_call", END)
    return workflow


async def get_compiled_quick_query_graph() -> CompiledStateGraph:
    """Lazy-compile with AsyncPostgresSaver (safe for concurrent first callers)."""
    global _compiled
    if _compiled is not None:
        return _compiled

    async with _compile_lock:
        if _compiled is not None:
            return _compiled
        checkpointer = await get_checkpointer()
        _compiled = build_quick_query_graph().compile(checkpointer=checkpointer)
        return _compiled


async def dispose_compiled_quick_query_graph() -> None:
    """Drop cached compiled graph (call before closing the checkpointer pool)."""
    global _compiled
    _compiled = None


def compile_quick_query_graph_for_tests(checkpointer: Any) -> CompiledStateGraph:
    """Build and compile with an injected saver (unit/integration tests)."""
    return build_quick_query_graph().compile(checkpointer=checkpointer)