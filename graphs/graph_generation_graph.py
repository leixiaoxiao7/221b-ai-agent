"""GraphGeneration LangGraph — rule-based, no LLM (M5.1)."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from core.checkpointer import get_checkpointer
from models.states import GraphGenState
from nodes.graph_gen_nodes import (
    expand,
    process_node,
    render_spec_node,
    resolve_seeds,
    route_after_expand,
    route_after_seeds,
)

_compiled: Optional[CompiledStateGraph] = None
_compile_lock = asyncio.Lock()


def build_graph_generation_graph() -> StateGraph:
    """START → resolve_seeds → expand → aggregate → render_spec → END."""
    workflow = StateGraph(GraphGenState)
    workflow.add_node("resolve_seeds", resolve_seeds)
    workflow.add_node("expand", expand)
    workflow.add_node("aggregate", process_node)
    # Node name cannot be render_spec: that key already exists on GraphGenState.
    workflow.add_node("render", render_spec_node)
    workflow.set_entry_point("resolve_seeds")
    workflow.add_conditional_edges(
        "resolve_seeds",
        route_after_seeds,
        {"expand": "expand", "aggregate": "aggregate", END: END},
    )
    workflow.add_conditional_edges(
        "expand",
        route_after_expand,
        {"aggregate": "aggregate", END: END},
    )
    workflow.add_edge("aggregate", "render")
    workflow.add_edge("render", END)
    return workflow


async def get_compiled_graph_generation_graph() -> CompiledStateGraph:
    global _compiled
    if _compiled is not None:
        return _compiled
    async with _compile_lock:
        if _compiled is not None:
            return _compiled
        checkpointer = await get_checkpointer()
        _compiled = build_graph_generation_graph().compile(checkpointer=checkpointer)
        return _compiled


async def dispose_compiled_graph_generation_graph() -> None:
    global _compiled
    _compiled = None


def compile_graph_generation_graph_for_tests(checkpointer: Any) -> CompiledStateGraph:
    return build_graph_generation_graph().compile(checkpointer=checkpointer)