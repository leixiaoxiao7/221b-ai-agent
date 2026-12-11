"""ReportGeneration LangGraph — one LLM call after MCP (M5.2)."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from core.checkpointer import get_checkpointer
from models.states import ReportGenState
from nodes.report_gen_nodes import (
    mcp_parallel,
    memory_recall,
    reasoning,
    route_after_memory,
    safety_check,
)

_compiled: Optional[CompiledStateGraph] = None
_compile_lock = asyncio.Lock()


def build_report_generation_graph() -> StateGraph:
    workflow = StateGraph(ReportGenState)
    workflow.add_node("mcp_parallel", mcp_parallel)
    workflow.add_node("memory_recall", memory_recall)
    workflow.add_node("reasoning", reasoning)
    workflow.add_node("safety_check", safety_check)
    workflow.set_entry_point("mcp_parallel")
    workflow.add_edge("mcp_parallel", "memory_recall")
    workflow.add_conditional_edges(
        "memory_recall",
        route_after_memory,
        {"reasoning": "reasoning", END: END},
    )
    workflow.add_edge("reasoning", "safety_check")
    workflow.add_edge("safety_check", END)
    return workflow


async def get_compiled_report_generation_graph() -> CompiledStateGraph:
    global _compiled
    if _compiled is not None:
        return _compiled
    async with _compile_lock:
        if _compiled is not None:
            return _compiled
        checkpointer = await get_checkpointer()
        _compiled = build_report_generation_graph().compile(checkpointer=checkpointer)
        return _compiled


async def dispose_compiled_report_generation_graph() -> None:
    global _compiled
    _compiled = None


def compile_report_generation_graph_for_tests(checkpointer: Any) -> CompiledStateGraph:
    return build_report_generation_graph().compile(checkpointer=checkpointer)
