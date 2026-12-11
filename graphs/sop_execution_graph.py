"""SOPExecution LangGraph — load_sop → execute_steps (M6)."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from core.checkpointer import get_checkpointer
from models.states import SOPExecutionState
from nodes.sop_nodes import execute_steps, load_sop

_compiled: Optional[CompiledStateGraph] = None
_compile_lock = asyncio.Lock()


def build_sop_execution_graph() -> StateGraph:
    workflow = StateGraph(SOPExecutionState)
    workflow.add_node("load_sop", load_sop)
    workflow.add_node("execute_steps", execute_steps)
    workflow.set_entry_point("load_sop")
    workflow.add_edge("load_sop", "execute_steps")
    workflow.add_edge("execute_steps", END)
    return workflow


async def get_compiled_sop_execution_graph() -> CompiledStateGraph:
    global _compiled
    if _compiled is not None:
        return _compiled

    async with _compile_lock:
        if _compiled is not None:
            return _compiled
        checkpointer = await get_checkpointer()
        _compiled = build_sop_execution_graph().compile(checkpointer=checkpointer)
        return _compiled


async def dispose_compiled_sop_execution_graph() -> None:
    global _compiled
    _compiled = None


def compile_sop_execution_graph_for_tests(checkpointer: Any) -> CompiledStateGraph:
    return build_sop_execution_graph().compile(checkpointer=checkpointer)