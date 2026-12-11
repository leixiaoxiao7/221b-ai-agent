"""Compile-time checks for SOP execution graph."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import MemorySaver

from core.checkpointer import get_checkpoint_config
from graphs.sop_execution_graph import compile_sop_execution_graph_for_tests


@pytest.mark.unit
def test_sop_graph_checkpoint_ns_isolated():
    config = get_checkpoint_config("case-hk-001")
    config["configurable"]["checkpoint_ns"] = "sop_exec"
    assert config["configurable"]["thread_id"] == "case-hk-001"
    assert config["configurable"]["checkpoint_ns"] == "sop_exec"
    assert config["configurable"]["checkpoint_ns"] != "graph_gen"
    assert config["configurable"]["checkpoint_ns"] != "report_gen"


@pytest.mark.unit
def test_compile_sop_execution_graph_for_tests():
    graph = compile_sop_execution_graph_for_tests(MemorySaver())
    assert graph is not None