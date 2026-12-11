"""Integration: GraphGeneration graph with real MCP gateway (:8100)."""

import os
import socket

import pytest
from langgraph.checkpoint.memory import MemorySaver

from core.checkpointer import get_checkpoint_config
from graphs.graph_generation_graph import compile_graph_generation_graph_for_tests


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@pytest.fixture
def mcp_integration_settings(monkeypatch):
    if not _port_open("localhost", 8100):
        pytest.skip("MCP gateway not reachable on localhost:8100")

    from config.settings import Settings, clear_settings_cache

    secret = os.environ.get("MCP_DELEGATION_TOKEN_SECRET", "dev-only-change-me")
    monkeypatch.setenv("MCP_DELEGATION_TOKEN_SECRET", secret)
    monkeypatch.setenv("MCP_GATEWAY_URL", "http://localhost:8100")
    monkeypatch.setenv("MCP_MAX_RETRIES", "0")
    clear_settings_cache()
    return Settings(_env_file=None)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_graph_generation_renders_from_to_edges(mcp_integration_settings):
    case_id = os.environ.get("MCP_TEST_CASE_ID", "case-hk-001")
    graph = compile_graph_generation_graph_for_tests(MemorySaver())
    config = get_checkpoint_config(case_id)
    config["configurable"]["checkpoint_ns"] = "graph_gen"

    out = await graph.ainvoke(
        {
            "case_id": case_id,
            "thread_id": case_id,
            "sub": "analyst_david",
            "tenant": "bank-hk-01",
            "run_id": "m5-it-run",
            "max_hops": 2,
            "metadata": {"cache": "skipped"},
            "seeds": [],
            "neighborhoods": [],
            "graph_raw": None,
            "aggregates": None,
            "render_spec": None,
            "error": None,
        },
        config,
    )

    assert out.get("error") is None, out.get("error")
    spec = out.get("render_spec")
    assert isinstance(spec, dict)
    assert spec.get("analysis_id") == f"graph-{case_id}"
    for edge in spec.get("view", {}).get("edges") or []:
        if edge.get("kind") == "transacted":
            assert "from" in edge and "to" in edge
            assert "source" not in edge and "target" not in edge