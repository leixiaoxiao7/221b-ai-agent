"""Integration: QuickQuery graph with real MCP gateway (:8100)."""

import os
import socket

import pytest
from langgraph.checkpoint.memory import MemorySaver

from core.checkpointer import get_checkpoint_config
from graphs.quick_query_graph import compile_quick_query_graph_for_tests


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@pytest.fixture
def mcp_integration_settings(monkeypatch):
    """Align delegation secret with local Go door when present."""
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
async def test_quick_query_graph_case_brief_case_hk_001(mcp_integration_settings):
    case_id = os.environ.get("MCP_TEST_CASE_ID", "case-hk-001")
    graph = compile_quick_query_graph_for_tests(MemorySaver())
    config = get_checkpoint_config(case_id)

    out = await graph.ainvoke(
        {
            "case_id": case_id,
            "thread_id": case_id,
            "query_type": "case_brief",
            "sub": "analyst_david",
            "tenant": "bank-hk-01",
            "run_id": "m4-it-run",
            "metadata": {},
        },
        config,
    )

    assert out.get("error") is None, out.get("error")
    result = out["result"]
    assert isinstance(result, dict)
    assert result.get("case_id") == case_id
    assert "state" in result
    assert "evidence" in result
    assert "members" in result
    assert "accounts" not in result