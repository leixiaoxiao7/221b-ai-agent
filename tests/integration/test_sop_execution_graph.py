"""Integration: SOP execute_steps with real MCP gateway (:8100)."""

import os
import socket

import pytest
from langgraph.checkpoint.memory import MemorySaver

from core.checkpointer import get_checkpoint_config
from graphs.sop_execution_graph import compile_sop_execution_graph_for_tests
from models.sop import SOPTemplate
from nodes import sop_nodes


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


@pytest.fixture(autouse=True)
def _reset_sop_factories():
    sop_nodes.reset_mcp_client_factory()
    sop_nodes.reset_sop_template_fetcher()
    yield
    sop_nodes.reset_mcp_client_factory()
    sop_nodes.reset_sop_template_fetcher()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sop_graph_two_step_trace_funds(mcp_integration_settings):
    case_id = os.environ.get("MCP_TEST_CASE_ID", "case-hk-012")
    from_account = os.environ.get("SOP_TEST_FROM_ACCOUNT", "6220001")
    since = os.environ.get("SOP_TEST_SINCE", "2024-06-01T00:00:00Z")
    until = os.environ.get("SOP_TEST_UNTIL", "2024-06-15T00:00:00Z")

    async def fetcher(_sop_id: str):
        return SOPTemplate(
            sop_id="sop-fund-trace-basic",
            domain_id="aml-hk",
            sop_name="HK fund trace",
            sop_steps=[
                {"skill": "get_case_brief", "params": {}, "stop_on_error": True},
                {
                    "skill": "trace_funds",
                    "params": {"max_hops": 4, "max_paths": 10},
                    "stop_on_error": True,
                    "depends_on": [0],
                },
            ],
        )

    sop_nodes.set_sop_template_fetcher(fetcher)
    graph = compile_sop_execution_graph_for_tests(MemorySaver())

    config = get_checkpoint_config(case_id)
    config["configurable"]["checkpoint_ns"] = "sop_exec"

    out = await graph.ainvoke(
        {
            "case_id": case_id,
            "thread_id": case_id,
            "sop_id": "sop-fund-trace-basic",
            "params": {
                "from_account": from_account,
                "since": since,
                "until": until,
            },
            "sub": "analyst_david",
            "tenant": "bank-hk-01",
            "run_id": "m6-it-run",
            "status": "pending",
            "step_results": [],
            "completed_steps": 0,
            "current_step": 0,
            "total_steps": 0,
            "metadata": {"cache": "skipped"},
            "error": None,
            "error_type": None,
        },
        config,
    )

    assert out.get("status") in ("completed", "partial", "failed")
    results = out.get("step_results") or []
    assert len(results) >= 1
    assert results[0]["skill"] == "get_case_brief"
    if len(results) > 1 and results[1]["status"] != "skipped":
        assert results[1]["skill"] == "trace_funds"
        if results[1]["status"] == "success":
            assert isinstance(results[1].get("result"), dict)