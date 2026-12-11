"""E2E: GraphGen hits MCP; ReportGen uses an injected router, not a live LLM."""

import os
import socket

import pytest

from services.llm.providers import LLMCompletionResult


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@pytest.fixture
def e2e_env(monkeypatch):
    if not _port_open("localhost", 8100):
        pytest.skip("MCP gateway not reachable on localhost:8100")
    if not _port_open("localhost", 5433):
        pytest.skip("Agent DB not reachable on localhost:5433")

    from config.settings import clear_settings_cache

    secret = os.environ.get("MCP_DELEGATION_TOKEN_SECRET", "dev-only-change-me")
    monkeypatch.setenv("MCP_DELEGATION_TOKEN_SECRET", secret)
    monkeypatch.setenv("MCP_GATEWAY_URL", "http://localhost:8100")
    monkeypatch.setenv("MCP_MAX_RETRIES", "0")
    clear_settings_cache()
    yield
    from tests.conftest import dispose_agent_async_resources

    dispose_agent_async_resources()


class _Router:
    async def call_with_fallback(self, messages, task_type="chat", complexity=None, **kwargs):
        assert task_type == "report"
        return LLMCompletionResult(
            content="## 案件概述\n未調用細節見輸入。",
            model="test-model",
            provider="test",
        )


@pytest.mark.e2e
def test_graph_generate_case(client, e2e_env):
    case_id = os.environ.get("MCP_TEST_CASE_ID", "case-hk-012")
    response = client.post(
        "/graph/generate",
        json={"case_id": case_id, "node_id": "node-acct-case-hk-012-001", "depth": 2},
    )
    if response.status_code == 503:
        pytest.skip(response.text)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["thread_id"] == case_id
    assert body["error"] is None
    assert body["render_spec"]["analysis_id"] == f"graph-{case_id}"


@pytest.mark.e2e
def test_report_analysis_with_injected_router(client, e2e_env, monkeypatch):
    from nodes.report_gen_nodes import reset_llm_router_factory, set_llm_router_factory

    set_llm_router_factory(lambda: _Router())
    try:
        response = client.post(
            "/report/analysis",
            json={"case_id": "case-hk-001", "output_language": "zh-HK"},
        )
    finally:
        reset_llm_router_factory()
    if response.status_code == 503:
        pytest.skip(response.text)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["thread_id"] == "case-hk-001"
    assert body["report_type"] == "analysis"
    assert body["retrieved_memory"] == []
    assert body["llm"]["provider"] == "test"
    assert "案件概述" in body["report_markdown"]
