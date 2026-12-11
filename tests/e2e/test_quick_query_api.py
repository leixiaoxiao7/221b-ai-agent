"""E2E: POST /query/quick via ASGI TestClient."""

import os
import socket

import pytest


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
        pytest.skip("Agent DB not reachable on localhost:5433 (checkpointer)")

    from config.settings import clear_settings_cache

    secret = os.environ.get("MCP_DELEGATION_TOKEN_SECRET", "dev-only-change-me")
    monkeypatch.setenv("MCP_DELEGATION_TOKEN_SECRET", secret)
    monkeypatch.setenv("MCP_GATEWAY_URL", "http://localhost:8100")
    monkeypatch.setenv("MCP_MAX_RETRIES", "0")
    clear_settings_cache()
    yield
    from tests.conftest import dispose_agent_async_resources

    dispose_agent_async_resources()


@pytest.mark.e2e
def test_post_query_echo_unchanged(client):
    response = client.post("/query", json={"text": "hello"})
    assert response.status_code == 200
    assert response.json() == {"result": "Received: hello"}


@pytest.mark.e2e
def test_quick_query_case_brief(client, e2e_env):
    case_id = os.environ.get("MCP_TEST_CASE_ID", "case-hk-001")
    response = client.post(
        "/query/quick",
        json={
            "case_id": case_id,
            "query_type": "case_brief",
            "user_id": "analyst_david",
        },
    )
    if response.status_code == 503:
        pytest.skip(f"checkpointer or graph unavailable: {response.text}")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["case_id"] == case_id
    assert body["query_type"] == "case_brief"
    assert body["error"] is None
    assert body["result"] is not None
    assert "elapsed_ms" in body