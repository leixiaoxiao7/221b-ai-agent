"""E2E: POST /sop/execute with MCP :8100 and Agent PG :5433."""

import asyncio
import json
import os
import socket

import pytest
from sqlalchemy import text

from core.database import get_db_session

DEMO_SOP_ID = "sop-fund-trace-basic"
DEMO_SOP_STEPS = [
    {
        "skill": "get_case_brief",
        "params": {},
        "stop_on_error": True,
    },
    {
        "skill": "radix_search",
        "params": {"kinds": ["litigation"], "name": "{{params.name}}"},
        "stop_on_error": True,
        "depends_on": [0],
    },
    {
        "skill": "expand_neighborhood",
        "params": {"max_hops": 2},
        "stop_on_error": True,
        "depends_on": [0],
    },
    {
        "skill": "trace_funds",
        "params": {
            "from_account": "{{params.from_account}}",
            "since": "{{params.since}}",
            "until": "{{params.until}}",
            "max_hops": 4,
            "max_paths": 10,
        },
        "stop_on_error": True,
        "depends_on": [0, 2],
    },
]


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
    from langgraph.checkpoint.memory import MemorySaver

    from graphs.sop_execution_graph import compile_sop_execution_graph_for_tests

    secret = os.environ.get("MCP_DELEGATION_TOKEN_SECRET", "dev-only-change-me")
    monkeypatch.setenv("MCP_DELEGATION_TOKEN_SECRET", secret)
    monkeypatch.setenv("MCP_GATEWAY_URL", "http://localhost:8100")
    monkeypatch.setenv("MCP_MAX_RETRIES", "0")
    clear_settings_cache()

    async def _compiled_sop_graph():
        return compile_sop_execution_graph_for_tests(MemorySaver())

    monkeypatch.setattr("api.sop.get_compiled_sop_execution_graph", _compiled_sop_graph)

    yield
    from tests.conftest import dispose_agent_async_resources

    dispose_agent_async_resources()


async def _upsert_demo_template() -> None:
    async with get_db_session() as db:
        await db.execute(
            text(
                """
                INSERT INTO sop_templates (
                    sop_id, domain_id, sop_name, sop_steps, version, is_active
                ) VALUES (
                    :sop_id, :domain_id, :sop_name, CAST(:sop_steps AS jsonb), 1, true
                )
                ON CONFLICT (sop_id) DO UPDATE SET
                    domain_id = EXCLUDED.domain_id,
                    sop_name = EXCLUDED.sop_name,
                    sop_steps = EXCLUDED.sop_steps,
                    version = EXCLUDED.version,
                    is_active = EXCLUDED.is_active,
                    updated_at = now()
                """
            ),
            {
                "sop_id": DEMO_SOP_ID,
                "domain_id": "aml-hk",
                "sop_name": "基础资金追踪 SOP",
                "sop_steps": json.dumps(DEMO_SOP_STEPS),
            },
        )


@pytest.mark.e2e
def test_post_query_echo_unchanged(client):
    response = client.post("/query", json={"text": "hello"})
    assert response.status_code == 200
    assert response.json() == {"result": "Received: hello"}


@pytest.mark.e2e
def test_sop_execute_seed_template(client, e2e_env):
    asyncio.run(_upsert_demo_template())
    from tests.conftest import dispose_agent_async_resources

    # TestClient uses a fresh loop; drop engines opened during asyncio.run().
    dispose_agent_async_resources()

    case_id = os.environ.get("MCP_TEST_CASE_ID", "case-hk-012")
    response = client.post(
        "/sop/execute",
        json={
            "case_id": case_id,
            "sop_id": DEMO_SOP_ID,
            "user_id": "analyst_david",
            "tenant": "bank-hk-01",
            "params": {
                "name": os.environ.get("SOP_TEST_RADIX_NAME", "张伟"),
                "from_account": os.environ.get("SOP_TEST_FROM_ACCOUNT", "6220001"),
                "since": os.environ.get("SOP_TEST_SINCE", "2024-06-01T00:00:00Z"),
                "until": os.environ.get("SOP_TEST_UNTIL", "2024-06-15T00:00:00Z"),
            },
        },
    )
    if response.status_code in (503, 504, 502):
        pytest.skip(f"stack unavailable: {response.text}")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["thread_id"] == case_id
    assert body["status"] in ("completed", "partial")
    assert body["error"] is None
    skills = [step["skill"] for step in body.get("step_results") or []]
    assert skills == [
        "get_case_brief",
        "radix_search",
        "expand_neighborhood",
        "trace_funds",
    ]
    if body.get("disclaimer"):
        assert "trace_funds" in body["disclaimer"]