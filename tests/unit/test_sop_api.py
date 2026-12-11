"""HTTP contract for SOP execute without a live graph or MCP."""

from contextlib import asynccontextmanager
from unittest.mock import MagicMock

import pytest


class _FakeGraph:
    def __init__(self, payload):
        self.payload = payload
        self.config = None
        self.state = None

    async def ainvoke(self, state, config):
        self.state = state
        self.config = config
        return self.payload


@pytest.fixture
def fake_sop_graph(monkeypatch):
    graph = _FakeGraph(
        {
            "status": "completed",
            "domain_id": "aml-hk",
            "sop_name": "HK fund trace",
            "version": 1,
            "sop_steps": [
                {"skill": "get_case_brief"},
                {"skill": "trace_funds"},
            ],
            "completed_steps": 2,
            "total_steps": 2,
            "current_step": 2,
            "step_results": [],
            "final_output": {"paths": []},
            "error": None,
            "error_type": None,
        }
    )

    async def getter():
        return graph

    monkeypatch.setattr("api.sop.get_compiled_sop_execution_graph", getter)
    return graph


@pytest.mark.unit
def test_query_echo_unchanged(client):
    response = client.post("/query", json={"text": "hello"})
    assert response.status_code == 200
    assert response.json() == {"result": "Received: hello"}


@pytest.mark.unit
def test_sop_execute_thread_and_checkpoint_ns(client, fake_sop_graph):
    response = client.post(
        "/sop/execute",
        json={
            "case_id": "case-hk-001",
            "sop_id": "sop-fund-trace-basic",
            "params": {
                "from_account": "6220001",
                "since": "2024-06-01T00:00:00Z",
                "until": "2024-06-15T00:00:00Z",
            },
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["thread_id"] == body["case_id"] == "case-hk-001"
    assert body["error"] is None
    assert body["disclaimer"] is not None
    assert fake_sop_graph.config["configurable"]["checkpoint_ns"] == "sop_exec"
    assert fake_sop_graph.state["thread_id"] == "case-hk-001"


@pytest.mark.unit
def test_sop_execute_maps_not_found_to_404(client, monkeypatch):
    graph = _FakeGraph(
        {
            "status": "failed",
            "error_type": "SOPNotFoundError",
            "error": "SOP not found: missing",
        }
    )

    async def getter():
        return graph

    monkeypatch.setattr("api.sop.get_compiled_sop_execution_graph", getter)
    response = client.post(
        "/sop/execute",
        json={"case_id": "case-1", "sop_id": "missing"},
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "SOP not found: missing"


@pytest.mark.unit
def test_sop_execute_maps_schema_error_to_400(client, monkeypatch):
    graph = _FakeGraph(
        {
            "status": "failed",
            "error_type": "SOPSchemaError",
            "error": "skill not allowed: propose_finding",
        }
    )

    async def getter():
        return graph

    monkeypatch.setattr("api.sop.get_compiled_sop_execution_graph", getter)
    response = client.post(
        "/sop/execute",
        json={"case_id": "case-1", "sop_id": "bad"},
    )
    assert response.status_code == 400


@pytest.mark.unit
def test_sop_execute_maps_mcp_failure_to_502(client, monkeypatch):
    graph = _FakeGraph(
        {
            "status": "failed",
            "error_type": "MCPToolError",
            "error": "MCPToolError: case missing",
        }
    )

    async def getter():
        return graph

    monkeypatch.setattr("api.sop.get_compiled_sop_execution_graph", getter)
    response = client.post(
        "/sop/execute",
        json={"case_id": "case-1", "sop_id": "sop-fund-trace-basic"},
    )
    assert response.status_code == 502


@pytest.mark.unit
def test_sop_execute_partial_returns_200(client, monkeypatch):
    graph = _FakeGraph(
        {
            "status": "partial",
            "domain_id": "aml-hk",
            "sop_name": "HK fund trace",
            "version": 1,
            "sop_steps": [{"skill": "get_case_brief"}, {"skill": "trace_funds"}],
            "completed_steps": 1,
            "total_steps": 2,
            "current_step": 2,
            "step_results": [{"skill": "get_case_brief", "status": "success"}],
            "final_output": {"case_id": "case-1"},
            "error": None,
            "error_type": None,
        }
    )

    async def getter():
        return graph

    monkeypatch.setattr("api.sop.get_compiled_sop_execution_graph", getter)
    response = client.post(
        "/sop/execute",
        json={"case_id": "case-1", "sop_id": "sop-fund-trace-basic"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "partial"
    assert response.json()["error"] is None


@pytest.mark.unit
def test_create_sop_template_201(client, monkeypatch):
    @asynccontextmanager
    async def fake_session():
        yield MagicMock(name="db")

    async def create(self, **kwargs):
        return kwargs.get("sop_id") or "sop_generated"

    monkeypatch.setattr("api.sop.get_db_session", fake_session)
    monkeypatch.setattr("api.sop.SOPService.create_sop_template", create)

    response = client.post(
        "/sop/templates",
        json={
            "sop_id": "sop-test-001",
            "domain_id": "aml-hk",
            "sop_name": "Test SOP",
            "sop_steps": [{"skill": "get_case_brief", "params": {}}],
        },
    )
    assert response.status_code == 201
    assert response.json()["sop_id"] == "sop-test-001"


@pytest.mark.unit
def test_create_sop_template_400_invalid_steps(client):
    response = client.post(
        "/sop/templates",
        json={
            "domain_id": "aml-hk",
            "sop_name": "Bad",
            "sop_steps": [{"skill": "propose_finding", "params": {}}],
        },
    )
    assert response.status_code == 400
    assert "propose_finding" in response.json()["detail"]


@pytest.mark.unit
def test_list_sop_templates(client, monkeypatch):
    @asynccontextmanager
    async def fake_session():
        yield MagicMock(name="db")

    async def list_domain(self, domain_id: str):
        return [{"sop_id": "sop-a", "sop_name": "A", "version": 1, "created_at": "2024-01-01T00:00:00Z"}]

    monkeypatch.setattr("api.sop.get_db_session", fake_session)
    monkeypatch.setattr("api.sop.SOPService.list_sops_by_domain", list_domain)

    response = client.get("/sop/templates", params={"domain_id": "aml-hk"})
    assert response.status_code == 200
    body = response.json()
    assert body["domain_id"] == "aml-hk"
    assert body["templates"][0]["sop_id"] == "sop-a"