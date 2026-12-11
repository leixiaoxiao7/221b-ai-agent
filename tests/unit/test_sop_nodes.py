"""Unit tests for SOP nodes with mocked template loader and MCP client."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from models.sop import SOPTemplate
from nodes import sop_nodes
from services.mcp_client import MCPToolError


def _two_step_template() -> SOPTemplate:
    return SOPTemplate(
        sop_id="sop-fund-trace-basic",
        domain_id="aml-hk",
        sop_name="HK fund trace",
        sop_steps=[
            {"skill": "get_case_brief", "params": {}, "stop_on_error": True},
            {
                "skill": "trace_funds",
                "params": {
                    "from_account": "{{params.from_account}}",
                    "since": "{{params.since}}",
                    "until": "{{params.until}}",
                    "max_hops": 4,
                },
                "stop_on_error": True,
                "depends_on": [0],
            },
        ],
        version=1,
        is_active=True,
    )


@pytest.fixture(autouse=True)
def _reset_factories():
    sop_nodes.reset_mcp_client_factory()
    sop_nodes.reset_sop_template_fetcher()
    yield
    sop_nodes.reset_mcp_client_factory()
    sop_nodes.reset_sop_template_fetcher()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_load_sop_not_found():
    async def fetcher(_sop_id: str):
        return None

    sop_nodes.set_sop_template_fetcher(fetcher)
    out = await sop_nodes.load_sop({"sop_id": "missing", "params": {}})
    assert out["status"] == "failed"
    assert out["error_type"] == "SOPNotFoundError"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_execute_steps_demo_two_step_mock_mcp():
    async def fetcher(_sop_id: str):
        return _two_step_template()

    sop_nodes.set_sop_template_fetcher(fetcher)

    client = MagicMock()
    client.get_case_brief = AsyncMock(return_value={"case_id": "case-1"})
    client.trace_funds = AsyncMock(return_value={"paths": [], "truncated": False})
    client.aclose = AsyncMock()

    def factory():
        return client

    sop_nodes.set_mcp_client_factory(factory)

    loaded = await sop_nodes.load_sop(
        {
            "sop_id": "sop-fund-trace-basic",
            "params": {
                "from_account": "acct:6220001",
                "since": "2024-06-01T00:00:00Z",
                "until": "2024-06-15T00:00:00Z",
            },
        }
    )
    assert loaded["status"] == "loaded"

    state = {
        "case_id": "case-1",
        "sop_id": "sop-fund-trace-basic",
        "params": {
            "from_account": "acct:6220001",
            "since": "2024-06-01T00:00:00Z",
            "until": "2024-06-15T00:00:00Z",
        },
        **loaded,
    }
    out = await sop_nodes.execute_steps(state)

    assert out["status"] == "completed"
    assert out["completed_steps"] == 2
    assert client.get_case_brief.await_count == 1
    assert client.trace_funds.await_count == 1
    brief_kwargs = client.get_case_brief.await_args.kwargs
    assert brief_kwargs.get("sub")
    trace_args, trace_kwargs = client.trace_funds.await_args
    assert trace_args[1] == "6220001"
    assert "source_account" not in trace_kwargs
    assert "account_ids" not in trace_kwargs


@pytest.mark.unit
@pytest.mark.asyncio
async def test_stop_on_error_skips_following_steps():
    async def fetcher(_sop_id: str):
        return _two_step_template()

    sop_nodes.set_sop_template_fetcher(fetcher)
    client = MagicMock()
    client.get_case_brief = AsyncMock(side_effect=MCPToolError("brief failed"))
    client.trace_funds = AsyncMock()
    client.aclose = AsyncMock()
    sop_nodes.set_mcp_client_factory(lambda: client)

    loaded = await sop_nodes.load_sop({"sop_id": "s", "params": {}})
    state = {
        "case_id": "case-1",
        "params": {
            "from_account": "6220001",
            "since": "2024-06-01T00:00:00Z",
            "until": "2024-06-15T00:00:00Z",
        },
        **loaded,
    }
    out = await sop_nodes.execute_steps(state)

    assert out["status"] == "failed"
    assert client.trace_funds.await_count == 0
    assert out["step_results"][1]["status"] == "skipped"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_execute_steps_noop_when_load_failed():
    client = MagicMock()
    client.aclose = AsyncMock()
    sop_nodes.set_mcp_client_factory(lambda: client)

    out = await sop_nodes.execute_steps(
        {"status": "failed", "error": "SOP not found: x", "sop_steps": None}
    )
    assert out == {}
    client.aclose.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_execute_expand_neighborhood_kwargs():
    async def fetcher(_sop_id: str):
        return SOPTemplate(
            sop_id="expand-only",
            domain_id="aml-hk",
            sop_name="expand",
            sop_steps=[
                {
                    "skill": "expand_neighborhood",
                    "params": {"node_id": "{{params.node_id}}", "max_hops": 2},
                    "stop_on_error": True,
                }
            ],
        )

    sop_nodes.set_sop_template_fetcher(fetcher)
    client = MagicMock()
    client.expand_neighborhood = AsyncMock(return_value={"nodes": []})
    client.aclose = AsyncMock()
    sop_nodes.set_mcp_client_factory(lambda: client)

    loaded = await sop_nodes.load_sop(
        {"sop_id": "expand-only", "params": {"node_id": "node-acct-1"}}
    )
    state = {"case_id": "case-1", "params": {"node_id": "node-acct-1"}, **loaded}
    out = await sop_nodes.execute_steps(state)

    assert out["status"] == "completed"
    kwargs = client.expand_neighborhood.await_args.kwargs
    assert kwargs.get("node_id") == "node-acct-1"
    assert kwargs.get("max_hops") == 2
    assert "account_ids" not in kwargs


@pytest.mark.unit
@pytest.mark.asyncio
async def test_partial_when_trace_fails_after_brief_success():
    async def fetcher(_sop_id: str):
        return _two_step_template()

    sop_nodes.set_sop_template_fetcher(fetcher)
    client = MagicMock()
    client.get_case_brief = AsyncMock(return_value={"case_id": "case-1"})
    client.trace_funds = AsyncMock(side_effect=MCPToolError("trace failed"))
    client.aclose = AsyncMock()
    sop_nodes.set_mcp_client_factory(lambda: client)

    loaded = await sop_nodes.load_sop(
        {
            "sop_id": "sop-fund-trace-basic",
            "params": {
                "from_account": "6220001",
                "since": "2024-06-01T00:00:00Z",
                "until": "2024-06-15T00:00:00Z",
            },
        }
    )
    state = {
        "case_id": "case-1",
        "params": {
            "from_account": "6220001",
            "since": "2024-06-01T00:00:00Z",
            "until": "2024-06-15T00:00:00Z",
        },
        **loaded,
    }
    out = await sop_nodes.execute_steps(state)

    assert out["status"] == "partial"
    assert out["error"] is None
    assert out["completed_steps"] == 1
    assert out["final_output"] == {"case_id": "case-1"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_stop_on_error_false_continues_after_failure():
    template = SOPTemplate(
        sop_id="cont",
        domain_id="d",
        sop_name="n",
        sop_steps=[
            {
                "skill": "get_case_brief",
                "params": {},
                "stop_on_error": False,
            },
            {
                "skill": "trace_funds",
                "params": {
                    "from_account": "{{params.from_account}}",
                    "since": "{{params.since}}",
                    "until": "{{params.until}}",
                },
                "stop_on_error": True,
            },
        ],
    )

    async def fetcher(_sop_id: str):
        return template

    sop_nodes.set_sop_template_fetcher(fetcher)
    client = MagicMock()
    client.get_case_brief = AsyncMock(side_effect=MCPToolError("brief fail"))
    client.trace_funds = AsyncMock(return_value={"paths": []})
    client.aclose = AsyncMock()
    sop_nodes.set_mcp_client_factory(lambda: client)

    loaded = await sop_nodes.load_sop(
        {
            "sop_id": "cont",
            "params": {
                "from_account": "6220001",
                "since": "2024-06-01T00:00:00Z",
                "until": "2024-06-15T00:00:00Z",
            },
        }
    )
    state = {
        "case_id": "case-1",
        "params": {
            "from_account": "6220001",
            "since": "2024-06-01T00:00:00Z",
            "until": "2024-06-15T00:00:00Z",
        },
        **loaded,
    }
    out = await sop_nodes.execute_steps(state)

    assert client.trace_funds.await_count == 1
    assert out["step_results"][0]["status"] == "failed"
    assert out["step_results"][1]["status"] == "success"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_execute_steps_survives_llm_router_stub(monkeypatch):
    """SOP path must not call LLM; a broken router must not break nodes."""

    async def boom(*_args, **_kwargs):
        raise RuntimeError("LLM must not run in SOP")

    monkeypatch.setattr(
        "services.llm.router.LLMRouter.call_with_fallback",
        boom,
    )

    async def fetcher(_sop_id: str):
        return _two_step_template()

    sop_nodes.set_sop_template_fetcher(fetcher)
    client = MagicMock()
    client.get_case_brief = AsyncMock(return_value={"case_id": "case-1"})
    client.trace_funds = AsyncMock(return_value={"paths": [], "truncated": False})
    client.aclose = AsyncMock()
    sop_nodes.set_mcp_client_factory(lambda: client)

    loaded = await sop_nodes.load_sop({"sop_id": "s", "params": {}})
    state = {
        "case_id": "case-1",
        "params": {
            "from_account": "6220001",
            "since": "2024-06-01T00:00:00Z",
            "until": "2024-06-15T00:00:00Z",
        },
        **loaded,
    }
    out = await sop_nodes.execute_steps(state)
    assert out["status"] == "completed"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_propose_finding_rejected_at_load():
    async def fetcher(_sop_id: str):
        return SOPTemplate(
            sop_id="bad",
            domain_id="d",
            sop_name="n",
            sop_steps=[{"skill": "propose_finding", "params": {}}],
        )

    sop_nodes.set_sop_template_fetcher(fetcher)
    out = await sop_nodes.load_sop({"sop_id": "bad", "params": {}})
    assert out["status"] == "failed"
    assert "propose_finding" in out["error"]