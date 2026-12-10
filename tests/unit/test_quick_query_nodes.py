"""Unit tests: QuickQuery mcp_call_node (mocked MCP, no LLM)."""

from unittest.mock import AsyncMock

import pytest

from nodes.quick_query_nodes import mcp_call_node, reset_mcp_client_factory, set_mcp_client_factory


@pytest.fixture
def mock_mcp():
    client = AsyncMock()
    client.aclose = AsyncMock()
    set_mcp_client_factory(lambda: client)
    yield client
    reset_mcp_client_factory()


def _base_state(**overrides):
    state = {
        "case_id": "case-1",
        "thread_id": "case-1",
        "query_type": "case_brief",
        "sub": "analyst_david",
        "tenant": "bank-hk-01",
        "run_id": "run-test",
        "metadata": {},
    }
    state.update(overrides)
    return state


@pytest.mark.unit
@pytest.mark.asyncio
async def test_case_brief_calls_get_case_brief(mock_mcp):
    brief = {
        "case_id": "case-1",
        "state": "OPEN",
        "evidence": [],
        "members": [{"id": "n1", "kind": "account", "label": "A"}],
    }
    mock_mcp.get_case_brief.return_value = brief

    out = await mcp_call_node(_base_state(query_type="case_brief"))

    mock_mcp.get_case_brief.assert_awaited_once_with(
        "case-1",
        sub="analyst_david",
        tenant="bank-hk-01",
        run_id="run-test",
    )
    assert out["result"] == brief
    assert out["error"] is None
    assert out["mcp_tool"] == "get_case_brief"
    mock_mcp.aclose.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_evidence_list_shapes_result(mock_mcp):
    evidence = [{"id": "e1", "kind": "kyc", "status": "ok", "summary": {}}]
    mock_mcp.get_case_brief.return_value = {
        "case_id": "case-1",
        "state": "running",
        "evidence": evidence,
        "members": [],
    }

    out = await mcp_call_node(_base_state(query_type="evidence_list"))

    assert out["result"] == {"evidence": evidence, "evidence_count": 1}
    assert out["mcp_tool"] == "get_case_brief"
    mock_mcp.expand_neighborhood.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_account_info_picks_account_member_and_expands(mock_mcp):
    mock_mcp.get_case_brief.return_value = {
        "case_id": "case-1",
        "state": "running",
        "evidence": [],
        "members": [
            {"id": "node-subj-1", "kind": "subject", "label": "S"},
            {"id": "node-acct-1", "kind": "account", "label": "6222"},
        ],
    }
    graph = {"nodes": [{"id": "node-acct-1"}], "edges": [], "truncated": False}
    mock_mcp.expand_neighborhood.return_value = graph

    out = await mcp_call_node(_base_state(query_type="account_info"))

    mock_mcp.expand_neighborhood.assert_awaited_once_with(
        "case-1",
        node_id="node-acct-1",
        max_hops=0,
        sub="analyst_david",
        tenant="bank-hk-01",
        run_id="run-test",
    )
    assert out["result"] == graph
    assert out["mcp_tool"] == "expand_neighborhood"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_account_info_no_members_returns_empty_graph(mock_mcp):
    mock_mcp.get_case_brief.return_value = {
        "case_id": "case-1",
        "state": "pending",
        "evidence": [],
        "members": [],
    }

    out = await mcp_call_node(_base_state(query_type="account_info"))

    mock_mcp.expand_neighborhood.assert_not_awaited()
    assert out["result"] == {"nodes": [], "edges": [], "truncated": False}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unknown_query_type_sets_error(mock_mcp):
    out = await mcp_call_node(_base_state(query_type="nope"))  # type: ignore[arg-type]

    assert out["result"] is None
    assert "Unknown query_type" in (out["error"] or "")
    mock_mcp.get_case_brief.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_mcp_error_surfaces_in_state(mock_mcp):
    from services.mcp_client import MCPToolError

    mock_mcp.get_case_brief.side_effect = MCPToolError("case missing", code=-32603)

    out = await mcp_call_node(_base_state(query_type="case_brief"))

    assert out["result"] is None
    assert "MCPToolError" in (out["error"] or "")
    assert "case missing" in (out["error"] or "")