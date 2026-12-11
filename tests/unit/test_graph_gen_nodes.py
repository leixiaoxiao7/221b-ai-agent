"""Unit tests: GraphGen nodes (mocked MCP, no LLM)."""

import ast
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from nodes import graph_gen_nodes
from nodes.graph_gen_nodes import (
    expand_node,
    process_node,
    render_spec_node,
    reset_mcp_client_factory,
    set_mcp_client_factory,
)
from nodes import quick_query_nodes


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
        "sub": "analyst_david",
        "tenant": "bank-hk-01",
        "run_id": "run-test",
        "max_hops": 2,
        "metadata": {"cache": "skipped"},
    }
    state.update(overrides)
    return state


@pytest.mark.unit
def test_no_llm_imports_in_graph_gen_modules():
    root = Path(__file__).resolve().parents[2]
    for rel in (
        "nodes/graph_gen_nodes.py",
        "graphs/graph_generation_graph.py",
        "services/graph_rules.py",
        "api/graph.py",
    ):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "llm" not in alias.name.lower(), rel
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "llm" not in node.module.lower(), rel


@pytest.mark.unit
def test_mcp_factories_are_independent():
    a = object()
    b = object()
    quick_query_nodes.set_mcp_client_factory(lambda: a)  # type: ignore[arg-type]
    graph_gen_nodes.set_mcp_client_factory(lambda: b)  # type: ignore[arg-type]
    assert quick_query_nodes._client_factory() is a
    assert graph_gen_nodes._client_factory() is b
    quick_query_nodes.reset_mcp_client_factory()
    graph_gen_nodes.reset_mcp_client_factory()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_expand_with_node_id_calls_neighborhood(mock_mcp):
    graph = {
        "nodes": [{"id": "acct:1", "kind": "account", "label": "1"}],
        "edges": [{"id": "t1", "kind": "transacted", "from": "acct:1", "to": "acct:2"}],
        "truncated": False,
    }
    mock_mcp.expand_neighborhood.return_value = graph

    out = await expand_node(_base_state(node_id="acct:1"))

    mock_mcp.get_case_brief.assert_not_awaited()
    mock_mcp.expand_neighborhood.assert_awaited_once_with(
        case_id="case-1",
        node_id="acct:1",
        max_hops=2,
        sub="analyst_david",
        tenant="bank-hk-01",
        run_id="run-test",
    )
    assert out["graph_raw"]["edges"][0]["from"] == "acct:1"
    assert out["error"] is None
    mock_mcp.aclose.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_expand_resolves_account_members_from_brief(mock_mcp):
    mock_mcp.get_case_brief.return_value = {
        "case_id": "case-1",
        "state": "running",
        "evidence": [],
        "members": [
            {"id": "subj", "kind": "subject", "label": "S"},
            {"id": "acct:9", "kind": "account", "label": "9"},
        ],
    }
    mock_mcp.expand_neighborhood.return_value = {"nodes": [], "edges": [], "truncated": False}

    await expand_node(_base_state())

    mock_mcp.expand_neighborhood.assert_awaited_once()
    call_kw = mock_mcp.expand_neighborhood.await_args.kwargs
    assert call_kw["node_id"] == "acct:9"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_expand_empty_members_empty_graph_success(mock_mcp):
    mock_mcp.get_case_brief.return_value = {
        "case_id": "case-1",
        "state": "pending",
        "evidence": [],
        "members": [],
    }

    out = await expand_node(_base_state())

    mock_mcp.expand_neighborhood.assert_not_awaited()
    assert out["graph_raw"] == {"nodes": [], "edges": [], "truncated": False}
    assert out["error"] is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_expand_partial_failure_continues(mock_mcp):
    mock_mcp.expand_neighborhood.side_effect = [
        {"nodes": [{"id": "a", "kind": "account", "label": "A"}], "edges": [], "truncated": False},
        RuntimeError("down"),
    ]

    out = await expand_node(_base_state(node_ids=["a", "b"]))

    assert out["error"] is None
    assert out["graph_raw"]["nodes"]
    assert out["metadata"].get("partial") is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_expand_all_fail_sets_error(mock_mcp):
    from services.mcp_client import MCPToolError

    mock_mcp.expand_neighborhood.side_effect = MCPToolError("x", code=-32603)

    out = await expand_node(_base_state(node_id="acct:1"))

    assert out.get("render_spec") is None
    assert out["error"] is not None
    assert "MCPToolError" in out["error"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_process_and_render_pipeline():
    state = {
        **_base_state(),
        "graph_raw": {
            "nodes": [
                {"id": "acct:1", "kind": "account", "label": "1"},
                {"id": "acct:2", "kind": "account", "label": "2"},
            ],
            "edges": [
                {
                    "id": "txn:1",
                    "kind": "transacted",
                    "from": "acct:1",
                    "to": "acct:2",
                    "amount_minor": 150000,
                    "currency": "HKD",
                }
            ],
            "truncated": False,
        },
    }
    proc = await process_node(state)
    state.update(proc)
    rendered = await render_spec_node(state)

    spec = rendered["render_spec"]
    assert spec["view"]["edges"][0]["from"] == "acct:1"
    assert spec["view"]["edges"][0]["to"] == "acct:2"
    assert spec["key_paths"][0]["total_amount"] == "HKD 1,500.00"