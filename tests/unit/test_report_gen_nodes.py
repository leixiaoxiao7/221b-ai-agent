"""Unit tests: ReportGen MCP fan-out and the single LLM call."""

from unittest.mock import AsyncMock

import pytest

from nodes import report_gen_nodes
from nodes.report_gen_nodes import mcp_parallel, memory_recall, reasoning, route_after_memory
from services.llm.providers import LLMCompletionResult
from services.llm.router import TaskComplexity


@pytest.fixture
def mock_mcp():
    client = AsyncMock()
    client.aclose = AsyncMock()
    report_gen_nodes.set_mcp_client_factory(lambda: client)
    yield client
    report_gen_nodes.reset_mcp_client_factory()
    report_gen_nodes.reset_llm_router_factory()


def _state(**overrides):
    state = {
        "case_id": "case-1",
        "thread_id": "case-1",
        "sub": "analyst_david",
        "tenant": "bank-hk-01",
        "run_id": "run-1",
        "max_hops": 2,
        "metadata": {},
    }
    state.update(overrides)
    return state


@pytest.mark.unit
@pytest.mark.asyncio
async def test_without_trace_calls_brief_and_expand_only(mock_mcp, monkeypatch):
    seen: dict = {}

    async def fake_parallel(calls, **kwargs):
        seen["calls"] = calls
        return [{"evidence": []}, {"nodes": [], "edges": []}]

    monkeypatch.setattr(report_gen_nodes, "parallel_mcp_calls", fake_parallel)
    out = await mcp_parallel(_state())

    assert len(seen["calls"]) == 2
    assert seen["calls"][0][0] is mock_mcp.get_case_brief
    assert seen["calls"][1][0] is mock_mcp.expand_neighborhood
    assert all(call[0] is not mock_mcp.trace_funds for call in seen["calls"])
    assert out["fund_trace"] is None
    assert out["metadata"]["cache"] == "skipped"
    assert out["error"] is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_trace_strips_acct_prefix(mock_mcp, monkeypatch):
    seen: dict = {}

    async def fake_parallel(calls, **kwargs):
        seen["calls"] = calls
        return [{}, {}, {"paths": []}]

    monkeypatch.setattr(report_gen_nodes, "parallel_mcp_calls", fake_parallel)
    await mcp_parallel(
        _state(
            from_account="acct:6220001",
            since="2024-06-01T00:00:00Z",
            until="2024-06-15T00:00:00Z",
            trace_max_hops=4,
        )
    )

    assert len(seen["calls"]) == 3
    kwargs = seen["calls"][2][1]
    assert seen["calls"][2][0] is mock_mcp.trace_funds
    assert kwargs["from_account"] == "6220001"
    assert kwargs["since"] == "2024-06-01T00:00:00Z"
    assert kwargs["until"] == "2024-06-15T00:00:00Z"
    assert kwargs["max_hops"] == 4


@pytest.mark.unit
@pytest.mark.asyncio
async def test_expand_error_still_calls_llm_once(mock_mcp, monkeypatch):
    async def fake_parallel(calls, **kwargs):
        return [{"case_id": "case-1", "evidence": [{"id": "ev-1"}]}, RuntimeError("expand down")]

    monkeypatch.setattr(report_gen_nodes, "parallel_mcp_calls", fake_parallel)
    router = AsyncMock()
    router.call_with_fallback.return_value = LLMCompletionResult(
        content="## 案件概述",
        model="deepseek-chat",
        provider="deepseek",
    )
    report_gen_nodes.set_llm_router_factory(lambda: router)

    gathered = await mcp_parallel(_state())
    remembered = await memory_recall({**_state(), **gathered})
    assert route_after_memory({**gathered, **remembered}) == "reasoning"
    await reasoning({**_state(), **gathered, **remembered})

    router.call_with_fallback.assert_awaited_once()
    kwargs = router.call_with_fallback.await_args.kwargs
    assert kwargs["task_type"] == "report"
    assert kwargs["complexity"] == TaskComplexity.COMPLEX
    assert kwargs["temperature"] == 0.3
    assert gathered["mcp_errors"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_brief_error_skips_llm(mock_mcp, monkeypatch):
    async def fake_parallel(calls, **kwargs):
        return [RuntimeError("brief down"), {"nodes": []}]

    monkeypatch.setattr(report_gen_nodes, "parallel_mcp_calls", fake_parallel)
    router = AsyncMock()
    report_gen_nodes.set_llm_router_factory(lambda: router)

    gathered = await mcp_parallel(_state())
    remembered = await memory_recall({**_state(), **gathered})

    assert gathered["error"].startswith("get_case_brief failed:")
    assert remembered["retrieved_memory"] == []
    assert remembered["metadata"]["memory"] == "stub"
    assert remembered["metadata"]["cache"] == "skipped"
    from langgraph.graph import END

    assert route_after_memory({**gathered, **remembered}) == END
    router.call_with_fallback.assert_not_awaited()
