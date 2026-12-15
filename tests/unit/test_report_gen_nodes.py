"""Unit tests: ReportGen MCP fan-out and the single LLM call."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from nodes import report_gen_nodes
from nodes.report_gen_nodes import (
    mcp_parallel,
    memory_recall,
    reasoning,
    route_after_memory,
)
from services.embedding_service import reset_embedder, set_embedder
from services.llm.providers import LLMCompletionResult
from services.llm.router import TaskComplexity


@pytest.fixture(autouse=True)
def _memory_disabled(monkeypatch):
    """Existing Report tests stay on the stub path."""
    monkeypatch.setattr(
        report_gen_nodes,
        "get_settings",
        lambda: SimpleNamespace(enable_memory=False),
    )
    yield
    reset_embedder()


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


class _Session:
    async def __aenter__(self):
        return object()

    async def __aexit__(self, exc_type, exc, tb):
        return False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_memory_recall_disabled_does_not_embed_or_open_db(monkeypatch):
    async def _embed(_text: str) -> list[float]:
        raise AssertionError("embed")

    def _db():
        raise AssertionError("db")

    set_embedder(_embed)
    monkeypatch.setattr(report_gen_nodes, "get_db_session", _db)
    original = {"cache": "skipped"}
    out = await memory_recall(_state(metadata=original))

    assert out["retrieved_memory"] == []
    assert out["metadata"]["memory"] == "stub"
    assert out["metadata"]["cache"] == "skipped"
    assert "memory" not in original


@pytest.mark.unit
@pytest.mark.asyncio
async def test_memory_recall_enabled_merges_case_then_user(monkeypatch):
    calls = []

    class _Service:
        def __init__(self, db):
            self.db = db

        async def search(self, query, scope_type, scope_id, limit=10, min_similarity=0.7):
            calls.append((query, scope_type, scope_id, limit))
            if scope_type == "case":
                return [
                    {"memory_id": f"mem_c{i}", "memory_fact": f"c{i}"} for i in range(6)
                ]
            return [
                {"memory_id": "mem_c0", "memory_fact": "dup"},
                {"memory_id": "mem_u1", "memory_fact": "u1"},
                {"memory_id": "mem_u2", "memory_fact": "u2"},
                {"memory_id": "mem_u3", "memory_fact": "u3"},
            ]

    async def _embed(_text: str) -> list[float]:
        raise AssertionError("embed")

    set_embedder(_embed)
    monkeypatch.setattr(
        report_gen_nodes,
        "get_settings",
        lambda: SimpleNamespace(enable_memory=True),
    )
    monkeypatch.setattr(report_gen_nodes, "MemoryService", _Service)
    monkeypatch.setattr(report_gen_nodes, "get_db_session", lambda: _Session())

    out = await memory_recall(
        _state(case_id="case-9", sub="analyst_david", metadata={"latency_ms": 3})
    )

    assert calls == [
        ("case-9", "case", "case-9", 8),
        ("case-9", "user", "analyst_david", 8),
    ]
    assert [item["memory_id"] for item in out["retrieved_memory"]] == [
        "mem_c0",
        "mem_c1",
        "mem_c2",
        "mem_c3",
        "mem_c4",
        "mem_c5",
        "mem_u1",
        "mem_u2",
    ]
    assert out["metadata"]["memory"] == "recalled"
    assert out["metadata"]["cache"] == "skipped"
    assert out["metadata"]["latency_ms"] == 3


@pytest.mark.unit
@pytest.mark.asyncio
async def test_memory_recall_enabled_skips_blank_user(monkeypatch):
    calls = []

    class _Service:
        def __init__(self, db):
            pass

        async def search(self, query, scope_type, scope_id, limit=10, min_similarity=0.7):
            calls.append(scope_type)
            return [{"memory_id": "mem_c0", "memory_fact": "c"}]

    monkeypatch.setattr(
        report_gen_nodes,
        "get_settings",
        lambda: SimpleNamespace(enable_memory=True),
    )
    monkeypatch.setattr(report_gen_nodes, "MemoryService", _Service)
    monkeypatch.setattr(report_gen_nodes, "get_db_session", lambda: _Session())

    out = await memory_recall(_state(sub="  "))

    assert calls == ["case"]
    assert out["retrieved_memory"] == [{"memory_id": "mem_c0", "memory_fact": "c"}]
    assert out["metadata"]["memory"] == "recalled"
