"""ReportGen nodes: parallel MCP, memory recall, one LLM call, citation check."""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable

from langgraph.graph import END

from config.settings import get_settings
from core.database import get_db_session
from models.states import ReportGenState
from services.llm.router import LLMRouter, TaskComplexity
from services.mcp_client import MCPClient
from services.memory_service import MemoryService
from utils.parallel import parallel_mcp_calls
from utils.prompts import build_report_messages

logger = logging.getLogger(__name__)

CITATION_RE = re.compile(r"\[([^\[\]\s]+)\]")

McpClientFactory = Callable[[], MCPClient]
RouterFactory = Callable[[], LLMRouter]

_client_factory: McpClientFactory = MCPClient
_router_factory: RouterFactory | None = None


def set_mcp_client_factory(factory: McpClientFactory) -> None:
    global _client_factory
    _client_factory = factory


def reset_mcp_client_factory() -> None:
    global _client_factory
    _client_factory = MCPClient


def set_llm_router_factory(factory: RouterFactory) -> None:
    global _router_factory
    _router_factory = factory


def reset_llm_router_factory() -> None:
    global _router_factory
    _router_factory = None


def _router() -> LLMRouter:
    if _router_factory is not None:
        return _router_factory()
    from config.settings import get_settings

    return LLMRouter(get_settings())


def _ctx(state: ReportGenState) -> dict[str, Any]:
    ctx: dict[str, Any] = {
        "sub": state.get("sub") or "analyst_david",
        "tenant": state.get("tenant") or "bank-hk-01",
    }
    if state.get("run_id"):
        ctx["run_id"] = state["run_id"]
    return ctx


def normalize_from_account(value: str) -> str:
    if value.startswith("acct:"):
        return value[len("acct:") :]
    return value


def _trace_kwargs(state: ReportGenState, ctx: dict[str, Any]) -> dict[str, Any] | None:
    account = state.get("from_account")
    since = state.get("since")
    until = state.get("until")
    if not account or not since or not until:
        return None
    kwargs: dict[str, Any] = {
        "case_id": state["case_id"],
        "from_account": normalize_from_account(str(account)),
        "since": since,
        "until": until,
        **ctx,
    }
    if state.get("to_account"):
        kwargs["to_account"] = state["to_account"]
    if state.get("min_amount_minor") is not None:
        kwargs["min_amount_minor"] = state["min_amount_minor"]
    if state.get("trace_max_hops") is not None:
        kwargs["max_hops"] = state["trace_max_hops"]
    if state.get("trace_max_paths") is not None:
        kwargs["max_paths"] = state["trace_max_paths"]
    return kwargs


def evidence_ids(case_brief: dict[str, Any] | None) -> set[str]:
    if not isinstance(case_brief, dict):
        return set()
    evidence = case_brief.get("evidence")
    if not isinstance(evidence, list):
        return set()
    return {str(item["id"]) for item in evidence if isinstance(item, dict) and item.get("id")}


def extract_citations(markdown: str, allowed: set[str]) -> tuple[list[str], list[str]]:
    seen_valid: list[str] = []
    seen_invalid: list[str] = []
    valid_set: set[str] = set()
    invalid_set: set[str] = set()
    for match in CITATION_RE.findall(markdown or ""):
        if match in allowed:
            if match not in valid_set:
                valid_set.add(match)
                seen_valid.append(match)
        elif match not in invalid_set:
            invalid_set.add(match)
            seen_invalid.append(match)
    return seen_valid, seen_invalid


async def mcp_parallel(state: ReportGenState) -> dict[str, Any]:
    started = time.perf_counter()
    metadata = dict(state.get("metadata") or {})
    metadata["cache"] = "skipped"
    ctx = _ctx(state)
    case_id = state["case_id"]
    expand_kwargs: dict[str, Any] = {
        "case_id": case_id,
        "max_hops": int(state.get("max_hops") or 2),
        **ctx,
    }
    if state.get("node_id"):
        expand_kwargs["node_id"] = state["node_id"]
    trace_kwargs = _trace_kwargs(state, ctx)
    client = _client_factory()
    calls: list[tuple[Any, dict[str, Any]]] = [
        (client.get_case_brief, {"case_id": case_id, **ctx}),
        (client.expand_neighborhood, expand_kwargs),
    ]
    if trace_kwargs is not None:
        calls.append((client.trace_funds, trace_kwargs))

    try:
        results = await parallel_mcp_calls(calls)
    finally:
        await client.aclose()

    elapsed = (time.perf_counter() - started) * 1000
    metadata["latency_ms"] = round(elapsed, 2)
    mcp_errors: list[str] = []
    brief = results[0]
    graph = results[1]
    out: dict[str, Any] = {
        "case_brief": None,
        "graph_data": None,
        "fund_trace": None,
        "mcp_errors": mcp_errors,
        "metadata": metadata,
        "error": None,
    }
    if isinstance(brief, BaseException):
        out["error"] = f"get_case_brief failed: {brief}"
    else:
        out["case_brief"] = brief
    if isinstance(graph, BaseException):
        mcp_errors.append(f"{type(graph).__name__}: {graph}")
    else:
        out["graph_data"] = graph
    if len(results) > 2:
        trace = results[2]
        if isinstance(trace, BaseException):
            mcp_errors.append(f"{type(trace).__name__}: {trace}")
        else:
            out["fund_trace"] = trace
    return out


_REPORT_MEMORY_LIMIT = 8


def _merge_memories(batches: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for batch in batches:
        for item in batch:
            if not isinstance(item, dict):
                continue
            memory_id = item.get("memory_id")
            if not memory_id:
                continue
            key = str(memory_id)
            if key in seen:
                continue
            seen.add(key)
            merged.append(item)
            if len(merged) >= _REPORT_MEMORY_LIMIT:
                return merged
    return merged


async def memory_recall(state: ReportGenState) -> dict[str, Any]:
    metadata = dict(state.get("metadata") or {})
    if not get_settings().enable_memory:
        metadata["memory"] = "stub"
        metadata.setdefault("cache", "skipped")
        return {"retrieved_memory": [], "metadata": metadata}

    metadata.setdefault("cache", "skipped")
    case_id = state["case_id"]
    # Recall by case id only. Do not synthesize a chatbot query.
    async with get_db_session() as db:
        service = MemoryService(db)
        batches = [
            await service.search(
                case_id,
                "case",
                case_id,
                limit=_REPORT_MEMORY_LIMIT,
            )
        ]
        sub = state.get("sub")
        if isinstance(sub, str) and sub.strip():
            batches.append(
                await service.search(
                    case_id,
                    "user",
                    sub.strip(),
                    limit=_REPORT_MEMORY_LIMIT,
                )
            )
    metadata["memory"] = "recalled"
    return {"retrieved_memory": _merge_memories(batches), "metadata": metadata}


def route_after_memory(state: ReportGenState) -> str:
    if state.get("error"):
        return END
    return "reasoning"


async def reasoning(state: ReportGenState) -> dict[str, Any]:
    started = time.perf_counter()
    metadata = dict(state.get("metadata") or {})
    metadata.setdefault("cache", "skipped")
    router = _router()
    result = await router.call_with_fallback(
        build_report_messages(state),
        task_type="report",
        complexity=TaskComplexity.COMPLEX,
        temperature=0.3,
        max_tokens=4096,
    )
    elapsed = (time.perf_counter() - started) * 1000
    metadata["latency_ms"] = round(elapsed, 2)
    return {
        "report_markdown": result.content,
        "llm_provider": result.provider,
        "llm_model": result.model,
        "error": None,
        "metadata": metadata,
    }


async def safety_check(state: ReportGenState) -> dict[str, Any]:
    started = time.perf_counter()
    metadata = dict(state.get("metadata") or {})
    metadata.setdefault("cache", "skipped")
    markdown = state.get("report_markdown") or ""
    valid, invalid = extract_citations(markdown, evidence_ids(state.get("case_brief")))
    elapsed = (time.perf_counter() - started) * 1000
    metadata["latency_ms"] = round(elapsed, 2)
    return {
        "evidence_citations": valid,
        "invalid_citations": invalid,
        "report_markdown": markdown,
        "metadata": metadata,
    }
