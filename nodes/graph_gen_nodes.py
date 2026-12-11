"""GraphGen nodes — expand, process (rules), render_spec; no LLM (M5.1)."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Callable

from langgraph.graph import END

from models.states import GraphGenState
from services.graph_rules import aggregate_edges, build_render_spec, merge_neighborhoods
from services.mcp_client import MCPClient, MCPError
from utils.parallel import parallel_mcp_calls

logger = logging.getLogger(__name__)

DEFAULT_SUB = "analyst_david"
DEFAULT_TENANT = "bank-hk-01"
MAX_ACCOUNT_SEEDS = 8

McpClientFactory = Callable[[], MCPClient]

_client_factory: McpClientFactory = MCPClient


def set_mcp_client_factory(factory: McpClientFactory) -> None:
    global _client_factory
    _client_factory = factory


def reset_mcp_client_factory() -> None:
    global _client_factory
    _client_factory = MCPClient


def _delegation_ctx(state: GraphGenState) -> dict[str, Any]:
    ctx: dict[str, Any] = {
        "sub": state.get("sub") or DEFAULT_SUB,
        "tenant": state.get("tenant") or DEFAULT_TENANT,
    }
    run_id = state.get("run_id")
    if run_id:
        ctx["run_id"] = run_id
    return ctx


def _account_member_ids(members: list[Any]) -> list[str]:
    out: list[str] = []
    for member in members:
        if not isinstance(member, dict) or not member.get("id"):
            continue
        kind = (member.get("kind") or "").lower()
        if "account" in kind:
            out.append(str(member["id"]))
            if len(out) >= MAX_ACCOUNT_SEEDS:
                break
    return out


def _explicit_seeds(state: GraphGenState) -> list[str]:
    node_id = state.get("node_id")
    node_ids = state.get("node_ids") or []
    if node_id:
        return [str(node_id)]
    return [str(item) for item in node_ids[:MAX_ACCOUNT_SEEDS]]


async def resolve_seeds(state: GraphGenState) -> dict[str, Any]:
    """Choose expand seeds. Does not call expand_neighborhood."""
    started = time.perf_counter()
    metadata = dict(state.get("metadata") or {})
    metadata.setdefault("cache", "skipped")
    explicit = _explicit_seeds(state)
    if explicit:
        elapsed = (time.perf_counter() - started) * 1000
        metadata["latency_ms"] = round(elapsed, 2)
        return {"seeds": explicit, "error": None, "metadata": metadata}

    client = _client_factory()
    try:
        brief = await client.get_case_brief(state["case_id"], **_delegation_ctx(state))
    except MCPError as exc:
        elapsed = (time.perf_counter() - started) * 1000
        metadata["latency_ms"] = round(elapsed, 2)
        logger.warning("GraphGen seed resolve failed: %s", exc.message)
        return {
            "error": f"{type(exc).__name__}: {exc.message}",
            "metadata": metadata,
        }
    finally:
        await client.aclose()

    members = brief.get("members") or []
    if not isinstance(members, list):
        members = []
    seeds = _account_member_ids(members)
    if not seeds and members and isinstance(members[0], dict) and members[0].get("id"):
        seeds = [str(members[0]["id"])]
    elapsed = (time.perf_counter() - started) * 1000
    metadata["latency_ms"] = round(elapsed, 2)
    if not seeds:
        return {
            "seeds": [],
            "neighborhoods": [],
            "graph_raw": {"nodes": [], "edges": [], "truncated": False},
            "error": None,
            "metadata": metadata,
        }
    return {"seeds": seeds, "error": None, "metadata": metadata}


async def expand(state: GraphGenState) -> dict[str, Any]:
    """Call expand_neighborhood once per seed. Seeds must already be resolved."""
    started = time.perf_counter()
    metadata = dict(state.get("metadata") or {})
    metadata.setdefault("cache", "skipped")
    seeds = [str(item) for item in (state.get("seeds") or [])]
    max_hops = int(state.get("max_hops") or 2)
    ctx = _delegation_ctx(state)
    client = _client_factory()
    neighborhoods: list[dict[str, Any] | None] = []
    try:
        calls = [
            (
                client.expand_neighborhood,
                {
                    "case_id": state["case_id"],
                    "node_id": seed,
                    "max_hops": max_hops,
                    **ctx,
                },
            )
            for seed in seeds
        ]
        results = await parallel_mcp_calls(calls)
        mcp_errors: list[str] = []
        for item in results:
            if isinstance(item, BaseException):
                mcp_errors.append(f"{type(item).__name__}: {item}")
                neighborhoods.append(None)
            else:
                neighborhoods.append(item)

        if mcp_errors:
            metadata["mcp_errors"] = mcp_errors
            metadata["partial"] = any(item is not None for item in neighborhoods)

        successes = [item for item in neighborhoods if item is not None]
        elapsed = (time.perf_counter() - started) * 1000
        metadata["latency_ms"] = round(elapsed, 2)
        if not successes:
            err_join = "; ".join(mcp_errors) if mcp_errors else "expand_neighborhood failed"
            return {
                "seeds": seeds,
                "neighborhoods": neighborhoods,
                "error": err_join,
                "metadata": metadata,
            }

        merged, conflicts = merge_neighborhoods(neighborhoods)
        if conflicts:
            metadata["node_conflicts"] = conflicts
        return {
            "seeds": seeds,
            "neighborhoods": neighborhoods,
            "graph_raw": merged,
            "error": None,
            "metadata": metadata,
        }
    finally:
        await client.aclose()


async def expand_node(state: GraphGenState) -> dict[str, Any]:
    """Resolve seeds then expand. Unit tests call this as one step."""
    resolved = await resolve_seeds(state)
    if resolved.get("error") or not resolved.get("seeds"):
        return resolved
    expanded = await expand({**state, **resolved})
    return {**resolved, **expanded}


def route_after_seeds(state: GraphGenState) -> str:
    if state.get("error"):
        return END
    if not state.get("seeds"):
        return "aggregate"
    return "expand"


async def process_node(state: GraphGenState) -> dict[str, Any]:
    """Apply edge aggregation rules to graph_raw."""
    started = time.perf_counter()
    metadata = dict(state.get("metadata") or {})

    graph_raw = state.get("graph_raw")
    if not graph_raw:
        graph_raw = {"nodes": [], "edges": [], "truncated": False}

    aggregates = aggregate_edges(graph_raw)
    elapsed = (time.perf_counter() - started) * 1000
    metadata["latency_ms"] = round(elapsed, 2)
    return {
        "graph_raw": graph_raw,
        "aggregates": aggregates,
        "metadata": metadata,
    }


async def render_spec_node(state: GraphGenState) -> dict[str, Any]:
    """Build frontend render_spec from graph_raw + aggregates."""
    started = time.perf_counter()
    metadata = dict(state.get("metadata") or {})
    graph_raw = state.get("graph_raw") or {"nodes": [], "edges": [], "truncated": False}
    aggregates = state.get("aggregates") or {}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    render_spec = build_render_spec(
        graph_raw,
        aggregates,
        now=now,
        case_id=state["case_id"],
    )
    elapsed = (time.perf_counter() - started) * 1000
    metadata["latency_ms"] = round(elapsed, 2)
    return {
        "render_spec": render_spec,
        "error": None,
        "metadata": metadata,
    }


def route_after_expand(state: GraphGenState) -> str:
    if state.get("error"):
        return END
    return "aggregate"