"""QuickQuery graph nodes — direct MCP calls, no LLM (M4)."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional

from models.states import QuickQueryState
from services.mcp_client import MCPClient, MCPError

logger = logging.getLogger(__name__)

DEFAULT_SUB = "analyst_david"
DEFAULT_TENANT = "bank-hk-01"

McpClientFactory = Callable[[], MCPClient]

_client_factory: McpClientFactory = MCPClient


def set_mcp_client_factory(factory: McpClientFactory) -> None:
    """Override MCP client construction in tests."""
    global _client_factory
    _client_factory = factory


def reset_mcp_client_factory() -> None:
    global _client_factory
    _client_factory = MCPClient


def _delegation_ctx(state: QuickQueryState) -> dict[str, Any]:
    """Kwargs for MCPClient tool helpers (case_id is passed positionally)."""
    ctx: dict[str, Any] = {
        "sub": state.get("sub") or DEFAULT_SUB,
        "tenant": state.get("tenant") or DEFAULT_TENANT,
    }
    run_id = state.get("run_id")
    if run_id:
        ctx["run_id"] = run_id
    return ctx


def _pick_neighborhood_center(members: list[dict[str, Any]]) -> Optional[str]:
    for member in members:
        kind = (member.get("kind") or "").lower()
        if "account" in kind:
            return str(member["id"])
    if members:
        return str(members[0]["id"])
    return None


async def mcp_call_node(state: QuickQueryState) -> dict[str, Any]:
    """Run one MCP tool chain for ``query_type`` and update state fields."""
    started = time.perf_counter()
    case_id = state["case_id"]
    query_type = state.get("query_type")
    ctx = _delegation_ctx(state)
    client = _client_factory()

    metadata = dict(state.get("metadata") or {})
    metadata["cache"] = "skipped"

    if query_type not in ("case_brief", "evidence_list", "account_info"):
        elapsed = (time.perf_counter() - started) * 1000
        metadata["latency_ms"] = round(elapsed, 2)
        return {
            "error": f"Unknown query_type: {query_type!r}",
            "result": None,
            "metadata": metadata,
        }

    try:
        if query_type == "case_brief":
            mcp_tool = "get_case_brief"
            mcp_params: dict[str, Any] = {"case_id": case_id}
            result = await client.get_case_brief(case_id, **ctx)

        elif query_type == "evidence_list":
            mcp_tool = "get_case_brief"
            mcp_params = {"case_id": case_id}
            brief = await client.get_case_brief(case_id, **ctx)
            evidence = brief.get("evidence") or []
            if not isinstance(evidence, list):
                evidence = []
            result = {
                "evidence": evidence,
                "evidence_count": len(evidence),
            }

        else:  # account_info
            mcp_tool = "expand_neighborhood"
            brief = await client.get_case_brief(case_id, **ctx)
            members = brief.get("members") or []
            if not isinstance(members, list):
                members = []
            node_id = _pick_neighborhood_center(members)
            mcp_params = {"case_id": case_id, "max_hops": 0}
            if node_id is not None:
                mcp_params["node_id"] = node_id
                result = await client.expand_neighborhood(
                    case_id,
                    node_id=node_id,
                    max_hops=0,
                    **ctx,
                )
            else:
                result = {"nodes": [], "edges": [], "truncated": False}

        elapsed = (time.perf_counter() - started) * 1000
        metadata["latency_ms"] = round(elapsed, 2)
        return {
            "mcp_tool": mcp_tool,
            "mcp_params": mcp_params,
            "result": result,
            "error": None,
            "metadata": metadata,
        }

    except MCPError as exc:
        elapsed = (time.perf_counter() - started) * 1000
        metadata["latency_ms"] = round(elapsed, 2)
        logger.warning("QuickQuery MCP failed: %s", exc.message)
        return {
            "result": None,
            "error": f"{type(exc).__name__}: {exc.message}",
            "metadata": metadata,
        }
    except Exception as exc:  # noqa: BLE001 — surface unexpected errors in state
        elapsed = (time.perf_counter() - started) * 1000
        metadata["latency_ms"] = round(elapsed, 2)
        logger.exception("QuickQuery node failed")
        return {
            "result": None,
            "error": f"{type(exc).__name__}: {exc}",
            "metadata": metadata,
        }
    finally:
        await client.aclose()