"""Invoke MCP tools for a normalized SOP skill (M6)."""

from __future__ import annotations

from typing import Any

from services.mcp_client import MCPClient


async def run_skill(
    skill: str,
    *,
    case_id: str,
    projected: dict[str, Any],
    client: MCPClient,
    ctx: dict[str, Any],
) -> dict[str, Any]:
    """Call the MCP client method mapped from ``skill``."""
    if skill == "get_case_brief":
        return await client.get_case_brief(case_id, **ctx)

    if skill == "expand_neighborhood":
        kwargs: dict[str, Any] = {}
        if "node_id" in projected:
            kwargs["node_id"] = projected["node_id"]
        if "max_hops" in projected:
            kwargs["max_hops"] = projected["max_hops"]
        return await client.expand_neighborhood(case_id, **kwargs, **ctx)

    if skill == "trace_funds":
        return await client.trace_funds(
            case_id,
            str(projected["from_account"]),
            str(projected["since"]),
            str(projected["until"]),
            to_account=projected.get("to_account"),
            min_amount_minor=projected.get("min_amount_minor"),
            max_hops=projected.get("max_hops"),
            max_paths=projected.get("max_paths"),
            **ctx,
        )

    if skill == "radix_search":
        return await client.radix_search(
            case_id,
            str(projected["name"]),
            list(projected["kinds"]),
            name_lang=projected.get("name_lang"),
            **ctx,
        )

    raise ValueError(f"skill not allowed: {skill}")