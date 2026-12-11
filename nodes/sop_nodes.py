"""SOP execution graph nodes — load template and run MCP steps (M6, no LLM)."""

from __future__ import annotations

import logging
import time
from typing import Any, Awaitable, Callable, Optional

from core.database import get_db_session
from models.sop import SOPTemplate
from models.states import SOPExecutionState
from services.mcp_client import MCPClient, MCPError
from services.sop_schema import (
    SOPNotFoundError,
    SOPParamError,
    SOPSchemaError,
    merge_and_project_step_params,
    normalize_sop_steps,
    summarize_execution,
    validate_request_params,
)
from services.sop_service import SOPService
from services.sop_skills import run_skill

logger = logging.getLogger(__name__)

DEFAULT_SUB = "analyst_david"
DEFAULT_TENANT = "bank-hk-01"

McpClientFactory = Callable[[], MCPClient]
TemplateFetcher = Callable[[str], Awaitable[Optional[SOPTemplate]]]

_client_factory: McpClientFactory = MCPClient
_template_fetcher: Optional[TemplateFetcher] = None


def set_mcp_client_factory(factory: McpClientFactory) -> None:
    global _client_factory
    _client_factory = factory


def reset_mcp_client_factory() -> None:
    global _client_factory
    _client_factory = MCPClient


def set_sop_template_fetcher(fetcher: Optional[TemplateFetcher]) -> None:
    global _template_fetcher
    _template_fetcher = fetcher


def reset_sop_template_fetcher() -> None:
    global _template_fetcher
    _template_fetcher = None


async def _fetch_template(sop_id: str) -> Optional[SOPTemplate]:
    if _template_fetcher is not None:
        return await _template_fetcher(sop_id)
    async with get_db_session() as db:
        return await SOPService(db).get_sop_template(sop_id)


def _delegation_ctx(state: SOPExecutionState) -> dict[str, Any]:
    ctx: dict[str, Any] = {
        "sub": state.get("sub") or DEFAULT_SUB,
        "tenant": state.get("tenant") or DEFAULT_TENANT,
    }
    run_id = state.get("run_id")
    if run_id:
        ctx["run_id"] = run_id
    return ctx


async def load_sop(state: SOPExecutionState) -> dict[str, Any]:
    sop_id = state["sop_id"]
    request_params = dict(state.get("params") or {})

    row = await _fetch_template(sop_id)
    if row is None:
        return {
            "status": "failed",
            "error_type": SOPNotFoundError,
            "error": f"SOP not found: {sop_id}",
            "sop_steps": None,
            "domain_id": None,
            "sop_name": None,
            "version": None,
            "total_steps": 0,
            "current_step": 0,
            "step_results": [],
            "completed_steps": 0,
            "final_output": None,
        }

    normalized, schema_err = normalize_sop_steps(row.sop_steps)
    if schema_err:
        return {
            "status": "failed",
            "error_type": SOPSchemaError,
            "error": schema_err,
            "sop_steps": None,
            "domain_id": row.domain_id,
            "sop_name": row.sop_name,
            "version": row.version,
            "total_steps": 0,
            "current_step": 0,
            "step_results": [],
            "completed_steps": 0,
            "final_output": None,
        }

    param_err = validate_request_params(request_params, normalized)
    if param_err:
        return {
            "status": "failed",
            "error_type": SOPParamError,
            "error": param_err,
            "sop_steps": None,
            "domain_id": row.domain_id,
            "sop_name": row.sop_name,
            "version": row.version,
            "total_steps": 0,
            "current_step": 0,
            "step_results": [],
            "completed_steps": 0,
            "final_output": None,
        }

    return {
        "status": "loaded",
        "error": None,
        "error_type": None,
        "domain_id": row.domain_id,
        "sop_name": row.sop_name,
        "version": row.version,
        "sop_steps": normalized,
        "total_steps": len(normalized),
        "current_step": 0,
        "step_results": [],
        "completed_steps": 0,
        "final_output": None,
    }


async def execute_steps(state: SOPExecutionState) -> dict[str, Any]:
    if state.get("status") == "failed" or state.get("error"):
        return {}

    steps = state.get("sop_steps") or []
    if not steps:
        return {}

    started = time.perf_counter()
    case_id = state["case_id"]
    request_params = dict(state.get("params") or {})
    ctx = _delegation_ctx(state)
    client = _client_factory()

    metadata = dict(state.get("metadata") or {})
    metadata["cache"] = "skipped"

    step_results: list[dict[str, Any]] = []
    stop = False

    try:
        for index, step in enumerate(steps):
            if stop:
                step_results.append(
                    {
                        "step_index": index,
                        "skill": step["skill"],
                        "status": "skipped",
                        "params": None,
                        "result": None,
                        "error": None,
                        "error_type": None,
                    }
                )
                continue

            skill = step["skill"]
            projected, param_err = merge_and_project_step_params(
                skill=skill,
                step_params=step.get("params") or {},
                request_params=request_params,
                case_id=case_id,
            )
            if param_err:
                step_results.append(
                    {
                        "step_index": index,
                        "skill": skill,
                        "status": "failed",
                        "params": projected,
                        "result": None,
                        "error": param_err,
                        "error_type": SOPParamError,
                    }
                )
                if step.get("stop_on_error"):
                    stop = True
                continue

            try:
                result = await run_skill(
                    skill,
                    case_id=case_id,
                    projected=projected or {},
                    client=client,
                    ctx=ctx,
                )
                step_results.append(
                    {
                        "step_index": index,
                        "skill": skill,
                        "status": "success",
                        "params": projected,
                        "result": result,
                        "error": None,
                        "error_type": None,
                    }
                )
            except MCPError as exc:
                step_results.append(
                    {
                        "step_index": index,
                        "skill": skill,
                        "status": "failed",
                        "params": projected,
                        "result": None,
                        "error": f"{type(exc).__name__}: {exc.message}",
                        "error_type": type(exc).__name__,
                    }
                )
                if step.get("stop_on_error"):
                    stop = True
            except Exception as exc:  # noqa: BLE001
                step_results.append(
                    {
                        "step_index": index,
                        "skill": skill,
                        "status": "failed",
                        "params": projected,
                        "result": None,
                        "error": f"{type(exc).__name__}: {exc}",
                        "error_type": type(exc).__name__,
                    }
                )
                if step.get("stop_on_error"):
                    stop = True
    finally:
        await client.aclose()

    summary = summarize_execution(step_results)
    metadata["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)

    return {
        **summary,
        "step_results": step_results,
        "metadata": metadata,
    }