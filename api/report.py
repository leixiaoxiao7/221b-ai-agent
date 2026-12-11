"""POST /report/analysis — ReportGenerationGraph (M5.2)."""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.checkpointer import get_checkpoint_config
from graphs.report_generation_graph import get_compiled_report_generation_graph
from services.mcp_client import (
    MCPAuthError,
    MCPError,
    MCPHTTPError,
    MCPTransportError,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["report"])

_LANGS = {"zh-HK", "zh-CN", "en"}
_TRACE_WINDOW = timedelta(days=31)


class TraceRequest(BaseModel):
    from_account: Optional[str] = None
    since: Optional[str] = None
    until: Optional[str] = None
    to_account: Optional[str] = None
    min_amount_minor: Optional[int] = None
    max_hops: Optional[int] = None
    max_paths: Optional[int] = None


class ReportAnalysisRequest(BaseModel):
    case_id: str = Field(..., min_length=1)
    user_id: str = Field(default="analyst_david", min_length=1)
    tenant: str = Field(default="bank-hk-01", min_length=1)
    output_language: str = "zh-HK"
    node_id: Optional[str] = None
    max_hops: int = 2
    trace: Optional[TraceRequest] = None


class ReportAnalysisResponse(BaseModel):
    case_id: str
    thread_id: str
    report_type: str = "analysis"
    report_markdown: str = ""
    evidence_citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    retrieved_memory: list[Any] = Field(default_factory=list)
    llm: Optional[dict[str, Optional[str]]] = None
    mcp_errors: list[str] = Field(default_factory=list)
    error: Optional[str] = None
    elapsed_ms: int = 0


def _parse_rfc3339(value: str) -> datetime:
    text = value.replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _validate(request: ReportAnalysisRequest) -> None:
    if request.output_language not in _LANGS:
        raise HTTPException(
            status_code=400,
            detail="output_language must be zh-HK, zh-CN, or en",
        )
    if request.max_hops < 1 or request.max_hops > 3:
        raise HTTPException(status_code=400, detail="max_hops must be between 1 and 3")
    trace = request.trace
    if trace is None:
        return
    if not trace.from_account or not trace.since or not trace.until:
        raise HTTPException(
            status_code=400,
            detail="trace requires from_account, since, and until",
        )
    try:
        since = _parse_rfc3339(trace.since)
        until = _parse_rfc3339(trace.until)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="since and until must be RFC3339",
        ) from exc
    if until <= since:
        raise HTTPException(status_code=400, detail="until must be after since")
    if until - since > _TRACE_WINDOW:
        raise HTTPException(status_code=400, detail="trace window exceeds 31 days")
    if trace.max_hops is not None and (trace.max_hops < 1 or trace.max_hops > 6):
        raise HTTPException(
            status_code=400,
            detail="trace.max_hops must be between 1 and 6",
        )
    if trace.max_paths is not None and (trace.max_paths < 1 or trace.max_paths > 20):
        raise HTTPException(
            status_code=400,
            detail="trace.max_paths must be between 1 and 20",
        )
    if trace.min_amount_minor is not None and trace.min_amount_minor < 0:
        raise HTTPException(status_code=400, detail="min_amount_minor must be >= 0")


def _mcp_http_status(exc: MCPError) -> int:
    if isinstance(exc, MCPTransportError):
        return 504
    if isinstance(exc, (MCPAuthError, MCPHTTPError)):
        return 502
    return 502


@router.post("/report/analysis", response_model=ReportAnalysisResponse)
async def report_analysis(request: ReportAnalysisRequest) -> ReportAnalysisResponse:
    _validate(request)
    started = time.perf_counter()
    run_id = str(uuid.uuid4())
    trace = request.trace
    state: dict[str, Any] = {
        "case_id": request.case_id,
        "thread_id": request.case_id,
        "report_type": "analysis",
        "sub": request.user_id,
        "tenant": request.tenant,
        "run_id": run_id,
        "output_language": request.output_language,
        "node_id": request.node_id,
        "max_hops": request.max_hops,
        "from_account": trace.from_account if trace else None,
        "since": trace.since if trace else None,
        "until": trace.until if trace else None,
        "to_account": trace.to_account if trace else None,
        "min_amount_minor": trace.min_amount_minor if trace else None,
        "trace_max_hops": trace.max_hops if trace else None,
        "trace_max_paths": trace.max_paths if trace else None,
        "case_brief": None,
        "graph_data": None,
        "fund_trace": None,
        "mcp_errors": [],
        "retrieved_memory": [],
        "report_markdown": "",
        "evidence_citations": [],
        "invalid_citations": [],
        "llm_provider": None,
        "llm_model": None,
        "sections": [],
        "final_report": None,
        "error": None,
        "metadata": {"cache": "skipped"},
    }
    config = get_checkpoint_config(request.case_id)
    config["configurable"]["checkpoint_ns"] = "report_gen"

    try:
        graph = await get_compiled_report_generation_graph()
        out = await graph.ainvoke(state, config)
    except MCPError as exc:
        raise HTTPException(status_code=_mcp_http_status(exc), detail=exc.message) from exc
    except RuntimeError as exc:
        logger.exception("Report LLM failed")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Report graph invoke failed")
        raise HTTPException(
            status_code=503,
            detail=f"Report unavailable: {exc}",
        ) from exc

    error = out.get("error")
    if error:
        raise HTTPException(status_code=502, detail=error)

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    provider = out.get("llm_provider")
    model = out.get("llm_model")
    llm = {"provider": provider, "model": model} if provider or model else None
    return ReportAnalysisResponse(
        case_id=request.case_id,
        thread_id=request.case_id,
        report_type="analysis",
        report_markdown=out.get("report_markdown") or "",
        evidence_citations=list(out.get("evidence_citations") or []),
        invalid_citations=list(out.get("invalid_citations") or []),
        retrieved_memory=list(out.get("retrieved_memory") or []),
        llm=llm,
        mcp_errors=list(out.get("mcp_errors") or []),
        error=None,
        elapsed_ms=elapsed_ms,
    )
