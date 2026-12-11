"""POST /sop/execute and optional SOP template routes (M6)."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError

from core.checkpointer import get_checkpoint_config
from core.database import get_db_session
from graphs.sop_execution_graph import get_compiled_sop_execution_graph
from services.mcp_client import (
    MCPAuthError,
    MCPError,
    MCPHTTPError,
    MCPTransportError,
)
from services.sop_schema import (
    SOPNotFoundError,
    SOPParamError,
    SOPSchemaError,
    TRACE_FUNDS_DISCLAIMER,
    normalize_sop_steps,
    steps_include_trace_funds,
)
from services.sop_service import SOPService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["sop"])


class SOPExecuteRequest(BaseModel):
    case_id: str = Field(..., min_length=1)
    sop_id: str = Field(..., min_length=1)
    user_id: str = Field(default="analyst_david", min_length=1)
    tenant: str = Field(default="bank-hk-01", min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)


class SOPExecuteResponse(BaseModel):
    sop_id: str
    case_id: str
    thread_id: str
    run_id: str
    domain_id: Optional[str] = None
    sop_name: Optional[str] = None
    version: Optional[int] = None
    status: str
    completed_steps: int = 0
    total_steps: int = 0
    current_step: int = 0
    step_results: list[dict] = Field(default_factory=list)
    final_output: Optional[Any] = None
    disclaimer: Optional[str] = None
    error: Optional[str] = None
    elapsed_ms: int = 0


class SOPTemplateCreateRequest(BaseModel):
    domain_id: str = Field(..., min_length=1)
    sop_name: str = Field(..., min_length=1)
    sop_steps: list[dict] = Field(..., min_length=1)
    sop_id: Optional[str] = Field(default=None, min_length=1)


class SOPTemplateCreateResponse(BaseModel):
    sop_id: str
    domain_id: str
    sop_name: str
    version: int
    is_active: bool = True


class SOPTemplateListResponse(BaseModel):
    domain_id: str
    templates: list[dict[str, Any]]


class SOPTemplateDetailResponse(BaseModel):
    sop_id: str
    domain_id: str
    sop_name: str
    sop_steps: list[dict]
    version: int
    is_active: bool


def _mcp_http_status(exc: MCPError) -> int:
    if isinstance(exc, MCPTransportError):
        return 504
    if isinstance(exc, (MCPAuthError, MCPHTTPError)):
        return 502
    return 502


def _failed_http_status(error_type: Optional[str]) -> int:
    if error_type == SOPNotFoundError:
        return 404
    if error_type in (SOPSchemaError, SOPParamError):
        return 400
    if error_type == "MCPTransportError":
        return 504
    if error_type in {
        "MCPAuthError",
        "MCPHTTPError",
        "MCPToolError",
        "MCPToolNotFound",
        "MCPRPCError",
        "MCPProtocolError",
        "MCPResultNotJSON",
        "MCPError",
    }:
        return 502
    return 502


@router.post("/sop/execute", response_model=SOPExecuteResponse)
async def sop_execute(request: SOPExecuteRequest) -> SOPExecuteResponse:
    started = time.perf_counter()
    run_id = str(uuid.uuid4())

    state: dict[str, Any] = {
        "case_id": request.case_id,
        "thread_id": request.case_id,
        "sop_id": request.sop_id,
        "params": dict(request.params),
        "sub": request.user_id,
        "tenant": request.tenant,
        "run_id": run_id,
        "domain_id": None,
        "sop_name": None,
        "version": None,
        "sop_steps": None,
        "current_step": 0,
        "total_steps": 0,
        "step_results": [],
        "completed_steps": 0,
        "final_output": None,
        "status": "pending",
        "error": None,
        "error_type": None,
        "metadata": {"cache": "skipped"},
    }
    config = get_checkpoint_config(request.case_id)
    config["configurable"]["checkpoint_ns"] = "sop_exec"

    try:
        graph = await get_compiled_sop_execution_graph()
        out = await graph.ainvoke(state, config)
    except MCPError as exc:
        raise HTTPException(
            status_code=_mcp_http_status(exc),
            detail=exc.message,
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("SOP graph invoke failed")
        raise HTTPException(
            status_code=503,
            detail=f"SOP unavailable: {exc}",
        ) from exc

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    status = out.get("status") or "failed"
    error = out.get("error")
    error_type = out.get("error_type")

    if status in ("completed", "partial"):
        steps = out.get("sop_steps") or []
        disclaimer = TRACE_FUNDS_DISCLAIMER if steps_include_trace_funds(steps) else None
        return SOPExecuteResponse(
            sop_id=request.sop_id,
            case_id=request.case_id,
            thread_id=request.case_id,
            run_id=run_id,
            domain_id=out.get("domain_id"),
            sop_name=out.get("sop_name"),
            version=out.get("version"),
            status=status,
            completed_steps=int(out.get("completed_steps") or 0),
            total_steps=int(out.get("total_steps") or 0),
            current_step=int(out.get("current_step") or 0),
            step_results=list(out.get("step_results") or []),
            final_output=out.get("final_output"),
            disclaimer=disclaimer,
            error=None,
            elapsed_ms=elapsed_ms,
        )

    raise HTTPException(
        status_code=_failed_http_status(error_type),
        detail=error or "SOP execution failed",
    )


@router.post("/sop/templates", response_model=SOPTemplateCreateResponse, status_code=201)
async def create_sop_template(request: SOPTemplateCreateRequest) -> SOPTemplateCreateResponse:
    normalized, schema_err = normalize_sop_steps(request.sop_steps)
    if schema_err:
        raise HTTPException(status_code=400, detail=schema_err)

    async with get_db_session() as db:
        service = SOPService(db)
        try:
            sop_id = await service.create_sop_template(
                domain_id=request.domain_id,
                sop_name=request.sop_name,
                sop_steps=normalized,
                sop_id=request.sop_id,
            )
        except IntegrityError as exc:
            raise HTTPException(
                status_code=409,
                detail="sop_id already exists",
            ) from exc

    return SOPTemplateCreateResponse(
        sop_id=sop_id,
        domain_id=request.domain_id,
        sop_name=request.sop_name,
        version=1,
        is_active=True,
    )


@router.get("/sop/templates", response_model=SOPTemplateListResponse)
async def list_sop_templates(domain_id: str) -> SOPTemplateListResponse:
    async with get_db_session() as db:
        service = SOPService(db)
        templates = await service.list_sops_by_domain(domain_id)
    return SOPTemplateListResponse(domain_id=domain_id, templates=templates)


@router.get("/sop/templates/{sop_id}", response_model=SOPTemplateDetailResponse)
async def get_sop_template_detail(sop_id: str) -> SOPTemplateDetailResponse:
    async with get_db_session() as db:
        service = SOPService(db)
        row = await service.get_sop_template(sop_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"SOP not found: {sop_id}")
    return SOPTemplateDetailResponse(
        sop_id=row.sop_id,
        domain_id=row.domain_id,
        sop_name=row.sop_name,
        sop_steps=row.sop_steps,
        version=row.version,
        is_active=row.is_active,
    )