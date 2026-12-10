"""POST /query/quick — zero-LLM QuickQueryGraph (M4)."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.checkpointer import get_checkpoint_config
from graphs.quick_query_graph import get_compiled_quick_query_graph
from services.mcp_client import (
    MCPAuthError,
    MCPError,
    MCPHTTPError,
    MCPTransportError,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["query"])

QuickQueryType = Literal["case_brief", "evidence_list", "account_info"]


class QuickQueryRequest(BaseModel):
    case_id: str = Field(..., min_length=1)
    query_type: QuickQueryType
    user_id: str = Field(default="analyst_david", min_length=1)
    tenant: str = Field(default="bank-hk-01", min_length=1)


class QuickQueryResponse(BaseModel):
    case_id: str
    query_type: QuickQueryType
    mcp_tool: Optional[str] = None
    result: Optional[Any] = None
    error: Optional[str] = None
    elapsed_ms: int = 0


def _mcp_http_status(exc: MCPError) -> int:
    if isinstance(exc, MCPTransportError):
        return 504
    if isinstance(exc, (MCPAuthError, MCPHTTPError)):
        return 502
    return 502


@router.post("/query/quick", response_model=QuickQueryResponse)
async def quick_query(request: QuickQueryRequest) -> QuickQueryResponse:
    """Run QuickQueryGraph for a case; no LLM on this path."""
    started = time.perf_counter()
    run_id = str(uuid.uuid4())

    state: dict[str, Any] = {
        "case_id": request.case_id,
        "thread_id": request.case_id,
        "query_type": request.query_type,
        "sub": request.user_id,
        "tenant": request.tenant,
        "run_id": run_id,
        "metadata": {},
    }
    config = get_checkpoint_config(request.case_id)

    try:
        graph = await get_compiled_quick_query_graph()
        out = await graph.ainvoke(state, config)
    except MCPError as exc:
        raise HTTPException(
            status_code=_mcp_http_status(exc),
            detail=exc.message,
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("QuickQuery graph invoke failed")
        raise HTTPException(
            status_code=503,
            detail=f"QuickQuery unavailable: {exc}",
        ) from exc

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    error = out.get("error")
    if error:
        if error.startswith("Unknown query_type:"):
            raise HTTPException(status_code=400, detail=error)
        raise HTTPException(
            status_code=502,
            detail=error,
        )

    return QuickQueryResponse(
        case_id=request.case_id,
        query_type=request.query_type,
        mcp_tool=out.get("mcp_tool"),
        result=out.get("result"),
        error=None,
        elapsed_ms=elapsed_ms,
    )