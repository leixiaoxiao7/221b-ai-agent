"""POST /graph/generate — rule-based GraphGenerationGraph (M5.1)."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.checkpointer import get_checkpoint_config
from graphs.graph_generation_graph import get_compiled_graph_generation_graph
from services.mcp_client import (
    MCPAuthError,
    MCPError,
    MCPHTTPError,
    MCPTransportError,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["graph"])


class GraphGenerateRequest(BaseModel):
    case_id: str = Field(..., min_length=1)
    user_id: str = Field(default="analyst_david", min_length=1)
    tenant: str = Field(default="bank-hk-01", min_length=1)
    node_ids: list[str] = Field(default_factory=list)
    node_id: Optional[str] = Field(default=None, min_length=1)
    max_hops: Optional[int] = None
    depth: Optional[int] = None

    def resolved_node_ids(self) -> list[str]:
        if self.node_ids:
            return list(self.node_ids)
        if self.node_id:
            return [self.node_id]
        return []

    def resolved_max_hops(self) -> int:
        if self.max_hops is not None:
            return self.max_hops
        if self.depth is not None:
            return self.depth
        return 2


class GraphGenerateResponse(BaseModel):
    case_id: str
    thread_id: str
    render_spec: Optional[Any] = None
    error: Optional[str] = None
    elapsed_ms: int = 0


def _mcp_http_status(exc: MCPError) -> int:
    if isinstance(exc, MCPTransportError):
        return 504
    if isinstance(exc, (MCPAuthError, MCPHTTPError)):
        return 502
    return 502


@router.post("/graph/generate", response_model=GraphGenerateResponse)
async def graph_generate(request: GraphGenerateRequest) -> GraphGenerateResponse:
    """Run GraphGenerationGraph: resolve_seeds → expand → aggregate → render_spec."""
    node_ids = request.resolved_node_ids()
    max_hops = request.resolved_max_hops()
    if max_hops < 1 or max_hops > 3:
        raise HTTPException(status_code=400, detail="max_hops must be between 1 and 3")
    if len(node_ids) > 8:
        raise HTTPException(status_code=400, detail="node_ids exceeds 8")

    started = time.perf_counter()
    run_id = str(uuid.uuid4())

    state: dict[str, Any] = {
        "case_id": request.case_id,
        "thread_id": request.case_id,
        "sub": request.user_id,
        "tenant": request.tenant,
        "run_id": run_id,
        "node_id": node_ids[0] if len(node_ids) == 1 and not request.node_ids else None,
        "node_ids": node_ids,
        "max_hops": max_hops,
        "seeds": [],
        "neighborhoods": [],
        "graph_raw": None,
        "aggregates": None,
        "render_spec": None,
        "error": None,
        "metadata": {"cache": "skipped"},
    }
    config = get_checkpoint_config(request.case_id)
    config["configurable"]["checkpoint_ns"] = "graph_gen"

    try:
        graph = await get_compiled_graph_generation_graph()
        out = await graph.ainvoke(state, config)
    except MCPError as exc:
        raise HTTPException(
            status_code=_mcp_http_status(exc),
            detail=exc.message,
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("GraphGeneration graph invoke failed")
        raise HTTPException(
            status_code=503,
            detail=f"Graph generation unavailable: {exc}",
        ) from exc

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    error = out.get("error")
    if error:
        raise HTTPException(status_code=502, detail=error)

    return GraphGenerateResponse(
        case_id=request.case_id,
        thread_id=request.case_id,
        render_spec=out.get("render_spec"),
        error=None,
        elapsed_ms=elapsed_ms,
    )