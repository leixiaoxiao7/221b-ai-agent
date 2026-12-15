"""POST /memory/* — scoped memory store and search (M7).

``ENABLE_MEMORY=false`` rejects store and search with 503 and does not call
OpenAI. The service only flushes; ``get_db_session`` commits.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from config.settings import get_settings
from core.database import get_db_session
from services.memory_service import MemoryService

router = APIRouter(prefix="/memory", tags=["memory"])

ScopeType = Literal["case", "user", "global"]


class MemoryStoreRequest(BaseModel):
    fact: str = Field(..., min_length=1)
    scope_type: ScopeType
    scope_id: str = Field(..., min_length=1)
    importance_score: float = 0.5
    memory_type: str = "fact"
    metadata: dict[str, Any] | None = None


class MemorySearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    scope_type: ScopeType
    scope_id: str = Field(..., min_length=1)
    limit: int = 10
    min_similarity: float = 0.7


def _ensure_enabled() -> None:
    if not get_settings().enable_memory:
        raise HTTPException(status_code=503, detail="memory disabled")


async def _call_service(callback):
    _ensure_enabled()
    try:
        async with get_db_session() as db:
            return await callback(db)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc


@router.post("/store")
async def store_memory(body: MemoryStoreRequest) -> dict[str, str]:
    async def _store(db):
        memory_id = await MemoryService(db).store(
            body.fact,
            body.scope_type,
            body.scope_id,
            body.importance_score,
            body.memory_type,
            body.metadata,
        )
        return {"memory_id": memory_id}

    return await _call_service(_store)


@router.post("/search")
async def search_memory(body: MemorySearchRequest) -> dict[str, Any]:
    async def _search(db):
        memories = await MemoryService(db).search(
            body.query,
            body.scope_type,
            body.scope_id,
            body.limit,
            body.min_similarity,
        )
        return {"memories": memories, "count": len(memories)}

    return await _call_service(_search)


@router.post("/decay")
async def decay_memory() -> dict[str, int]:
    async def _decay(db):
        updated = await MemoryService(db).apply_decay()
        return {"updated": updated}

    return await _call_service(_decay)


@router.post("/prune")
async def prune_memory(min_importance: float = 0.1) -> dict[str, int]:
    async def _prune(db):
        deleted = await MemoryService(db).prune_low_importance(min_importance)
        return {"deleted": deleted}

    return await _call_service(_prune)
