"""Scoped pgvector memory (M7).

The service flushes and does not commit. Callers use
``core.database.get_db_session``, which owns the transaction.
``scope_type`` is ``case``, ``user``, or ``global``.
"""

from datetime import datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from models.memory import Memory
from services.embedding_service import embed

ALLOWED_SCOPE_TYPES = ("case", "user", "global")

# Cosine similarity is ``1 - (embedding <=> q)``. ``q`` is a vector literal.
SEARCH_SQL = text(
    """
SELECT
    memory_id,
    scope_type,
    scope_id,
    memory_fact,
    memory_type,
    importance_score,
    metadata,
    created_at,
    access_count,
    1 - (embedding <=> CAST(:q AS vector)) AS similarity
FROM mem0_memory
WHERE scope_type = :scope_type
  AND scope_id = :scope_id
  AND (expires_at IS NULL OR expires_at > NOW())
  AND (1 - (embedding <=> CAST(:q AS vector))) >= :min_similarity
ORDER BY
    (1 - (embedding <=> CAST(:q AS vector))) * importance_score DESC,
    created_at DESC
LIMIT :limit
""".strip()
)

TOUCH_SQL = text(
    """
UPDATE mem0_memory
SET access_count = access_count + 1,
    last_accessed_at = NOW()
WHERE memory_id = :memory_id
""".strip()
)

# Untouched for 30 days, and still above the floor, decay by the row's rate.
DECAY_SQL = text(
    """
UPDATE mem0_memory
SET importance_score = importance_score * decay_rate
WHERE last_accessed_at < NOW() - INTERVAL '30 days'
  AND importance_score > 0.1
""".strip()
)

# Unused (never accessed), older than 90 days, below the importance floor.
PRUNE_SQL = text(
    """
DELETE FROM mem0_memory
WHERE importance_score < :min_importance
  AND access_count = 0
  AND created_at < NOW() - INTERVAL '90 days'
""".strip()
)


def _new_memory_id() -> str:
    return f"mem_{uuid4().hex[:12]}"


def _vector_literal(values: list[float]) -> str:
    return "[" + ",".join(str(float(value)) for value in values) + "]"


def _require_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} is required")


def _require_scope(scope_type: str, scope_id: str) -> None:
    if scope_type not in ALLOWED_SCOPE_TYPES:
        raise ValueError("scope_type must be one of: case, user, global")
    _require_text(scope_id, "scope_id")


def _rowcount(result: Any) -> int:
    count = getattr(result, "rowcount", 0)
    if not isinstance(count, int) or count < 0:
        return 0
    return count


def _hit(row: Any, min_similarity: float) -> dict[str, Any] | None:
    """Map a SELECT row to a public dict. Drops the raw vector."""
    similarity = row["similarity"]
    if similarity is None:
        return None
    score = float(similarity)
    if score < min_similarity:
        return None
    created_at = row["created_at"]
    if isinstance(created_at, datetime):
        created_at = created_at.isoformat()
    metadata = row["metadata"]
    if metadata is None:
        metadata = {}
    importance = row["importance_score"]
    return {
        "memory_id": row["memory_id"],
        "scope_type": row["scope_type"],
        "scope_id": row["scope_id"],
        "memory_fact": row["memory_fact"],
        "memory_type": row["memory_type"],
        "importance_score": float(importance) if importance is not None else 0.0,
        "metadata": metadata,
        "created_at": created_at,
        "access_count": int(row["access_count"] or 0),
        "similarity": score,
    }


class MemoryService:
    """Async read/write over ``mem0_memory``.

    Usage:
        async with get_db_session() as db:
            service = MemoryService(db)
            memory_id = await service.store("fact", "case", case_id)
    """

    def __init__(self, db: AsyncSession):
        self.db = db

    async def store(
        self,
        fact: str,
        scope_type: str,
        scope_id: str,
        importance_score: float = 0.5,
        memory_type: str = "fact",
        metadata: dict | None = None,
    ) -> str:
        """Persist one fact and return ``mem_`` plus 12 hex chars."""
        _require_text(fact, "fact")
        _require_scope(scope_type, scope_id)
        if metadata is None:
            meta: dict = {}
        elif isinstance(metadata, dict):
            meta = dict(metadata)
        else:
            raise ValueError("metadata must be an object")

        vector = await embed(fact)
        memory_id = _new_memory_id()
        self.db.add(
            Memory(
                memory_id=memory_id,
                scope_type=scope_type,
                scope_id=scope_id,
                memory_fact=fact,
                memory_type=memory_type,
                importance_score=importance_score,
                embedding=vector,
                meta=meta,
            )
        )
        await self.db.flush()
        return memory_id

    async def search(
        self,
        query: str,
        scope_type: str,
        scope_id: str,
        limit: int = 10,
        min_similarity: float = 0.7,
    ) -> list[dict[str, Any]]:
        """Vector search inside one scope.

        Hits increment ``access_count`` and refresh ``last_accessed_at``.
        ``access_count`` in the returned dict is the value before that increment.
        The raw embedding is not returned.
        """
        _require_text(query, "query")
        _require_scope(scope_type, scope_id)
        vector = await embed(query)
        result = await self.db.execute(
            SEARCH_SQL,
            {
                "q": _vector_literal(vector),
                "scope_type": scope_type,
                "scope_id": scope_id,
                "min_similarity": min_similarity,
                "limit": limit,
            },
        )
        hits: list[dict[str, Any]] = []
        for row in result.mappings().all():
            item = _hit(row, min_similarity)
            if item is not None:
                hits.append(item)
        for item in hits:
            await self.db.execute(TOUCH_SQL, {"memory_id": item["memory_id"]})
        if hits:
            await self.db.flush()
        return hits

    async def apply_decay(self) -> int:
        """Multiply importance by ``decay_rate`` for rows idle 30+ days."""
        result = await self.db.execute(DECAY_SQL)
        await self.db.flush()
        return _rowcount(result)

    async def prune_low_importance(self, min_importance: float = 0.1) -> int:
        """Delete never-accessed rows older than 90 days below ``min_importance``."""
        result = await self.db.execute(
            PRUNE_SQL,
            {"min_importance": min_importance},
        )
        await self.db.flush()
        return _rowcount(result)
