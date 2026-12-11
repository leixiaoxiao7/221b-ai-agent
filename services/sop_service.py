"""SOP template data access (M6.1).

Usage::

    async with get_db_session() as db:
        service = SOPService(db)
        tpl = await service.get_sop_template("sop-fund-trace-basic")
"""

from __future__ import annotations

import json
from typing import Any, Optional
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models.sop import SOPTemplate


def _coerce_sop_steps(raw: Any) -> list:
    """JSONB should deserialize to list; some drivers may return a JSON string."""
    if isinstance(raw, str):
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise TypeError("sop_steps must be a JSON array")
        return parsed
    if not isinstance(raw, list):
        raise TypeError("sop_steps must be a JSON array")
    return raw


class SOPService:
    """Async CRUD over ``sop_templates`` (read + create + list by domain)."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def get_sop_template(self, sop_id: str) -> Optional[SOPTemplate]:
        """Load an active template by ``sop_id``, or None if missing/inactive."""
        stmt = select(SOPTemplate).where(
            SOPTemplate.sop_id == sop_id,
            SOPTemplate.is_active.is_(True),
        )
        result = await self.db.execute(stmt)
        row = result.scalar_one_or_none()
        if row is None:
            return None
        row.sop_steps = _coerce_sop_steps(row.sop_steps)
        return row

    async def list_sops_by_domain(self, domain_id: str) -> list[dict[str, Any]]:
        """List active templates for a domain (no ``sop_steps``), newest first."""
        stmt = (
            select(
                SOPTemplate.sop_id,
                SOPTemplate.sop_name,
                SOPTemplate.version,
                SOPTemplate.created_at,
            )
            .where(
                SOPTemplate.domain_id == domain_id,
                SOPTemplate.is_active.is_(True),
            )
            .order_by(SOPTemplate.created_at.desc())
        )
        result = await self.db.execute(stmt)
        return [
            {
                "sop_id": sop_id,
                "sop_name": sop_name,
                "version": version,
                "created_at": created_at.isoformat(),
            }
            for sop_id, sop_name, version, created_at in result.all()
        ]

    async def create_sop_template(
        self,
        *,
        domain_id: str,
        sop_name: str,
        sop_steps: list[dict],
        sop_id: Optional[str] = None,
    ) -> str:
        """Insert a new template (version 1, active). Returns ``sop_id``.

        Does not commit; ``get_db_session`` commits on successful exit.
        """
        entity = SOPTemplate(
            sop_id=sop_id or f"sop_{uuid4().hex[:12]}",
            domain_id=domain_id,
            sop_name=sop_name,
            sop_steps=sop_steps,
            version=1,
            is_active=True,
        )
        self.db.add(entity)
        await self.db.flush()
        await self.db.refresh(entity)
        return entity.sop_id