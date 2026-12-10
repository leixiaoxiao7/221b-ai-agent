"""Session lifecycle management for LangGraph threads (M3, spec §4).

Contract: ``thread_id == case_id`` — all sessions of a case share the same
LangGraph checkpoint thread, while each ``session_id`` identifies one
interaction session.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import uuid4

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from models.session import Session


def _utcnow() -> datetime:
    """Timezone-aware UTC now (columns are TIMESTAMP WITH TIME ZONE)."""
    return datetime.now(timezone.utc)


class SessionService:
    """Async CRUD over the ``sessions`` table.

    Usage:
        async with get_db_session() as db:
            service = SessionService(db)
            session = await service.create_session(user_id="u1", case_id="c1")
    """

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create_session(
        self,
        *,
        user_id: str,
        case_id: str,
        metadata: Optional[dict] = None,
        expires_in_seconds: Optional[int] = None,
    ) -> Session:
        """Create a session; ``thread_id`` is set to ``case_id`` (contract).

        ``expires_in_seconds=None`` means the session never expires.
        """
        session = Session(
            session_id=str(uuid4()),
            user_id=user_id,
            case_id=case_id,
            thread_id=case_id,
            meta=dict(metadata) if metadata else {},
            expires_at=(
                _utcnow() + timedelta(seconds=expires_in_seconds)
                if expires_in_seconds is not None
                else None
            ),
        )
        self.db.add(session)
        await self.db.flush()
        await self.db.refresh(session)
        return session

    async def get_session(self, session_id: str) -> Optional[Session]:
        """Return the session, or None when missing or expired."""
        stmt = (
            select(Session)
            .where(Session.session_id == session_id)
            .where(Session.expires_at.is_(None) | (Session.expires_at > _utcnow()))
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_sessions_by_case(
        self,
        case_id: str,
        *,
        include_expired: bool = False,
    ) -> list[Session]:
        """List sessions of a case, newest first (``created_at DESC``)."""
        stmt = select(Session).where(Session.case_id == case_id)
        if not include_expired:
            stmt = stmt.where(
                Session.expires_at.is_(None) | (Session.expires_at > _utcnow())
            )
        stmt = stmt.order_by(Session.created_at.desc())
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def update_metadata(
        self,
        session_id: str,
        metadata: dict,
        *,
        merge: bool = True,
    ) -> Optional[Session]:
        """Merge (default) or overwrite session metadata.

        A new dict is assigned so SQLAlchemy registers the JSONB change.
        Returns None when the session is missing or expired.
        """
        session = await self.get_session(session_id)
        if session is None:
            return None
        if merge:
            session.meta = {**(session.meta or {}), **metadata}
        else:
            session.meta = dict(metadata)
        session.updated_at = _utcnow()
        await self.db.flush()
        await self.db.refresh(session)
        return session

    async def delete_session(self, session_id: str) -> bool:
        """Soft-delete: set ``expires_at`` to now. False when no row matched."""
        stmt = (
            update(Session)
            .where(Session.session_id == session_id)
            .values(expires_at=_utcnow())
        )
        result = await self.db.execute(stmt)
        return result.rowcount > 0

    async def cleanup_expired_sessions(self) -> int:
        """Hard-delete expired sessions; returns the number of rows removed.

        Intended for a periodic background job (see spec §9.4).
        """
        stmt = delete(Session).where(
            Session.expires_at.isnot(None),
            Session.expires_at < _utcnow(),
        )
        result = await self.db.execute(stmt)
        return result.rowcount
