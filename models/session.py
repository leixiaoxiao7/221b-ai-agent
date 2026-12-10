"""SQLAlchemy model for the ``sessions`` table (M3, spec §4.4)."""

from sqlalchemy import Column, DateTime, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class Session(Base):
    """ORM mapping of ``sessions`` (alembic 001).

    The DB column is named ``metadata``; the ORM attribute is ``meta``
    because ``metadata`` is reserved by SQLAlchemy Declarative. The
    case_id/user_id/thread_id indexes already exist DB-side, so no
    ``__table_args__`` is declared here.
    """

    __tablename__ = "sessions"

    session_id = Column(Text, primary_key=True)
    user_id = Column(Text, nullable=False)
    case_id = Column(Text, nullable=False)
    thread_id = Column(Text, nullable=False)
    meta = Column("metadata", JSONB, nullable=False, server_default="{}")
    created_at = Column(
        DateTime(timezone=True), nullable=False, server_default="now()"
    )
    updated_at = Column(
        DateTime(timezone=True), nullable=False, server_default="now()"
    )
    expires_at = Column(DateTime(timezone=True), nullable=True)
