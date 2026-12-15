"""SQLAlchemy model for the ``mem0_memory`` table (M7)."""

from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, DateTime, Float, Integer, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class Memory(Base):
    """ORM mapping of ``mem0_memory`` (alembic 001).

    The DB column is named ``metadata``; the ORM attribute is ``meta``
    because ``metadata`` is reserved by SQLAlchemy Declarative. ``embedding``
    is ``vector(1536)`` (added after the core columns). Scope, created_at,
    and ivfflat indexes already exist DB-side, so no ``__table_args__``
    is declared here.
    """

    __tablename__ = "mem0_memory"

    memory_id = Column(Text, primary_key=True)
    scope_type = Column(Text, nullable=False)
    scope_id = Column(Text, nullable=False)
    memory_fact = Column(Text, nullable=False)
    memory_type = Column(Text, nullable=False, server_default="fact")
    importance_score = Column(Float, nullable=False, server_default="0.5")
    access_count = Column(Integer, nullable=False, server_default="0")
    last_accessed_at = Column(
        DateTime(timezone=True), nullable=False, server_default="now()"
    )
    created_at = Column(
        DateTime(timezone=True), nullable=False, server_default="now()"
    )
    decay_rate = Column(Float, nullable=False, server_default="0.95")
    meta = Column("metadata", JSONB, nullable=False, server_default="{}")
    expires_at = Column(DateTime(timezone=True), nullable=True)
    embedding = Column(Vector(1536), nullable=True)
