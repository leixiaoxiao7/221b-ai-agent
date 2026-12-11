"""SQLAlchemy model for the ``sop_templates`` table (M6.1, spec §2.1)."""

from sqlalchemy import Boolean, Column, DateTime, Integer, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class SOPTemplate(Base):
    """ORM mapping of ``sop_templates`` (alembic 001).

    Table and indexes are created by alembic; this model does not call
    ``create_all``. ``idx_sop_domain (domain_id, is_active)`` exists DB-side.
    """

    __tablename__ = "sop_templates"

    sop_id = Column(Text, primary_key=True)
    domain_id = Column(Text, nullable=False)
    sop_name = Column(Text, nullable=False)
    sop_steps = Column(JSONB, nullable=False)
    version = Column(Integer, nullable=False, server_default="1")
    is_active = Column(Boolean, nullable=False, server_default="true")
    created_at = Column(
        DateTime(timezone=True), nullable=False, server_default="now()"
    )
    updated_at = Column(
        DateTime(timezone=True), nullable=False, server_default="now()"
    )