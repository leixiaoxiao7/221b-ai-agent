"""Add LangGraph `type` column to checkpoints (M3)

Revision ID: 002
Revises: 001
Create Date: 2024-12-11

LangGraph 0.2.x PostgresSaver writes a `type` column; the alembic 001 table
lacks it (docs/M3-技术规格-Session与Checkpoint管理.md §1.3, option A).
Idempotent: skipped when the column already exists. The 001 `created_at`
column is kept; LangGraph ignores unknown columns.
"""

from alembic import op
import sqlalchemy as sa

revision = "002"
down_revision = "001"
branch_labels = None
depends_on = None


def _checkpoint_column_names() -> set[str]:
    inspector = sa.inspect(op.get_bind())
    return {column["name"] for column in inspector.get_columns("checkpoints")}


def upgrade() -> None:
    if "type" not in _checkpoint_column_names():
        op.add_column("checkpoints", sa.Column("type", sa.Text(), nullable=True))


def downgrade() -> None:
    if "type" in _checkpoint_column_names():
        op.drop_column("checkpoints", "type")
