"""Initial Agent DB schema

Revision ID: 001
Create Date: 2024-12-10
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "checkpoints",
        sa.Column("thread_id", sa.Text(), nullable=False),
        sa.Column("checkpoint_ns", sa.Text(), nullable=False, server_default=""),
        sa.Column("checkpoint_id", sa.Text(), nullable=False),
        sa.Column("parent_checkpoint_id", sa.Text(), nullable=True),
        sa.Column("checkpoint", JSONB(), nullable=False),
        sa.Column("metadata", JSONB(), nullable=False, server_default="{}"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.PrimaryKeyConstraint("thread_id", "checkpoint_ns", "checkpoint_id"),
    )
    op.create_index("idx_checkpoints_thread", "checkpoints", ["thread_id"])
    op.create_index("idx_checkpoints_created", "checkpoints", ["created_at"])

    op.create_table(
        "sessions",
        sa.Column("session_id", sa.Text(), primary_key=True),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("case_id", sa.Text(), nullable=False),
        sa.Column("thread_id", sa.Text(), nullable=False),
        sa.Column("metadata", JSONB(), nullable=False, server_default="{}"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("idx_sessions_case", "sessions", ["case_id"])
    op.create_index("idx_sessions_user", "sessions", ["user_id"])
    op.create_index("idx_sessions_thread", "sessions", ["thread_id"])

    op.create_table(
        "conversations",
        sa.Column("message_id", sa.Text(), primary_key=True),
        sa.Column("thread_id", sa.Text(), nullable=False),
        sa.Column("role", sa.Text(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("metadata", JSONB(), nullable=False, server_default="{}"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "idx_conversations_thread",
        "conversations",
        ["thread_id", "created_at"],
    )

    op.create_table(
        "mem0_memory",
        sa.Column("memory_id", sa.Text(), primary_key=True),
        sa.Column("scope_type", sa.Text(), nullable=False),
        sa.Column("scope_id", sa.Text(), nullable=False),
        sa.Column("memory_fact", sa.Text(), nullable=False),
        sa.Column(
            "memory_type",
            sa.Text(),
            nullable=False,
            server_default="fact",
        ),
        sa.Column(
            "importance_score",
            sa.Float(),
            nullable=False,
            server_default="0.5",
        ),
        sa.Column("access_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "last_accessed_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("decay_rate", sa.Float(), nullable=False, server_default="0.95"),
        sa.Column("metadata", JSONB(), nullable=False, server_default="{}"),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.execute("ALTER TABLE mem0_memory ADD COLUMN embedding vector(1536)")
    op.create_index("idx_memory_scope", "mem0_memory", ["scope_type", "scope_id"])
    op.create_index("idx_memory_created", "mem0_memory", ["created_at"])
    op.execute(
        "CREATE INDEX idx_memory_embedding ON mem0_memory "
        "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
    )

    op.create_table(
        "sop_templates",
        sa.Column("sop_id", sa.Text(), primary_key=True),
        sa.Column("domain_id", sa.Text(), nullable=False),
        sa.Column("sop_name", sa.Text(), nullable=False),
        sa.Column("sop_steps", JSONB(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index("idx_sop_domain", "sop_templates", ["domain_id", "is_active"])

    op.create_table(
        "cookbook_domains",
        sa.Column("domain_id", sa.Text(), primary_key=True),
        sa.Column("domain_name", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("example_queries", sa.ARRAY(sa.Text()), nullable=False),
        sa.Column("priority", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("metadata", JSONB(), nullable=False, server_default="{}"),
    )
    op.execute("ALTER TABLE cookbook_domains ADD COLUMN embedding vector(1536)")
    op.execute(
        "CREATE INDEX idx_domains_embedding ON cookbook_domains "
        "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 50)"
    )


def downgrade() -> None:
    op.drop_table("cookbook_domains")
    op.drop_table("sop_templates")
    op.drop_table("mem0_memory")
    op.drop_table("conversations")
    op.drop_table("sessions")
    op.drop_table("checkpoints")
    op.execute("DROP EXTENSION IF EXISTS vector")