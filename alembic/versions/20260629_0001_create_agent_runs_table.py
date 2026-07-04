"""create agent_runs table

Revision ID: 20260629_0001
Revises:
Create Date: 2026-06-29
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect
from sqlalchemy.dialects import postgresql


revision: str = "20260629_0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """
    创建保存 AgentState 快照的 agent_runs 表。

    如果当前开发数据库已经通过旧的 create_all() 创建过该表，
    这里会跳过建表，让 Alembic 只记录当前版本，避免重复建表失败。
    """
    bind = op.get_bind()
    inspector = inspect(bind)

    if "agent_runs" in inspector.get_table_names():
        return

    op.create_table(
        "agent_runs",
        sa.Column(
            "run_id",
            sa.String(length=128),
            nullable=False,
        ),
        sa.Column(
            "user_id",
            sa.String(length=128),
            nullable=False,
        ),
        sa.Column(
            "run_status",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "state_revision",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "state_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("run_id"),
    )

    op.create_index(
        op.f("ix_agent_runs_created_at"),
        "agent_runs",
        ["created_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_agent_runs_run_status"),
        "agent_runs",
        ["run_status"],
        unique=False,
    )
    op.create_index(
        op.f("ix_agent_runs_updated_at"),
        "agent_runs",
        ["updated_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_agent_runs_user_id"),
        "agent_runs",
        ["user_id"],
        unique=False,
    )


def downgrade() -> None:
    """
    回滚第一版迁移，删除 agent_runs 表。
    """
    bind = op.get_bind()
    inspector = inspect(bind)

    if "agent_runs" not in inspector.get_table_names():
        return

    op.drop_index(
        op.f("ix_agent_runs_user_id"),
        table_name="agent_runs",
    )
    op.drop_index(
        op.f("ix_agent_runs_updated_at"),
        table_name="agent_runs",
    )
    op.drop_index(
        op.f("ix_agent_runs_run_status"),
        table_name="agent_runs",
    )
    op.drop_index(
        op.f("ix_agent_runs_created_at"),
        table_name="agent_runs",
    )
    op.drop_table("agent_runs")
