"""create agent run events table

Revision ID: 20260630_0001
Revises: 1fbf59a9f7c6
Create Date: 2026-06-30 00:00:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "20260630_0001"
down_revision: Union[str, None] = "1fbf59a9f7c6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """
    创建独立事件时间线表。

    state_json 中仍保留完整事件快照；该表用于查询、分页和审计。
    """
    op.create_table(
        "agent_run_events",
        sa.Column(
            "event_id",
            sa.String(length=128),
            nullable=False,
        ),
        sa.Column(
            "run_id",
            sa.String(length=128),
            nullable=False,
        ),
        sa.Column(
            "sequence",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "event_type",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "actor",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column(
            "message",
            sa.String(length=500),
            nullable=False,
        ),
        sa.Column(
            "payload",
            postgresql.JSONB(
                astext_type=sa.Text()
            ),
            nullable=False,
        ),
        sa.Column(
            "occurred_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["agent_runs.run_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("event_id"),
        sa.UniqueConstraint(
            "run_id",
            "sequence",
            name="uq_agent_run_events_run_sequence",
        ),
    )

    op.create_index(
        op.f("ix_agent_run_events_event_type"),
        "agent_run_events",
        ["event_type"],
        unique=False,
    )

    op.create_index(
        op.f("ix_agent_run_events_occurred_at"),
        "agent_run_events",
        ["occurred_at"],
        unique=False,
    )

    op.create_index(
        op.f("ix_agent_run_events_run_id"),
        "agent_run_events",
        ["run_id"],
        unique=False,
    )


def downgrade() -> None:
    """
    回滚事件表。

    注意：删除表会删除已经拆出的事件时间线数据。
    """
    op.drop_index(
        op.f("ix_agent_run_events_run_id"),
        table_name="agent_run_events",
    )

    op.drop_index(
        op.f("ix_agent_run_events_occurred_at"),
        table_name="agent_run_events",
    )

    op.drop_index(
        op.f("ix_agent_run_events_event_type"),
        table_name="agent_run_events",
    )

    op.drop_table("agent_run_events")
