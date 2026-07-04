"""create agent run approvals table

Revision ID: 20260630_0003
Revises: 20260630_0002
Create Date: 2026-06-30 01:00:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "20260630_0003"
down_revision: Union[str, None] = "20260630_0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """
    创建审批状态投影表。

    state_json 中仍保留完整审批对象；该表用于按状态、时间和 Run
    查询审批记录。
    """
    op.create_table(
        "agent_run_approvals",
        sa.Column(
            "approval_id",
            sa.String(length=128),
            nullable=False,
        ),
        sa.Column(
            "run_id",
            sa.String(length=128),
            nullable=False,
        ),
        sa.Column(
            "plan_step_id",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "tool_name",
            sa.String(length=128),
            nullable=False,
        ),
        sa.Column(
            "tool_arguments",
            postgresql.JSONB(
                astext_type=sa.Text()
            ),
            nullable=False,
        ),
        sa.Column(
            "side_effect_level",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column(
            "is_idempotent",
            sa.Boolean(),
            nullable=False,
        ),
        sa.Column(
            "status",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column(
            "decision_reason",
            sa.Text(),
            nullable=False,
        ),
        sa.Column(
            "requested_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "resolved_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column(
            "resolution_note",
            sa.Text(),
            nullable=True,
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["agent_runs.run_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("approval_id"),
    )

    op.create_index(
        "ix_agent_run_approvals_run_requested_at",
        "agent_run_approvals",
        ["run_id", "requested_at"],
        unique=False,
    )

    op.create_index(
        "ix_agent_run_approvals_status_requested_at",
        "agent_run_approvals",
        ["status", "requested_at"],
        unique=False,
    )


def downgrade() -> None:
    """
    回滚审批状态投影表。

    注意：删除表会删除已经拆出的审批查询投影数据。
    """
    op.drop_index(
        "ix_agent_run_approvals_status_requested_at",
        table_name="agent_run_approvals",
    )

    op.drop_index(
        "ix_agent_run_approvals_run_requested_at",
        table_name="agent_run_approvals",
    )

    op.drop_table("agent_run_approvals")
