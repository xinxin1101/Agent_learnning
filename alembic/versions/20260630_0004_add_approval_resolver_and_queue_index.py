"""add approval resolver and queue index

Revision ID: 20260630_0004
Revises: 20260630_0003
Create Date: 2026-06-30 00:04:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20260630_0004"
down_revision: Union[str, None] = "20260630_0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 记录审批最终由哪个用户处理，便于后续审计。
    op.add_column(
        "agent_run_approvals",
        sa.Column(
            "resolved_by_user_id",
            sa.String(length=128),
            nullable=True,
        ),
    )

    # 全局审批队列按状态、请求时间、审批 ID 稳定分页。
    op.drop_index(
        "ix_agent_run_approvals_status_requested_at",
        table_name="agent_run_approvals",
    )

    op.create_index(
        "ix_agent_run_approvals_status_requested_at_approval_id",
        "agent_run_approvals",
        [
            "status",
            "requested_at",
            "approval_id",
        ],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_agent_run_approvals_status_requested_at_approval_id",
        table_name="agent_run_approvals",
    )

    op.create_index(
        "ix_agent_run_approvals_status_requested_at",
        "agent_run_approvals",
        [
            "status",
            "requested_at",
        ],
    )

    op.drop_column(
        "agent_run_approvals",
        "resolved_by_user_id",
    )
