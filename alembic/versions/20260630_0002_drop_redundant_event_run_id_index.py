"""drop redundant event run id index

Revision ID: 20260630_0002
Revises: 20260630_0001
Create Date: 2026-06-30 00:30:00.000000
"""
from typing import Sequence, Union

from alembic import op


revision: str = "20260630_0002"
down_revision: Union[str, None] = "20260630_0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """
    删除冗余的 run_id 单列索引。

    uq_agent_run_events_run_sequence 会生成 (run_id, sequence)
    复合索引，已经覆盖按 run_id 查询并按 sequence 排序的主路径。
    """
    op.drop_index(
        op.f("ix_agent_run_events_run_id"),
        table_name="agent_run_events",
    )


def downgrade() -> None:
    """
    回滚时恢复 run_id 单列索引。
    """
    op.create_index(
        op.f("ix_agent_run_events_run_id"),
        "agent_run_events",
        ["run_id"],
        unique=False,
    )
