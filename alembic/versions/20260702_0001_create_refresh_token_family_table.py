"""create refresh token family table

Revision ID: 20260702_0001
Revises: 309306520772
Create Date: 2026-07-02 00:01:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20260702_0001"
down_revision: Union[str, None] = "309306520772"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 旧字段保留为兼容列；新的认证事实来源改为 auth_refresh_tokens。
    op.alter_column(
        "auth_sessions",
        "refresh_token_hash",
        existing_type=sa.Text(),
        nullable=True,
    )

    op.create_table(
        "auth_refresh_tokens",
        sa.Column(
            "token_id",
            sa.String(length=128),
            nullable=False,
        ),
        sa.Column(
            "session_id",
            sa.String(length=128),
            nullable=False,
        ),
        sa.Column(
            "token_hash",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "parent_token_id",
            sa.String(length=128),
            nullable=True,
        ),
        sa.Column(
            "issued_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "expires_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "consumed_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column(
            "revoked_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column(
            "revoked_reason",
            sa.String(length=64),
            nullable=True,
        ),
        sa.ForeignKeyConstraint(
            ["parent_token_id"],
            ["auth_refresh_tokens.token_id"],
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["auth_sessions.session_id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("token_id"),
        sa.UniqueConstraint(
            "token_hash",
            name="uq_auth_refresh_tokens_token_hash",
        ),
    )

    op.create_index(
        "ix_auth_refresh_tokens_parent_token_id",
        "auth_refresh_tokens",
        ["parent_token_id"],
    )

    op.create_index(
        "ix_auth_refresh_tokens_session_issued_at",
        "auth_refresh_tokens",
        ["session_id", "issued_at"],
    )

    # 安全升级：旧 Refresh Token 没有完整 Family 历史，无法可靠迁移。
    # 因此撤销所有旧会话，要求用户重新登录生成新的 Token Family。
    op.execute(
        """
        UPDATE auth_sessions
        SET revoked_at = NOW()
        WHERE revoked_at IS NULL
        """
    )


def downgrade() -> None:
    op.drop_index(
        "ix_auth_refresh_tokens_session_issued_at",
        table_name="auth_refresh_tokens",
    )

    op.drop_index(
        "ix_auth_refresh_tokens_parent_token_id",
        table_name="auth_refresh_tokens",
    )

    op.drop_table("auth_refresh_tokens")

    # 结构可以降级，但新模型下的 Refresh Token Family 语义无法无损恢复。
    # 为了允许列恢复为 NOT NULL，给新系统产生的空值填入不可用占位值。
    op.execute(
        """
        UPDATE auth_sessions
        SET refresh_token_hash = 'downgraded_unusable_refresh_token_hash'
        WHERE refresh_token_hash IS NULL
        """
    )

    op.alter_column(
        "auth_sessions",
        "refresh_token_hash",
        existing_type=sa.Text(),
        nullable=False,
    )
