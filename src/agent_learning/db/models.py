from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import (
    Mapped,
    mapped_column,
    relationship,
)

from agent_learning.db.base import Base


class AppUserRow(Base):
    """
    认证用户表。

    password_hash 只保存密码哈希，绝不保存原始密码。
    """

    __tablename__ = "app_users"

    __table_args__ = (
        CheckConstraint(
            "role IN ('user', 'approver')",
            name="ck_app_users_role",
        ),
    )

    user_id: Mapped[str] = mapped_column(
        String(128),
        primary_key=True,
    )

    password_hash: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    role: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )


class AuthSessionRow(Base):
    """
    用户登录会话。

    每个浏览器、设备或脚本登录，都对应一条独立记录。
    """

    __tablename__ = "auth_sessions"

    __table_args__ = (
        Index(
            "ix_auth_sessions_user_expires_at",
            "user_id",
            "expires_at",
        ),
    )

    session_id: Mapped[str] = mapped_column(
        String(128),
        primary_key=True,
    )

    user_id: Mapped[str] = mapped_column(
        ForeignKey(
            "app_users.user_id",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    legacy_refresh_token_hash: Mapped[
        str | None
    ] = mapped_column(
        "refresh_token_hash",
        Text,
        nullable=True,
    )

    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    revoked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    last_used_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    refresh_token_rows: Mapped[
        list["AuthRefreshTokenRow"]
    ] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class AuthRefreshTokenRow(Base):
    """
    Refresh Token Family 中的一枚 Token。

    一个 AuthSessionRow 就是一条 Token Family；同一个 session_id 下
    会保留每次轮换产生的历史 Refresh Token 记录，用于检测旧 Token 重放。
    """

    __tablename__ = "auth_refresh_tokens"

    __table_args__ = (
        UniqueConstraint(
            "token_hash",
            name="uq_auth_refresh_tokens_token_hash",
        ),
        Index(
            "ix_auth_refresh_tokens_session_issued_at",
            "session_id",
            "issued_at",
        ),
        Index(
            "ix_auth_refresh_tokens_parent_token_id",
            "parent_token_id",
        ),
    )

    token_id: Mapped[str] = mapped_column(
        String(128),
        primary_key=True,
    )

    session_id: Mapped[str] = mapped_column(
        ForeignKey(
            "auth_sessions.session_id",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    token_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    parent_token_id: Mapped[str | None] = mapped_column(
        ForeignKey(
            "auth_refresh_tokens.token_id",
            ondelete="SET NULL",
        ),
        nullable=True,
    )

    issued_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    consumed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    revoked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    revoked_reason: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

    session: Mapped["AuthSessionRow"] = relationship(
        back_populates="refresh_token_rows",
    )


class AgentRunRow(Base):
    """
    PostgreSQL row for one Agent run.

    state_json stores the complete AgentState snapshot. The relational
    columns keep the run queryable and support optimistic locking.
    """

    __tablename__ = "agent_runs"

    run_id: Mapped[str] = mapped_column(
        String(128),
        primary_key=True,
    )

    user_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        index=True,
    )

    run_status: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )

    state_revision: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    state_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )

    last_accessed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    event_rows: Mapped[list["AgentRunEventRow"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    approval_rows: Mapped[
        list["AgentRunApprovalRow"]
    ] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class AgentRunEventRow(Base):
    """
    PostgreSQL 中的 agent_run_events 表。

    一条记录对应 AgentState.events 中的一条 AgentEvent。
    事件原则上只追加，不回头修改。
    """

    __tablename__ = "agent_run_events"

    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "sequence",
            name="uq_agent_run_events_run_sequence",
        ),
    )

    event_id: Mapped[str] = mapped_column(
        String(128),
        primary_key=True,
    )

    run_id: Mapped[str] = mapped_column(
        ForeignKey(
            "agent_runs.run_id",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    sequence: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    event_type: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )

    actor: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    message: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
    )

    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
    )

    occurred_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )

    run: Mapped["AgentRunRow"] = relationship(
        back_populates="event_rows",
    )


class AgentRunApprovalRow(Base):
    """
    PostgreSQL 中的 agent_run_approvals 表。

    它是 ToolApprovalRequest 的关系型投影。事件表只追加；
    审批表会随着审批生命周期同步 status、resolved_at 和备注。
    """

    __tablename__ = "agent_run_approvals"

    __table_args__ = (
        Index(
            "ix_agent_run_approvals_run_requested_at",
            "run_id",
            "requested_at",
        ),
        Index(
            "ix_agent_run_approvals_status_requested_at_approval_id",
            "status",
            "requested_at",
            "approval_id",
        ),
    )

    approval_id: Mapped[str] = mapped_column(
        String(128),
        primary_key=True,
    )

    run_id: Mapped[str] = mapped_column(
        ForeignKey(
            "agent_runs.run_id",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    plan_step_id: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    tool_name: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
    )

    tool_arguments: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
    )

    side_effect_level: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    is_idempotent: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    decision_reason: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    requested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    resolved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    resolved_by_user_id: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
    )

    resolution_note: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    run: Mapped["AgentRunRow"] = relationship(
        back_populates="approval_rows",
    )
