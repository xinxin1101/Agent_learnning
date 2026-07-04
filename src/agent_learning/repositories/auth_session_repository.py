from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from agent_learning.db.models import (
    AuthRefreshTokenRow,
    AuthSessionRow,
)


@dataclass(frozen=True)
class RefreshRotationOutcome:
    """
    Refresh Token 轮换结果。

    Repository 不在事务内部抛出“重放异常”，而是返回 reused，
    这样撤销 Session Family 的写入可以正常提交。
    """

    status: Literal[
        "rotated",
        "reused",
        "invalid",
    ]

    user_id: str | None = None
    session_id: str | None = None


def ensure_aware_utc(
    value: datetime,
) -> datetime:
    """
    SQLite 测试环境可能返回无时区 datetime；统一补成 UTC，避免比较报错。
    PostgreSQL 中 timezone=True 会正常保留时区。
    """
    if value.tzinfo is None:
        return value.replace(
            tzinfo=timezone.utc,
        )

    return value.astimezone(timezone.utc)


class PostgresAuthSessionRepository:
    """
    负责认证会话与 Refresh Token Family 的读写。

    auth_sessions 表表示登录会话；
    auth_refresh_tokens 表保存该会话下每一枚 Refresh Token 的生命周期。
    """

    def __init__(
        self,
        session_factory: sessionmaker[Session],
    ) -> None:
        self.session_factory = session_factory

    def create_session(
        self,
        *,
        session_id: str,
        user_id: str,
        refresh_token_hash: str,
        expires_at: datetime,
    ) -> None:
        """
        兼容旧调用的创建方法。

        新业务请使用 create_session_with_refresh_token()。
        """
        now = datetime.now(timezone.utc)

        with self.session_factory.begin() as session:
            session.add(
                AuthSessionRow(
                    session_id=session_id,
                    user_id=user_id,
                    legacy_refresh_token_hash=refresh_token_hash,
                    expires_at=expires_at,
                    revoked_at=None,
                    created_at=now,
                    last_used_at=now,
                )
            )

    def create_session_with_refresh_token(
        self,
        *,
        session_id: str,
        user_id: str,
        token_id: str,
        token_hash: str,
        expires_at: datetime,
    ) -> None:
        """
        登录成功时创建 Session，并写入 Token Family 的第一枚 Refresh Token。
        """
        now = datetime.now(timezone.utc)

        with self.session_factory.begin() as session:
            session_row = AuthSessionRow(
                session_id=session_id,
                user_id=user_id,
                legacy_refresh_token_hash=None,
                expires_at=expires_at,
                revoked_at=None,
                created_at=now,
                last_used_at=now,
            )

            session.add(session_row)
            session.flush()

            session.add(
                AuthRefreshTokenRow(
                    token_id=token_id,
                    session_id=session_id,
                    token_hash=token_hash,
                    parent_token_id=None,
                    issued_at=now,
                    expires_at=expires_at,
                    consumed_at=None,
                    revoked_at=None,
                    revoked_reason=None,
                )
            )

    def is_session_active(
        self,
        *,
        session_id: str,
        user_id: str,
    ) -> bool:
        now = datetime.now(timezone.utc)

        with self.session_factory() as session:
            statement = (
                select(AuthSessionRow.session_id)
                .where(
                    AuthSessionRow.session_id == session_id
                )
                .where(
                    AuthSessionRow.user_id == user_id
                )
                .where(
                    AuthSessionRow.revoked_at.is_(None)
                )
                .where(
                    AuthSessionRow.expires_at > now
                )
            )

            return session.scalar(statement) is not None

    def get_session_expiry(
        self,
        session_id: str,
    ) -> datetime | None:
        with self.session_factory() as session:
            return session.scalar(
                select(AuthSessionRow.expires_at).where(
                    AuthSessionRow.session_id == session_id
                )
            )

    def rotate_refresh_token(
        self,
        *,
        session_id: str,
        old_token_hash: str,
        new_token_id: str,
        new_token_hash: str,
    ) -> RefreshRotationOutcome:
        """
        在一个事务中完成 Refresh Token 轮换。

        关键点：
        1. 锁定 Session；
        2. 锁定旧 Refresh Token；
        3. 未消费时标记 consumed_at，并创建新 Token；
        4. 已消费或已撤销时判定为重放，撤销整条 Session Family。
        """
        now = datetime.now(timezone.utc)

        with self.session_factory.begin() as session:
            session_row = session.scalar(
                select(AuthSessionRow)
                .where(
                    AuthSessionRow.session_id == session_id
                )
                .with_for_update()
            )

            if session_row is None:
                return RefreshRotationOutcome(
                    status="invalid"
                )

            if session_row.revoked_at is not None:
                return RefreshRotationOutcome(
                    status="invalid"
                )

            session_expires_at = ensure_aware_utc(
                session_row.expires_at
            )

            if session_expires_at <= now:
                return RefreshRotationOutcome(
                    status="invalid"
                )

            token_row = session.scalar(
                select(AuthRefreshTokenRow)
                .where(
                    AuthRefreshTokenRow.session_id
                    == session_id
                )
                .where(
                    AuthRefreshTokenRow.token_hash
                    == old_token_hash
                )
                .with_for_update()
            )

            if token_row is None:
                return RefreshRotationOutcome(
                    status="invalid"
                )

            if (
                token_row.consumed_at is not None
                or token_row.revoked_at is not None
            ):
                self.revoke_session_family(
                    session=session,
                    session_id=session_id,
                    reason="refresh_token_reuse",
                    now=now,
                )

                return RefreshRotationOutcome(
                    status="reused",
                    user_id=session_row.user_id,
                    session_id=session_id,
                )

            token_expires_at = ensure_aware_utc(
                token_row.expires_at
            )

            if token_expires_at <= now:
                return RefreshRotationOutcome(
                    status="invalid"
                )

            token_row.consumed_at = now

            session.add(
                AuthRefreshTokenRow(
                    token_id=new_token_id,
                    session_id=session_id,
                    token_hash=new_token_hash,
                    parent_token_id=token_row.token_id,
                    issued_at=now,
                    expires_at=session_row.expires_at,
                    consumed_at=None,
                    revoked_at=None,
                    revoked_reason=None,
                )
            )

            session_row.last_used_at = now

            return RefreshRotationOutcome(
                status="rotated",
                user_id=session_row.user_id,
                session_id=session_id,
            )

    def revoke_session_family(
        self,
        *,
        session: Session,
        session_id: str,
        reason: str,
        now: datetime,
    ) -> None:
        """
        撤销 Session 及其全部 Refresh Token。

        该方法必须在调用方当前事务中执行。
        """
        session.execute(
            update(AuthSessionRow)
            .where(
                AuthSessionRow.session_id == session_id
            )
            .where(
                AuthSessionRow.revoked_at.is_(None)
            )
            .values(
                revoked_at=now,
                last_used_at=now,
            )
        )

        session.execute(
            update(AuthRefreshTokenRow)
            .where(
                AuthRefreshTokenRow.session_id == session_id
            )
            .where(
                AuthRefreshTokenRow.revoked_at.is_(None)
            )
            .values(
                revoked_at=now,
                revoked_reason=reason,
            )
        )

    def revoke_session(
        self,
        *,
        session_id: str,
        reason: str = "logout",
    ) -> None:
        now = datetime.now(timezone.utc)

        with self.session_factory.begin() as session:
            self.revoke_session_family(
                session=session,
                session_id=session_id,
                reason=reason,
                now=now,
            )

    def revoke_user_sessions(
        self,
        *,
        user_id: str,
        reason: str = "logout_all",
    ) -> None:
        now = datetime.now(timezone.utc)

        with self.session_factory.begin() as session:
            session_ids = session.scalars(
                select(AuthSessionRow.session_id)
                .where(
                    AuthSessionRow.user_id == user_id
                )
                .where(
                    AuthSessionRow.revoked_at.is_(None)
                )
            ).all()

            for session_id in session_ids:
                self.revoke_session_family(
                    session=session,
                    session_id=session_id,
                    reason=reason,
                    now=now,
                )
