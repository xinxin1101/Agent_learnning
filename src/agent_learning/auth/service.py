from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
from uuid import uuid4

from agent_learning.auth.security import (
    InvalidAccessTokenError,
    create_access_token,
    create_refresh_token_material,
    hash_password,
    hash_refresh_token,
    parse_refresh_token_session_id,
    verify_password,
)
from agent_learning.config import AuthSettings
from agent_learning.repositories.auth_session_repository import (
    PostgresAuthSessionRepository,
)
from agent_learning.repositories.user_repository import (
    PostgresUserRepository,
)
from agent_learning.schemas.auth_schema import (
    ActorContext,
    StoredUser,
)


class InvalidCredentialsError(PermissionError):
    """
    用户名、密码、Token、会话或账号状态无效。
    """


INVALID_REFRESH_TOKEN_DETAIL = (
    "Refresh Token 无效、已过期或已撤销。"
)


@dataclass(frozen=True)
class TokenPair:
    access_token: str
    refresh_token: str
    access_expires_in_seconds: int
    refresh_expires_in_seconds: int


class AuthService:
    """
    认证用例服务。

    负责注册、登录、Token 签发、Refresh Token 轮换和会话撤销。
    """

    def __init__(
        self,
        *,
        user_repository: PostgresUserRepository,
        auth_session_repository: PostgresAuthSessionRepository,
        auth_settings: AuthSettings,
    ) -> None:
        self.user_repository = user_repository
        self.auth_session_repository = auth_session_repository
        self.auth_settings = auth_settings
        self.jwt_settings = auth_settings
        self.logger = logging.getLogger(
            __name__
        )

    @property
    def access_expires_in_seconds(self) -> int:
        return (
            self.auth_settings.access_token_expire_minutes
            * 60
        )

    @property
    def refresh_expires_in_seconds(self) -> int:
        return (
            self.auth_settings.refresh_token_expire_days
            * 24
            * 60
            * 60
        )

    def get_refresh_expires_at(self) -> datetime:
        return datetime.now(timezone.utc) + timedelta(
            days=self.auth_settings.refresh_token_expire_days
        )

    @staticmethod
    def seconds_until(
        value: datetime | None,
    ) -> int:
        if value is None:
            return 0

        if value.tzinfo is None:
            value = value.replace(
                tzinfo=timezone.utc,
            )

        remaining_seconds = int(
            (
                value.astimezone(timezone.utc)
                - datetime.now(timezone.utc)
            ).total_seconds()
        )

        return max(
            remaining_seconds,
            0,
        )

    @staticmethod
    def to_actor_context(
        user: StoredUser,
        *,
        session_id: str | None = None,
    ) -> ActorContext:
        return ActorContext(
            user_id=user.user_id,
            role=user.role,
            session_id=session_id,
        )

    def register_user(
        self,
        *,
        user_id: str,
        password: str,
    ) -> ActorContext:
        """
        公开注册只能创建普通 user。
        """
        stored_user = self.user_repository.create_user(
            user_id=user_id,
            password_hash=hash_password(password),
            role="user",
        )

        return self.to_actor_context(stored_user)

    def authenticate_user(
        self,
        *,
        user_id: str,
        password: str,
    ) -> ActorContext:
        """
        校验用户 ID、密码和账号启用状态，但不创建登录会话。
        """
        user = self.user_repository.get_by_user_id(
            user_id
        )

        if user is None or not user.is_active:
            raise InvalidCredentialsError(
                "用户 ID 或密码错误。"
            )

        if not verify_password(
            plain_password=password,
            password_hash=user.password_hash,
        ):
            raise InvalidCredentialsError(
                "用户 ID 或密码错误。"
            )

        return self.to_actor_context(user)

    def issue_access_token(
        self,
        *,
        actor: ActorContext,
    ) -> str:
        if actor.session_id is None:
            raise InvalidCredentialsError(
                "缺少有效登录会话。"
            )

        return create_access_token(
            subject=actor.user_id,
            session_id=actor.session_id,
            settings=self.auth_settings,
        )

    def build_token_pair(
        self,
        *,
        user: StoredUser,
        session_id: str,
        refresh_token: str,
        refresh_expires_in_seconds: int | None = None,
    ) -> TokenPair:
        actor = self.to_actor_context(
            user,
            session_id=session_id,
        )

        return TokenPair(
            access_token=self.issue_access_token(
                actor=actor
            ),
            refresh_token=refresh_token,
            access_expires_in_seconds=(
                self.access_expires_in_seconds
            ),
            refresh_expires_in_seconds=(
                refresh_expires_in_seconds
                if refresh_expires_in_seconds is not None
                else self.refresh_expires_in_seconds
            ),
        )

    def login(
        self,
        *,
        user_id: str,
        password: str,
    ) -> TokenPair:
        """
        登录成功后创建 Session 与 Token Family 的第一枚 Refresh Token。
        """
        actor = self.authenticate_user(
            user_id=user_id,
            password=password,
        )

        user = self.user_repository.get_by_user_id(
            actor.user_id
        )

        if user is None or not user.is_active:
            raise InvalidCredentialsError(
                "用户 ID 或密码错误。"
            )

        session_id = uuid4().hex
        refresh_material = create_refresh_token_material(
            settings=self.auth_settings,
            session_id=session_id,
        )
        refresh_expires_at = self.get_refresh_expires_at()

        self.auth_session_repository.create_session_with_refresh_token(
            session_id=refresh_material.session_id,
            user_id=user.user_id,
            token_id=refresh_material.token_id,
            token_hash=refresh_material.token_hash,
            expires_at=refresh_expires_at,
        )

        return self.build_token_pair(
            user=user,
            session_id=refresh_material.session_id,
            refresh_token=refresh_material.raw_token,
            refresh_expires_in_seconds=self.seconds_until(
                refresh_expires_at
            ),
        )

    def refresh_tokens(
        self,
        *,
        refresh_token: str,
    ) -> TokenPair:
        """
        使用旧 Refresh Token 换取新的 Token Pair。

        如果旧 Token 已经被消费过，仓储层会撤销整条 Session Family；
        API 仍统一返回普通 401，不向客户端暴露“重放检测”细节。
        """
        try:
            session_id = parse_refresh_token_session_id(
                refresh_token
            )

        except InvalidAccessTokenError as error:
            raise InvalidCredentialsError(
                INVALID_REFRESH_TOKEN_DETAIL
            ) from error

        old_hash = hash_refresh_token(
            raw_token=refresh_token,
            settings=self.auth_settings,
        )

        new_material = create_refresh_token_material(
            settings=self.auth_settings,
            session_id=session_id,
        )

        outcome = (
            self.auth_session_repository
            .rotate_refresh_token(
                session_id=session_id,
                old_token_hash=old_hash,
                new_token_id=new_material.token_id,
                new_token_hash=new_material.token_hash,
            )
        )

        if outcome.status == "invalid":
            raise InvalidCredentialsError(
                INVALID_REFRESH_TOKEN_DETAIL
            )

        if outcome.status == "reused":
            self.logger.warning(
                "refresh_token_reuse_detected",
                extra={
                    "session_id": outcome.session_id,
                    "user_id": outcome.user_id,
                },
            )

            raise InvalidCredentialsError(
                INVALID_REFRESH_TOKEN_DETAIL
            )

        if outcome.user_id is None:
            raise InvalidCredentialsError(
                INVALID_REFRESH_TOKEN_DETAIL
            )

        user = self.user_repository.get_by_user_id(
            outcome.user_id
        )

        if user is None or not user.is_active:
            self.auth_session_repository.revoke_session(
                session_id=session_id,
                reason="user_inactive",
            )

            raise InvalidCredentialsError(
                INVALID_REFRESH_TOKEN_DETAIL
            )

        session_expiry = (
            self.auth_session_repository.get_session_expiry(
                session_id
            )
        )

        return self.build_token_pair(
            user=user,
            session_id=session_id,
            refresh_token=new_material.raw_token,
            refresh_expires_in_seconds=self.seconds_until(
                session_expiry
            ),
        )

    def logout(
        self,
        *,
        refresh_token: str,
    ) -> None:
        try:
            session_id = parse_refresh_token_session_id(
                refresh_token
            )

        except InvalidAccessTokenError as error:
            raise InvalidCredentialsError(
                INVALID_REFRESH_TOKEN_DETAIL
            ) from error

        self.auth_session_repository.revoke_session(
            session_id=session_id,
            reason="logout",
        )

    def logout_all(
        self,
        *,
        user_id: str,
    ) -> None:
        self.auth_session_repository.revoke_user_sessions(
            user_id=user_id,
            reason="logout_all",
        )

    def get_actor_from_subject(
        self,
        *,
        subject: str,
    ) -> ActorContext:
        """
        兼容旧调用：只根据用户读取 ActorContext，不校验会话。
        """
        user = self.user_repository.get_by_user_id(
            subject
        )

        if user is None or not user.is_active:
            raise InvalidCredentialsError(
                "当前用户不存在或已被禁用。"
            )

        return self.to_actor_context(user)

    def get_actor_from_access_claims(
        self,
        *,
        subject: str,
        session_id: str,
    ) -> ActorContext:
        """
        Access Token 验证成功后，继续检查数据库用户与会话是否有效。
        """
        user = self.user_repository.get_by_user_id(
            subject
        )

        if user is None or not user.is_active:
            raise InvalidCredentialsError(
                "当前用户不存在或已被禁用。"
            )

        if not self.auth_session_repository.is_session_active(
            session_id=session_id,
            user_id=user.user_id,
        ):
            raise InvalidCredentialsError(
                "当前登录会话已失效。"
            )

        return self.to_actor_context(
            user,
            session_id=session_id,
        )
