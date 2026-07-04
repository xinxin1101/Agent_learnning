from datetime import datetime, timezone

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from agent_learning.db.models import AppUserRow
from agent_learning.schemas.auth_schema import (
    ActorRole,
    StoredUser,
)


class UserAlreadyExistsError(ValueError):
    """
    user_id 已经被注册。
    """


class PostgresUserRepository:
    """
    只负责 app_users 表的读写。

    不负责密码哈希、JWT 签发、HTTP 状态码或权限判断。
    """

    def __init__(
        self,
        session_factory: sessionmaker[Session],
    ) -> None:
        self.session_factory = session_factory

    @staticmethod
    def to_stored_user(
        row: AppUserRow,
    ) -> StoredUser:
        return StoredUser(
            user_id=row.user_id,
            password_hash=row.password_hash,
            role=row.role,
            is_active=row.is_active,
        )

    def get_by_user_id(
        self,
        user_id: str,
    ) -> StoredUser | None:
        with self.session_factory() as session:
            row = session.get(
                AppUserRow,
                user_id,
            )

            if row is None:
                return None

            return self.to_stored_user(row)

    def create_user(
        self,
        *,
        user_id: str,
        password_hash: str,
        role: ActorRole = "user",
    ) -> StoredUser:
        now = datetime.now(timezone.utc)

        try:
            with self.session_factory.begin() as session:
                existing = session.get(
                    AppUserRow,
                    user_id,
                )

                if existing is not None:
                    raise UserAlreadyExistsError(
                        "该用户 ID 已存在。"
                    )

                row = AppUserRow(
                    user_id=user_id,
                    password_hash=password_hash,
                    role=role,
                    is_active=True,
                    created_at=now,
                    updated_at=now,
                )

                session.add(row)
                session.flush()

                return self.to_stored_user(row)

        except IntegrityError as error:
            raise UserAlreadyExistsError(
                "该用户 ID 已存在。"
            ) from error
