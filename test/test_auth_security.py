from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, update
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from agent_learning.auth.security import (
    create_refresh_token_material,
    InvalidAccessTokenError,
    create_access_token,
    decode_access_token_claims,
    decode_access_token_subject,
    hash_refresh_token,
    hash_password,
    verify_password,
)
from agent_learning.auth.service import AuthService
from agent_learning.config import AuthSettings
from agent_learning.db.models import (
    AppUserRow,
    AuthRefreshTokenRow,
    AuthSessionRow,
)
from agent_learning.db.session import create_session_factory
from agent_learning.repositories.auth_session_repository import (
    PostgresAuthSessionRepository,
)
from agent_learning.repositories.user_repository import (
    PostgresUserRepository,
)


def make_jwt_settings(
    *,
    expire_minutes: int = 30,
) -> AuthSettings:
    return AuthSettings(
        jwt_secret_key="test-secret-key-with-at-least-32-chars",
        jwt_algorithm="HS256",
        jwt_issuer="agent_learning_test",
        access_token_expire_minutes=expire_minutes,
        refresh_token_expire_days=7,
        refresh_token_pepper=(
            "test-refresh-token-pepper-with-at-least-32-chars"
        ),
    )


def make_user_session_factory() -> sessionmaker[Session]:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={
            "check_same_thread": False,
        },
        poolclass=StaticPool,
    )

    AppUserRow.__table__.create(engine)
    AuthSessionRow.__table__.create(engine)
    AuthRefreshTokenRow.__table__.create(engine)

    return create_session_factory(engine)


def test_password_is_hashed_not_stored_as_plain_text() -> None:
    plain_password = "AgentLearningPassword_2026"

    password_hash = hash_password(plain_password)

    assert password_hash != plain_password
    assert "AgentLearningPassword_2026" not in password_hash


def test_valid_password_can_be_verified() -> None:
    plain_password = "AgentLearningPassword_2026"

    password_hash = hash_password(plain_password)

    assert verify_password(
        plain_password=plain_password,
        password_hash=password_hash,
    ) is True


def test_invalid_password_is_rejected() -> None:
    password_hash = hash_password(
        "AgentLearningPassword_2026"
    )

    assert verify_password(
        plain_password="WrongPassword_2026",
        password_hash=password_hash,
    ) is False


def test_access_token_contains_valid_subject() -> None:
    settings = make_jwt_settings()

    token = create_access_token(
        subject="user_001",
        session_id="session_001",
        settings=settings,
    )

    claims = decode_access_token_claims(
        token=token,
        settings=settings,
    )

    subject = decode_access_token_subject(
        token=token,
        settings=settings,
    )

    assert subject == "user_001"
    assert claims.session_id == "session_001"


def test_expired_or_tampered_token_is_rejected() -> None:
    expired_settings = make_jwt_settings(
        expire_minutes=-1
    )

    expired_token = create_access_token(
        subject="user_001",
        session_id="session_001",
        settings=expired_settings,
    )

    with pytest.raises(InvalidAccessTokenError):
        decode_access_token_subject(
            token=expired_token,
            settings=expired_settings,
        )

    valid_settings = make_jwt_settings()

    valid_token = create_access_token(
        subject="user_001",
        session_id="session_001",
        settings=valid_settings,
    )

    with pytest.raises(InvalidAccessTokenError):
        decode_access_token_subject(
            token=f"{valid_token}tampered",
            settings=valid_settings,
        )


def test_role_is_loaded_from_database_not_trusted_from_token() -> None:
    session_factory = make_user_session_factory()
    repository = PostgresUserRepository(
        session_factory
    )
    session_repository = PostgresAuthSessionRepository(
        session_factory
    )
    settings = make_jwt_settings()

    now = datetime.now(timezone.utc)

    with session_factory.begin() as session:
        session.add(
            AppUserRow(
                user_id="reviewer_001",
                password_hash=hash_password(
                    "ReviewerPassword_2026"
                ),
                role="approver",
                is_active=True,
                created_at=now,
                updated_at=now,
            )
        )

    auth_service = AuthService(
        user_repository=repository,
        auth_session_repository=session_repository,
        auth_settings=settings,
    )

    token_pair = auth_service.login(
        user_id="reviewer_001",
        password="ReviewerPassword_2026",
    )

    claims = decode_access_token_claims(
        token=token_pair.access_token,
        settings=settings,
    )

    with session_factory.begin() as session:
        session.execute(
            update(AppUserRow)
            .where(
                AppUserRow.user_id == "reviewer_001"
            )
            .values(
                role="user",
                updated_at=datetime.now(timezone.utc),
            )
        )

    actor_after_role_change = (
        auth_service.get_actor_from_access_claims(
            subject=claims.subject,
            session_id=claims.session_id,
        )
    )

    assert actor_after_role_change.role == "user"


def test_refresh_token_hash_does_not_store_raw_token() -> None:
    settings = make_jwt_settings()

    material = create_refresh_token_material(
        settings=settings,
        session_id="session_001",
    )

    assert material.raw_token != material.token_hash
    assert material.raw_token not in material.token_hash

    token_hash = hash_refresh_token(
        raw_token=material.raw_token,
        settings=settings,
    )

    assert token_hash == material.token_hash
