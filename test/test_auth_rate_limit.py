from collections.abc import Iterator
from contextlib import contextmanager

from fastapi.testclient import TestClient

from agent_learning.api.app import create_app
from agent_learning.api.dependencies import (
    get_auth_rate_limiter,
    get_auth_service,
)
from agent_learning.auth.rate_limit import (
    AuthRateLimitService,
    RateLimitExceededError,
    RateLimitRule,
)
from agent_learning.auth.service import AuthService
from agent_learning.repositories.auth_session_repository import (
    PostgresAuthSessionRepository,
)
from agent_learning.repositories.user_repository import (
    PostgresUserRepository,
)
from test.test_auth_security import (
    make_jwt_settings,
    make_user_session_factory,
)


class MemoryRateLimiter:
    """
    测试用限流器。

    它只模拟计数和重置，不依赖 Redis，也不处理真实时间窗口。
    """

    def __init__(self) -> None:
        self.counts: dict[tuple[str, str], int] = {}

    def consume(
        self,
        *,
        rule: RateLimitRule,
        subject_key: str,
    ) -> None:
        key = (
            rule.scope,
            subject_key,
        )

        next_count = self.counts.get(
            key,
            0,
        ) + 1

        self.counts[key] = next_count

        if next_count > rule.max_requests:
            raise RateLimitExceededError(
                retry_after_seconds=60,
            )

    def reset(
        self,
        *,
        rule: RateLimitRule,
        subject_key: str,
    ) -> None:
        self.counts.pop(
            (
                rule.scope,
                subject_key,
            ),
            None,
        )


@contextmanager
def make_rate_limited_auth_client() -> Iterator[TestClient]:
    session_factory = make_user_session_factory()

    auth_service = AuthService(
        user_repository=PostgresUserRepository(
            session_factory
        ),
        auth_session_repository=PostgresAuthSessionRepository(
            session_factory
        ),
        auth_settings=make_jwt_settings(),
    )

    rate_limiter = AuthRateLimitService(
        limiter=MemoryRateLimiter(),  # type: ignore[arg-type]
        enabled=True,
        fail_open=False,
        pepper="test-rate-limit-pepper-with-at-least-32-chars",
    )

    app = create_app()

    app.dependency_overrides[
        get_auth_service
    ] = lambda: auth_service
    app.dependency_overrides[
        get_auth_rate_limiter
    ] = lambda: rate_limiter

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()


def test_login_failures_are_limited() -> None:
    with make_rate_limited_auth_client() as client:
        client.post(
            "/api/v1/auth/register",
            json={
                "user_id": "user_rate_001",
                "password": "AgentLearningPassword_2026",
            },
        )

        for _ in range(5):
            response = client.post(
                "/api/v1/auth/token",
                data={
                    "username": "user_rate_001",
                    "password": "WrongPassword_2026",
                },
            )

            assert response.status_code == 401
            assert response.json()["detail"] == "用户 ID 或密码错误。"

        response = client.post(
            "/api/v1/auth/token",
            data={
                "username": "user_rate_001",
                "password": "WrongPassword_2026",
            },
        )

        assert response.status_code == 429
        assert response.headers["Retry-After"] == "60"


def test_successful_login_resets_failure_counter() -> None:
    with make_rate_limited_auth_client() as client:
        client.post(
            "/api/v1/auth/register",
            json={
                "user_id": "user_rate_002",
                "password": "AgentLearningPassword_2026",
            },
        )

        for _ in range(5):
            response = client.post(
                "/api/v1/auth/token",
                data={
                    "username": "user_rate_002",
                    "password": "WrongPassword_2026",
                },
            )

            assert response.status_code == 401

        success_response = client.post(
            "/api/v1/auth/token",
            data={
                "username": "user_rate_002",
                "password": "AgentLearningPassword_2026",
            },
        )

        assert success_response.status_code == 200

        response_after_reset = client.post(
            "/api/v1/auth/token",
            data={
                "username": "user_rate_002",
                "password": "WrongPassword_2026",
            },
        )

        assert response_after_reset.status_code == 401


def test_register_requests_are_limited_by_ip() -> None:
    with make_rate_limited_auth_client() as client:
        for index in range(5):
            response = client.post(
                "/api/v1/auth/register",
                json={
                    "user_id": f"user_register_{index}",
                    "password": "AgentLearningPassword_2026",
                },
            )

            assert response.status_code == 201

        response = client.post(
            "/api/v1/auth/register",
            json={
                "user_id": "user_register_over_limit",
                "password": "AgentLearningPassword_2026",
            },
        )

        assert response.status_code == 429


def test_refresh_requests_are_limited_by_session() -> None:
    with make_rate_limited_auth_client() as client:
        client.post(
            "/api/v1/auth/register",
            json={
                "user_id": "user_rate_003",
                "password": "AgentLearningPassword_2026",
            },
        )

        login_response = client.post(
            "/api/v1/auth/token",
            data={
                "username": "user_rate_003",
                "password": "AgentLearningPassword_2026",
            },
        )

        refresh_token = login_response.json()["refresh_token"]

        for _ in range(10):
            response = client.post(
                "/api/v1/auth/refresh",
                json={
                    "refresh_token": refresh_token,
                },
            )

            assert response.status_code == 200
            refresh_token = response.json()["refresh_token"]

        response = client.post(
            "/api/v1/auth/refresh",
            json={
                "refresh_token": refresh_token,
            },
        )

        assert response.status_code == 429
