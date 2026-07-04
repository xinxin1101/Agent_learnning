from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from agent_learning.api.app import create_app
from agent_learning.api.dependencies import (
    get_auth_rate_limiter,
    get_auth_service,
)
from agent_learning.auth.rate_limit import (
    AuthRateLimitService,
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


@pytest.fixture
def auth_api_client() -> Iterator[TestClient]:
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

    app = create_app()

    app.dependency_overrides[
        get_auth_service
    ] = lambda: auth_service
    app.dependency_overrides[
        get_auth_rate_limiter
    ] = lambda: AuthRateLimitService(
        limiter=None,
        enabled=False,
        fail_open=True,
        pepper="test-rate-limit-disabled",
    )

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()


def test_register_login_and_get_me(
    auth_api_client: TestClient,
) -> None:
    register_response = auth_api_client.post(
        "/api/v1/auth/register",
        json={
            "user_id": "user_001",
            "password": "AgentLearningPassword_2026",
        },
    )

    assert register_response.status_code == 201
    assert register_response.json() == {
        "user_id": "user_001",
        "role": "user",
    }

    login_response = auth_api_client.post(
        "/api/v1/auth/token",
        data={
            "username": "user_001",
            "password": "AgentLearningPassword_2026",
        },
    )

    assert login_response.status_code == 200

    token_body = login_response.json()

    assert token_body["token_type"] == "bearer"
    assert token_body["access_token"]
    assert token_body["refresh_token"]
    assert token_body["access_expires_in_seconds"] > 0
    assert token_body["refresh_expires_in_seconds"] > 0

    me_response = auth_api_client.get(
        "/api/v1/auth/me",
        headers={
            "Authorization": (
                f"Bearer {token_body['access_token']}"
            ),
        },
    )

    assert me_response.status_code == 200
    assert me_response.json() == {
        "user_id": "user_001",
        "role": "user",
    }


def test_refresh_rotates_refresh_token(
    auth_api_client: TestClient,
) -> None:
    auth_api_client.post(
        "/api/v1/auth/register",
        json={
            "user_id": "user_003",
            "password": "AgentLearningPassword_2026",
        },
    )

    login_response = auth_api_client.post(
        "/api/v1/auth/token",
        data={
            "username": "user_003",
            "password": "AgentLearningPassword_2026",
        },
    )

    first_pair = login_response.json()

    refresh_response = auth_api_client.post(
        "/api/v1/auth/refresh",
        json={
            "refresh_token": first_pair["refresh_token"],
        },
    )

    assert refresh_response.status_code == 200

    second_pair = refresh_response.json()

    assert second_pair["access_token"]
    assert second_pair["refresh_token"] != first_pair["refresh_token"]

    old_refresh_response = auth_api_client.post(
        "/api/v1/auth/refresh",
        json={
            "refresh_token": first_pair["refresh_token"],
        },
    )

    assert old_refresh_response.status_code == 401


def test_refresh_token_reuse_revokes_entire_session(
    auth_api_client: TestClient,
) -> None:
    auth_api_client.post(
        "/api/v1/auth/register",
        json={
            "user_id": "user_reuse_001",
            "password": "AgentLearningPassword_2026",
        },
    )

    login_response = auth_api_client.post(
        "/api/v1/auth/token",
        data={
            "username": "user_reuse_001",
            "password": "AgentLearningPassword_2026",
        },
    )

    first_pair = login_response.json()

    refresh_response = auth_api_client.post(
        "/api/v1/auth/refresh",
        json={
            "refresh_token": first_pair["refresh_token"],
        },
    )

    assert refresh_response.status_code == 200

    second_pair = refresh_response.json()

    reused_response = auth_api_client.post(
        "/api/v1/auth/refresh",
        json={
            "refresh_token": first_pair["refresh_token"],
        },
    )

    assert reused_response.status_code == 401

    access_after_reuse_response = auth_api_client.get(
        "/api/v1/auth/me",
        headers={
            "Authorization": (
                f"Bearer {second_pair['access_token']}"
            ),
        },
    )

    assert access_after_reuse_response.status_code == 401

    latest_refresh_response = auth_api_client.post(
        "/api/v1/auth/refresh",
        json={
            "refresh_token": second_pair["refresh_token"],
        },
    )

    assert latest_refresh_response.status_code == 401


def test_fake_refresh_token_does_not_revoke_real_session(
    auth_api_client: TestClient,
) -> None:
    auth_api_client.post(
        "/api/v1/auth/register",
        json={
            "user_id": "user_fake_refresh_001",
            "password": "AgentLearningPassword_2026",
        },
    )

    login_response = auth_api_client.post(
        "/api/v1/auth/token",
        data={
            "username": "user_fake_refresh_001",
            "password": "AgentLearningPassword_2026",
        },
    )

    token_pair = login_response.json()
    session_id = token_pair["refresh_token"].split(
        ".",
        maxsplit=1,
    )[0]

    fake_refresh_response = auth_api_client.post(
        "/api/v1/auth/refresh",
        json={
            "refresh_token": f"{session_id}.fake-secret",
        },
    )

    assert fake_refresh_response.status_code == 401

    me_response = auth_api_client.get(
        "/api/v1/auth/me",
        headers={
            "Authorization": (
                f"Bearer {token_pair['access_token']}"
            ),
        },
    )

    assert me_response.status_code == 200


def test_logout_revokes_access_token_session(
    auth_api_client: TestClient,
) -> None:
    auth_api_client.post(
        "/api/v1/auth/register",
        json={
            "user_id": "user_004",
            "password": "AgentLearningPassword_2026",
        },
    )

    login_response = auth_api_client.post(
        "/api/v1/auth/token",
        data={
            "username": "user_004",
            "password": "AgentLearningPassword_2026",
        },
    )

    token_pair = login_response.json()

    logout_response = auth_api_client.post(
        "/api/v1/auth/logout",
        json={
            "refresh_token": token_pair["refresh_token"],
        },
    )

    assert logout_response.status_code == 204

    me_response = auth_api_client.get(
        "/api/v1/auth/me",
        headers={
            "Authorization": (
                f"Bearer {token_pair['access_token']}"
            ),
        },
    )

    assert me_response.status_code == 401


def test_logout_all_invalidates_multiple_sessions(
    auth_api_client: TestClient,
) -> None:
    auth_api_client.post(
        "/api/v1/auth/register",
        json={
            "user_id": "user_005",
            "password": "AgentLearningPassword_2026",
        },
    )

    first_login = auth_api_client.post(
        "/api/v1/auth/token",
        data={
            "username": "user_005",
            "password": "AgentLearningPassword_2026",
        },
    ).json()

    second_login = auth_api_client.post(
        "/api/v1/auth/token",
        data={
            "username": "user_005",
            "password": "AgentLearningPassword_2026",
        },
    ).json()

    logout_all_response = auth_api_client.post(
        "/api/v1/auth/logout-all",
        headers={
            "Authorization": (
                f"Bearer {first_login['access_token']}"
            ),
        },
    )

    assert logout_all_response.status_code == 204

    for token_pair in [
        first_login,
        second_login,
    ]:
        me_response = auth_api_client.get(
            "/api/v1/auth/me",
            headers={
                "Authorization": (
                    f"Bearer {token_pair['access_token']}"
                ),
            },
        )

        assert me_response.status_code == 401


def test_invalid_login_returns_401(
    auth_api_client: TestClient,
) -> None:
    auth_api_client.post(
        "/api/v1/auth/register",
        json={
            "user_id": "user_002",
            "password": "AgentLearningPassword_2026",
        },
    )

    response = auth_api_client.post(
        "/api/v1/auth/token",
        data={
            "username": "user_002",
            "password": "WrongPassword_2026",
        },
    )

    assert response.status_code == 401
