from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import Header
from fastapi.testclient import TestClient

from agent_learning.api.app import create_app
from agent_learning.api.auth import (
    get_current_actor,
)
from agent_learning.api.dependencies import (
    get_agent_run_service,
)
from agent_learning.api.services import (
    AgentRunService,
)
from agent_learning.schemas.agent_schema import (
    TaskRequest,
)
from agent_learning.schemas.auth_schema import (
    ActorContext,
    ActorRole,
)
from agent_learning.storage import RunStateStore
from test.test_api_approvals import FakeApprovalApiAgent


def actor_headers(
    user_id: str,
    role: str = "user",
) -> dict[str, str]:
    return {
        "X-User-Id": user_id,
        "X-User-Role": role,
    }


def fake_current_actor_from_headers(
    x_user_id: str = Header(
        "test_user",
        alias="X-User-Id",
    ),
    x_user_role: ActorRole = Header(
        "user",
        alias="X-User-Role",
    ),
) -> ActorContext:
    return ActorContext(
        user_id=x_user_id,
        role=x_user_role,
    )


@pytest.fixture
def authorization_api_client(
    tmp_path: Path,
) -> Iterator[tuple[TestClient, RunStateStore]]:
    state_store = RunStateStore(
        root_dir=tmp_path / "agent_runs"
    )

    def fake_agent_factory(
        current_state_store: RunStateStore,
    ) -> Any:
        return FakeApprovalApiAgent(
            state_store=current_state_store
        )

    service = AgentRunService(
        state_store=state_store,
        agent_factory=fake_agent_factory,
    )

    app = create_app()

    app.dependency_overrides[
        get_agent_run_service
    ] = lambda: service
    app.dependency_overrides[
        get_current_actor
    ] = fake_current_actor_from_headers

    with TestClient(app) as client:
        yield client, state_store

    app.dependency_overrides.clear()


def create_waiting_run_for_user(
    client: TestClient,
    user_id: str,
) -> dict:
    response = client.post(
        "/api/v1/runs",
        headers=actor_headers(user_id),
        json={
            "user_id": "spoofed_user_id",
            "task": "Create a waiting approval run.",
            "priority": "high",
        },
    )

    assert response.status_code == 201

    return response.json()


def test_create_run_uses_header_identity(
    authorization_api_client: tuple[
        TestClient,
        RunStateStore,
    ],
) -> None:
    client, state_store = authorization_api_client

    body = create_waiting_run_for_user(
        client=client,
        user_id="owner_001",
    )

    assert body["task"]["user_id"] == "owner_001"

    persisted_state = state_store.load_snapshot(
        body["run_id"]
    )

    assert isinstance(
        persisted_state.task_request,
        TaskRequest,
    )
    assert persisted_state.task_request.user_id == "owner_001"


def test_user_cannot_read_other_users_run(
    authorization_api_client: tuple[
        TestClient,
        RunStateStore,
    ],
) -> None:
    client, _ = authorization_api_client

    body = create_waiting_run_for_user(
        client=client,
        user_id="owner_002",
    )

    response = client.get(
        f"/api/v1/runs/{body['run_id']}",
        headers=actor_headers("other_user"),
    )

    assert response.status_code == 404


def test_user_cannot_read_global_approval_queue(
    authorization_api_client: tuple[
        TestClient,
        RunStateStore,
    ],
) -> None:
    client, _ = authorization_api_client

    create_waiting_run_for_user(
        client=client,
        user_id="owner_003",
    )

    response = client.get(
        "/api/v1/approvals",
        headers=actor_headers("owner_003"),
    )

    assert response.status_code == 403


def test_approver_can_read_queue_and_resolve_approval(
    authorization_api_client: tuple[
        TestClient,
        RunStateStore,
    ],
) -> None:
    client, state_store = authorization_api_client

    body = create_waiting_run_for_user(
        client=client,
        user_id="owner_004",
    )

    queue_response = client.get(
        "/api/v1/approvals",
        headers=actor_headers(
            "reviewer_004",
            role="approver",
        ),
    )

    assert queue_response.status_code == 200

    queue_body = queue_response.json()

    assert len(queue_body["approvals"]) == 1
    assert queue_body["approvals"][0]["run_id"] == body["run_id"]
    assert queue_body["approvals"][0]["requester_user_id"] == (
        "owner_004"
    )

    approval_id = queue_body["approvals"][0]["approval"][
        "approval_id"
    ]

    approval_response = client.post(
        (
            f"/api/v1/runs/{body['run_id']}"
            f"/approvals/{approval_id}/approve"
        ),
        headers=actor_headers(
            "reviewer_004",
            role="approver",
        ),
        json={
            "expected_revision": body["state_revision"],
            "note": "Approved by queue reviewer.",
        },
    )

    assert approval_response.status_code == 200

    persisted_state = state_store.load_snapshot(
        body["run_id"]
    )

    assert persisted_state.tool_approvals[
        0
    ].resolved_by_user_id == "reviewer_004"
