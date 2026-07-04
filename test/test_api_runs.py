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
    AgentState,
    PlanStep,
    TaskPlan,
    TaskRequest,
)
from agent_learning.schemas.auth_schema import (
    ActorContext,
    ActorRole,
)
from agent_learning.storage import RunStateStore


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


class FakeApiAgent:
    def __init__(
        self,
        state_store: RunStateStore,
    ) -> None:
        self.state_store = state_store

    def run(
        self,
        task_request: TaskRequest,
    ) -> AgentState:
        state = AgentState(
            task_request=task_request
        )

        state.record_event(
            event_type="run_created",
            actor="system",
            message="Test Agent run created.",
            payload={
                "priority": task_request.priority,
            },
        )

        state.transition_to(
            next_status="running",
            reason="Test Agent started.",
        )

        state.plan = TaskPlan(
            steps=[
                PlanStep(
                    step_id=1,
                    goal="Return a test result.",
                    success_criteria=(
                        "A fixed final answer is produced."
                    ),
                    status="completed",
                )
            ]
        )

        state.current_plan_step_index = 1

        state.record_event(
            event_type="plan_created",
            actor="llm",
            message="Test plan created.",
            payload={
                "step_count": 1,
                "step_ids": [1],
            },
        )

        state.final_answer = (
            "This is a fixed API test final answer."
        )

        state.final_answer_success = True

        state.record_event(
            event_type="run_finalized",
            actor="system",
            message="Test Agent run finalized.",
            payload={
                "final_status": "completed",
                "final_answer_success": True,
            },
        )

        state.transition_to(
            next_status="completed",
            reason="Test Agent completed all steps.",
        )

        state.mark_checkpoint(
            "fake_api_run_finalized"
        )

        self.state_store.save_snapshot(state)

        return state


@pytest.fixture
def api_client(
    tmp_path: Path,
) -> Iterator[tuple[TestClient, RunStateStore]]:
    state_store = RunStateStore(
        root_dir=tmp_path / "agent_runs"
    )

    def fake_agent_factory(
        current_state_store: RunStateStore,
    ) -> Any:
        return FakeApiAgent(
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


def test_health_endpoint(
    api_client: tuple[TestClient, RunStateStore],
) -> None:
    client, _ = api_client

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok"
    }


def test_create_agent_run_returns_safe_summary(
    api_client: tuple[TestClient, RunStateStore],
) -> None:
    client, state_store = api_client

    response = client.post(
        "/api/v1/runs",
        headers=actor_headers("user_001"),
        json={
            "task": "Complete one API test task.",
            "priority": "high",
        },
    )

    assert response.status_code == 201

    body = response.json()

    assert body["run_status"] == "completed"

    assert body["task"] == {
        "user_id": "user_001",
        "task": "Complete one API test task.",
        "priority": "high",
    }

    assert body["final_answer"] == (
        "This is a fixed API test final answer."
    )

    assert body["tool_execution_count"] == 0
    assert "tool_executions" not in body

    persisted_state = state_store.load_snapshot(
        body["run_id"]
    )

    assert persisted_state.run_status == "completed"


def test_get_agent_run_by_id(
    api_client: tuple[TestClient, RunStateStore],
) -> None:
    client, _ = api_client

    created_response = client.post(
        "/api/v1/runs",
        headers=actor_headers("user_002"),
        json={
            "task": "Create and query a run.",
            "priority": "medium",
        },
    )

    run_id = created_response.json()["run_id"]

    response = client.get(
        f"/api/v1/runs/{run_id}",
        headers=actor_headers("user_002"),
    )

    assert response.status_code == 200

    body = response.json()

    assert body["run_id"] == run_id
    assert body["run_status"] == "completed"
    assert body["event_count"] >= 4


def test_get_agent_run_events(
    api_client: tuple[TestClient, RunStateStore],
) -> None:
    client, _ = api_client

    created_response = client.post(
        "/api/v1/runs",
        headers=actor_headers("user_003"),
        json={
            "task": "Query run events.",
            "priority": "low",
        },
    )

    run_id = created_response.json()["run_id"]

    response = client.get(
        f"/api/v1/runs/{run_id}/events",
        headers=actor_headers("user_003"),
    )

    assert response.status_code == 200

    body = response.json()

    assert body["run_id"] == run_id

    events = body["events"]

    assert len(events) >= 4

    assert [
        event["sequence"]
        for event in events
    ] == list(
        range(
            1,
            len(events) + 1
        )
    )

    assert events[0]["event_type"] == (
        "run_created"
    )

    assert all(
        "result" not in event["payload"]
        for event in events
    )


def test_get_agent_run_events_supports_sequence_pagination(
    api_client: tuple[TestClient, RunStateStore],
) -> None:
    client, _ = api_client

    created_response = client.post(
        "/api/v1/runs",
        headers=actor_headers("user_004"),
        json={
            "task": "Query paginated run events.",
            "priority": "low",
        },
    )

    run_id = created_response.json()["run_id"]

    response = client.get(
        f"/api/v1/runs/{run_id}/events",
        headers=actor_headers("user_004"),
        params={
            "after_sequence": 2,
            "limit": 2,
        },
    )

    assert response.status_code == 200

    events = response.json()["events"]

    assert len(events) == 2

    assert [
        event["sequence"]
        for event in events
    ] == [3, 4]


def test_get_unknown_run_returns_404(
    api_client: tuple[TestClient, RunStateStore],
) -> None:
    client, _ = api_client

    response = client.get(
        "/api/v1/runs/not_existing_run",
        headers=actor_headers("user_404"),
    )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Agent Run not found."
    )
