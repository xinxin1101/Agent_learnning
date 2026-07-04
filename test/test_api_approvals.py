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
    ToolApprovalRequest,
    ToolCall,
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


class FakeApprovalApiAgent:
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
        )

        state.transition_to(
            next_status="running",
            reason="Test Agent started.",
        )

        state.plan = TaskPlan(
            steps=[
                PlanStep(
                    step_id=1,
                    goal="Send a test notification.",
                    success_criteria=(
                        "The notification approval has a result."
                    ),
                    status="in_progress",
                )
            ]
        )

        state.record_event(
            event_type="plan_created",
            actor="llm",
            message="Test plan created.",
            payload={
                "step_count": 1,
                "step_ids": [1],
            },
        )

        approval = ToolApprovalRequest(
            tool_call=ToolCall(
                tool_name="send_notification_like",
                arguments={
                    "text": "sensitive-test-message",
                },
            ),
            plan_step_id=1,
            side_effect_level="side_effecting",
            is_idempotent=False,
            decision_reason=(
                "Need to send a notification to finish the task."
            ),
        )

        state.tool_approvals.append(approval)

        state.record_event(
            event_type="tool_approval_requested",
            actor="system",
            message="Test approval requested.",
            payload={
                "approval_id": approval.approval_id,
                "tool_name": (
                    "send_notification_like"
                ),
            },
        )

        state.transition_to(
            next_status="awaiting_approval",
            reason="Test tool call is awaiting human approval.",
        )

        state.mark_checkpoint(
            "fake_api_approval_requested"
        )

        self.state_store.save_snapshot(state)

        return state

    def approve_tool_approval(
        self,
        run_id: str,
        approval_id: str,
        resolved_by_user_id: str,
        note: str | None = None,
        expected_revision: int | None = None,
    ) -> AgentState:
        state = self.state_store.load_snapshot(
            run_id
        )

        approval = next(
            approval_item
            for approval_item in state.tool_approvals
            if approval_item.approval_id == approval_id
        )

        approved_approval = approval.approve(
            note=note,
            resolved_by_user_id=resolved_by_user_id,
        )

        for index, approval_item in enumerate(
            state.tool_approvals
        ):
            if (
                approval_item.approval_id
                == approval_id
            ):
                state.tool_approvals[index] = (
                    approved_approval
                )
                break

        state.record_event(
            event_type="tool_approval_approved",
            actor="human",
            message="Test approval approved.",
            payload={
                "approval_id": approval_id,
                "has_note": note is not None,
            },
        )

        state.transition_to(
            next_status="running",
            reason="Test approval granted.",
        )

        assert state.plan is not None

        state.plan.steps[0].status = "completed"
        state.current_plan_step_index = 1

        state.final_answer = (
            "The test notification was approved and completed."
        )

        state.final_answer_success = True

        state.record_event(
            event_type="run_finalized",
            actor="system",
            message="Test Agent run completed.",
            payload={
                "final_status": "completed",
            },
        )

        state.transition_to(
            next_status="completed",
            reason="Test task completed.",
        )

        state.mark_checkpoint(
            "fake_api_approval_approved"
        )

        self.state_store.save_snapshot(state)

        return state

    def reject_tool_approval(
        self,
        run_id: str,
        approval_id: str,
        resolved_by_user_id: str,
        note: str | None = None,
        expected_revision: int | None = None,
    ) -> AgentState:
        state = self.state_store.load_snapshot(
            run_id
        )

        approval = next(
            approval_item
            for approval_item in state.tool_approvals
            if approval_item.approval_id == approval_id
        )

        rejected_approval = approval.reject(
            note=note,
            resolved_by_user_id=resolved_by_user_id,
        )

        for index, approval_item in enumerate(
            state.tool_approvals
        ):
            if (
                approval_item.approval_id
                == approval_id
            ):
                state.tool_approvals[index] = (
                    rejected_approval
                )
                break

        state.record_event(
            event_type="tool_approval_rejected",
            actor="human",
            message="Test approval rejected.",
            payload={
                "approval_id": approval_id,
                "has_note": note is not None,
            },
        )

        assert state.plan is not None

        state.plan.steps[0].status = "blocked"

        state.termination_reason = (
            "Human rejected high-risk tool call: "
            "send_notification_like."
        )

        state.final_answer = (
            "The test notification was rejected and not executed."
        )

        state.final_answer_success = True

        state.record_event(
            event_type="run_finalized",
            actor="system",
            message="Test Agent run blocked.",
            payload={
                "final_status": "blocked",
            },
        )

        state.transition_to(
            next_status="blocked",
            reason="Test approval rejected.",
        )

        state.mark_checkpoint(
            "fake_api_approval_rejected"
        )

        self.state_store.save_snapshot(state)

        return state


@pytest.fixture
def approval_api_client(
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


def create_waiting_run(
    client: TestClient,
) -> dict:
    response = client.post(
        "/api/v1/runs",
        headers=actor_headers("user_approval_001"),
        json={
            "task": "Send a test notification.",
            "priority": "high",
        },
    )

    assert response.status_code == 201

    body = response.json()

    assert body["run_status"] == (
        "awaiting_approval"
    )

    assert body["pending_approval"] is not None
    assert body["state_revision"] >= 1

    return body


def test_approve_pending_tool_approval(
    approval_api_client: tuple[TestClient, RunStateStore],
) -> None:
    client, state_store = approval_api_client

    waiting_run = create_waiting_run(client)

    run_id = waiting_run["run_id"]

    approval_id = waiting_run[
        "pending_approval"
    ]["approval_id"]

    response = client.post(
        (
            f"/api/v1/runs/{run_id}"
            f"/approvals/{approval_id}/approve"
        ),
        headers=actor_headers(
            "reviewer_001",
            role="approver",
        ),
        json={
            "expected_revision": waiting_run["state_revision"],
            "note": "Approved for test execution.",
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["run_status"] == "completed"
    assert body["pending_approval"] is None
    assert body["approval_count"] == 1
    assert body["approvals"][0]["status"] == "approved"
    assert body["approvals"][0]["has_resolution_note"] is True

    assert "sensitive-test-message" not in response.text
    assert "Approved for test execution." not in response.text

    persisted_state = state_store.load_snapshot(
        run_id
    )

    assert persisted_state.run_status == "completed"
    assert persisted_state.tool_approvals[0].status == (
        "approved"
    )
    assert persisted_state.tool_approvals[
        0
    ].resolution_note == (
        "Approved for test execution."
    )
    assert persisted_state.tool_approvals[
        0
    ].resolved_by_user_id == "reviewer_001"


def test_list_agent_run_approvals_hides_sensitive_values(
    approval_api_client: tuple[TestClient, RunStateStore],
) -> None:
    client, _ = approval_api_client

    waiting_run = create_waiting_run(client)

    run_id = waiting_run["run_id"]

    response = client.get(
        f"/api/v1/runs/{run_id}/approvals",
        headers=actor_headers("user_approval_001"),
        params={
            "status": "pending",
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["run_id"] == run_id

    approvals = body["approvals"]

    assert len(approvals) == 1

    approval = approvals[0]

    assert approval["status"] == "pending"
    assert approval["tool_name"] == (
        "send_notification_like"
    )
    assert approval["argument_keys"] == ["text"]

    assert "sensitive-test-message" not in response.text
    assert "resolution_note" not in approval


def test_reject_pending_tool_approval(
    approval_api_client: tuple[TestClient, RunStateStore],
) -> None:
    client, state_store = approval_api_client

    waiting_run = create_waiting_run(client)

    run_id = waiting_run["run_id"]

    approval_id = waiting_run[
        "pending_approval"
    ]["approval_id"]

    response = client.post(
        (
            f"/api/v1/runs/{run_id}"
            f"/approvals/{approval_id}/reject"
        ),
        headers=actor_headers(
            "reviewer_001",
            role="approver",
        ),
        json={
            "expected_revision": waiting_run["state_revision"],
            "note": "Not allowed now.",
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["run_status"] == "blocked"
    assert body["pending_approval"] is None
    assert body["tool_execution_count"] == 0
    assert body["approvals"][0]["status"] == "rejected"
    assert body["termination_reason"] == (
        "Human rejected high-risk tool call: "
        "send_notification_like."
    )

    assert "sensitive-test-message" not in response.text
    assert "Not allowed now." not in response.text

    persisted_state = state_store.load_snapshot(
        run_id
    )

    assert persisted_state.run_status == "blocked"
    assert persisted_state.tool_approvals[0].status == (
        "rejected"
    )


def test_unknown_approval_returns_404(
    approval_api_client: tuple[TestClient, RunStateStore],
) -> None:
    client, _ = approval_api_client

    waiting_run = create_waiting_run(client)

    run_id = waiting_run["run_id"]

    response = client.post(
        (
            f"/api/v1/runs/{run_id}"
            "/approvals/not_existing_approval/approve"
        ),
        headers=actor_headers(
            "reviewer_001",
            role="approver",
        ),
        json={
            "expected_revision": waiting_run["state_revision"],
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Approval request not found."
    )


def test_resolving_approval_twice_returns_409(
    approval_api_client: tuple[TestClient, RunStateStore],
) -> None:
    client, _ = approval_api_client

    waiting_run = create_waiting_run(client)

    run_id = waiting_run["run_id"]

    approval_id = waiting_run[
        "pending_approval"
    ]["approval_id"]

    first_response = client.post(
        (
            f"/api/v1/runs/{run_id}"
            f"/approvals/{approval_id}/approve"
        ),
        headers=actor_headers(
            "reviewer_001",
            role="approver",
        ),
        json={
            "expected_revision": waiting_run["state_revision"],
        },
    )

    assert first_response.status_code == 200

    second_response = client.post(
        (
            f"/api/v1/runs/{run_id}"
            f"/approvals/{approval_id}/approve"
        ),
        headers=actor_headers(
            "reviewer_001",
            role="approver",
        ),
        json={
            "expected_revision": waiting_run["state_revision"],
        },
    )

    assert second_response.status_code == 409
    assert "版本" in (
        second_response.json()["detail"]
    )


def test_blank_approval_note_is_normalized_to_none(
    approval_api_client: tuple[TestClient, RunStateStore],
) -> None:
    client, state_store = approval_api_client

    waiting_run = create_waiting_run(client)

    run_id = waiting_run["run_id"]

    approval_id = waiting_run[
        "pending_approval"
    ]["approval_id"]

    response = client.post(
        (
            f"/api/v1/runs/{run_id}"
            f"/approvals/{approval_id}/approve"
        ),
        headers=actor_headers(
            "reviewer_001",
            role="approver",
        ),
        json={
            "expected_revision": waiting_run["state_revision"],
            "note": "   ",
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["approvals"][0]["has_resolution_note"] is False

    persisted_state = state_store.load_snapshot(
        run_id
    )

    assert persisted_state.tool_approvals[0].resolution_note is None


def test_stale_approval_revision_returns_409(
    approval_api_client: tuple[TestClient, RunStateStore],
) -> None:
    client, _ = approval_api_client

    waiting_run = create_waiting_run(client)

    run_id = waiting_run["run_id"]

    approval_id = waiting_run[
        "pending_approval"
    ]["approval_id"]

    stale_revision = waiting_run[
        "state_revision"
    ]

    first_response = client.post(
        (
            f"/api/v1/runs/{run_id}"
            f"/approvals/{approval_id}/approve"
        ),
        headers=actor_headers(
            "reviewer_001",
            role="approver",
        ),
        json={
            "expected_revision": stale_revision,
            "note": "First approval.",
        },
    )

    assert first_response.status_code == 200

    second_response = client.post(
        (
            f"/api/v1/runs/{run_id}"
            f"/approvals/{approval_id}/reject"
        ),
        headers=actor_headers(
            "reviewer_002",
            role="approver",
        ),
        json={
            "expected_revision": stale_revision,
            "note": "Stale browser tab rejection.",
        },
    )

    assert second_response.status_code == 409
    assert "版本" in second_response.json()["detail"]
