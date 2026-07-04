from agent_learning.schemas.agent_schema import (
    AgentState,
    ToolApprovalRequest,
    ToolCall,
)

from test.factories import make_task_request


def test_resume_rejects_awaiting_approval_without_pending_request(
    simple_agent,
    state_store
) -> None:
    state = AgentState(
        task_request=make_task_request(
            task="test approval state consistency"
        ),
        run_status="awaiting_approval"
    )

    state_store.save_snapshot(state)

    loaded_state = state_store.load_snapshot(
        state.run_id
    )

    can_resume = simple_agent.prepare_state_for_resume(
        loaded_state
    )

    assert can_resume is False
    assert loaded_state.run_status == "requires_review"
    assert loaded_state.termination_reason is not None
    assert "awaiting_approval" in loaded_state.termination_reason
    assert loaded_state.run_status_reason == (
        "Resume state consistency validation failed."
    )


def test_resume_rejects_pending_approval_when_not_awaiting(
    simple_agent,
    state_store
) -> None:
    approval = ToolApprovalRequest(
        tool_call=ToolCall(
            tool_name="send_notification_like",
            arguments={
                "text": "test notification"
            }
        ),
        plan_step_id=1,
        side_effect_level="side_effecting",
        is_idempotent=False,
        decision_reason="test approval consistency"
    )

    state = AgentState(
        task_request=make_task_request(
            task="test stale pending approval"
        ),
        run_status="running",
        tool_approvals=[
            approval
        ]
    )

    state_store.save_snapshot(state)

    loaded_state = state_store.load_snapshot(
        state.run_id
    )

    can_resume = simple_agent.prepare_state_for_resume(
        loaded_state
    )

    assert can_resume is False
    assert loaded_state.run_status == "requires_review"
    assert loaded_state.termination_reason is not None
    assert "pending approval request" in (
        loaded_state.termination_reason
    )
    assert loaded_state.run_status_reason == (
        "Resume state consistency validation failed."
    )
