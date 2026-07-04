from sqlalchemy import text

from agent_learning.persistence.postgres_state_store import (
    PostgresRunStateStore,
)
from agent_learning.schemas.agent_schema import (
    AgentState,
    ToolApprovalRequest,
    ToolCall,
)
from test.factories import make_task_request


def reset_postgres_test_data(
    store: PostgresRunStateStore,
) -> None:
    """
    清理测试数据库中的 Agent 数据。
    """
    with store.session_factory.begin() as session:
        session.execute(
            text(
                "TRUNCATE TABLE "
                "agent_run_events, "
                "agent_run_approvals, "
                "agent_runs "
                "RESTART IDENTITY CASCADE"
            )
        )


def create_pending_approval() -> ToolApprovalRequest:
    return ToolApprovalRequest(
        tool_call=ToolCall(
            tool_name="send_notification_like",
            arguments={
                "text": "internal approval test content",
                "channel": "test",
            },
        ),
        plan_step_id=1,
        side_effect_level="side_effecting",
        is_idempotent=False,
        decision_reason="Need to send a test notification.",
    )


def test_postgres_store_inserts_and_updates_approval(
    postgres_store: PostgresRunStateStore,
) -> None:
    """
    第一次保存插入 pending 审批；
    第二次保存将同一 approval_id 更新为 approved。
    """
    reset_postgres_test_data(postgres_store)

    state = AgentState(
        task_request=make_task_request(
            task="Test approval table sync."
        )
    )

    pending_approval = create_pending_approval()

    state.tool_approvals.append(
        pending_approval
    )

    postgres_store.save_snapshot(state)

    pending_records = postgres_store.list_approvals(
        run_id=state.run_id,
        approval_status="pending",
    )

    assert len(pending_records) == 1

    stored_pending = pending_records[0]

    assert stored_pending.approval_id == (
        pending_approval.approval_id
    )
    assert stored_pending.status == "pending"
    assert stored_pending.tool_call.arguments == {
        "text": "internal approval test content",
        "channel": "test",
    }

    approved_approval = pending_approval.approve(
        note="Approved test notification.",
        resolved_by_user_id="reviewer_001",
    )

    state.tool_approvals[0] = approved_approval

    postgres_store.save_snapshot(state)

    pending_records = postgres_store.list_approvals(
        run_id=state.run_id,
        approval_status="pending",
    )

    approved_records = postgres_store.list_approvals(
        run_id=state.run_id,
        approval_status="approved",
    )

    assert pending_records == []
    assert len(approved_records) == 1

    stored_approved = approved_records[0]

    assert stored_approved.approval_id == (
        pending_approval.approval_id
    )
    assert stored_approved.status == "approved"
    assert stored_approved.resolved_at is not None
    assert stored_approved.resolution_note == (
        "Approved test notification."
    )


def test_postgres_store_filters_approval_status(
    postgres_store: PostgresRunStateStore,
) -> None:
    """
    同一个 Run 中可以按 pending / approved 过滤审批记录。
    """
    reset_postgres_test_data(postgres_store)

    state = AgentState(
        task_request=make_task_request(
            task="Test approval status filters."
        )
    )

    first_approval = create_pending_approval()

    second_approval = ToolApprovalRequest(
        tool_call=ToolCall(
            tool_name="update_task_status",
            arguments={
                "target_status": "completed",
            },
        ),
        plan_step_id=2,
        side_effect_level="idempotent_write",
        is_idempotent=True,
        decision_reason="Need to update test task status.",
    )

    state.tool_approvals = [
        first_approval,
        second_approval.approve(
            note="Allow test status update.",
            resolved_by_user_id="reviewer_001",
        ),
    ]

    postgres_store.save_snapshot(state)

    pending_records = postgres_store.list_approvals(
        run_id=state.run_id,
        approval_status="pending",
    )

    approved_records = postgres_store.list_approvals(
        run_id=state.run_id,
        approval_status="approved",
    )

    all_records = postgres_store.list_approvals(
        run_id=state.run_id,
    )

    assert len(pending_records) == 1
    assert len(approved_records) == 1
    assert len(all_records) == 2
