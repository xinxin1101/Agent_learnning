from agent_learning.api.schemas import (
    AgentEventResponse,
    AgentRunEventsResponse,
    AgentRunResponse,
    ApprovalQueueItemResponse,
    PlanStepResponse,
    TaskSummaryResponse,
    ToolApprovalResponse,
)
from agent_learning.schemas.agent_schema import (
    AgentEvent,
    AgentState,
    ApprovalQueueItem,
    ToolApprovalRequest,
)


def get_pending_approval(
    state: AgentState,
) -> ToolApprovalRequest | None:
    pending_approvals = [
        approval
        for approval in state.tool_approvals
        if approval.status == "pending"
    ]

    if not pending_approvals:
        return None

    if len(pending_approvals) > 1:
        raise RuntimeError(
            "Multiple pending approval requests found."
        )

    return pending_approvals[0]


def to_tool_approval_response(
    approval: ToolApprovalRequest,
) -> ToolApprovalResponse:
    argument_keys = sorted(
        str(key)
        for key in approval.tool_call.arguments.keys()
    )

    return ToolApprovalResponse(
        approval_id=approval.approval_id,
        status=approval.status,
        tool_name=approval.tool_call.tool_name,
        argument_keys=argument_keys,
        plan_step_id=approval.plan_step_id,
        side_effect_level=approval.side_effect_level,
        is_idempotent=approval.is_idempotent,
        decision_reason=approval.decision_reason,
        requested_at=approval.requested_at,
        resolved_at=approval.resolved_at,
        has_resolution_note=(
            approval.resolution_note is not None
        ),
    )


def to_approval_queue_item_response(
    item: ApprovalQueueItem,
) -> ApprovalQueueItemResponse:
    return ApprovalQueueItemResponse(
        run_id=item.run_id,
        requester_user_id=item.requester_user_id,
        approval=to_tool_approval_response(
            item.approval
        ),
    )


def to_agent_run_response(
    state: AgentState,
) -> AgentRunResponse:
    current_plan_step_id: int | None = None

    if (
        state.plan is not None
        and 0
        <= state.current_plan_step_index
        < len(state.plan.steps)
    ):
        current_plan_step_id = state.plan.steps[
            state.current_plan_step_index
        ].step_id

    plan_steps: list[PlanStepResponse] = []

    if state.plan is not None:
        plan_steps = [
            PlanStepResponse(
                step_id=step.step_id,
                goal=step.goal,
                success_criteria=step.success_criteria,
                status=step.status,
            )
            for step in state.plan.steps
        ]

    pending_approval = get_pending_approval(state)

    return AgentRunResponse(
        run_id=state.run_id,
        state_revision=state.state_revision,
        task=TaskSummaryResponse(
            user_id=state.task_request.user_id,
            task=state.task_request.task,
            priority=state.task_request.priority,
        ),
        run_status=state.run_status,
        run_status_reason=state.run_status_reason,
        created_at=state.created_at,
        updated_at=state.updated_at,
        current_plan_step_index=(
            state.current_plan_step_index
        ),
        current_plan_step_id=current_plan_step_id,
        plan_steps=plan_steps,
        tool_execution_count=len(
            state.tool_executions
        ),
        approval_count=len(state.tool_approvals),
        approvals=[
            to_tool_approval_response(approval)
            for approval in state.tool_approvals
        ],
        event_count=len(state.events),
        pending_approval=(
            to_tool_approval_response(
                pending_approval
            )
            if pending_approval is not None
            else None
        ),
        final_answer=state.final_answer,
        final_answer_success=state.final_answer_success,
        termination_reason=state.termination_reason,
        last_checkpoint_reason=(
            state.last_checkpoint_reason
        ),
    )


def to_agent_event_response(
    event: AgentEvent,
) -> AgentEventResponse:
    return AgentEventResponse(
        event_id=event.event_id,
        sequence=event.sequence,
        event_type=event.event_type,
        actor=event.actor,
        message=event.message,
        payload=dict(event.payload),
        occurred_at=event.occurred_at,
    )


def to_agent_run_events_response(
    state: AgentState,
) -> AgentRunEventsResponse:
    return AgentRunEventsResponse(
        run_id=state.run_id,
        events=[
            to_agent_event_response(event)
            for event in state.events
        ],
    )
