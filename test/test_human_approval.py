from typing import Any

import agent_learning.agent_runtime as agent_module

from agent_learning.schemas.agent_schema import (
    TextInputArgs,
    ToolResult,
)
from agent_learning.tools.base import BaseTool

from test.factories import (
    make_complete_step_decision_result,
    make_final_answer_result,
    make_plan_step_data,
    make_task_plan_result,
    make_task_request,
    make_tool_decision_result,
)


class SendNotificationLikeTool(BaseTool):
    name = "send_notification_like"
    description = "Test-only high-risk notification tool."
    args_schema = TextInputArgs
    side_effect_level = "side_effecting"
    is_idempotent = False

    def __init__(self) -> None:
        self.execution_count = 0

    def run(self, **kwargs: Any) -> ToolResult:
        self.execution_count += 1

        return ToolResult(
            success=True,
            result={
                "message": "sent",
                "text": kwargs["text"],
            }
        )


def build_agent_with_side_effect_tool(
    install_fake_llm,
    state_store,
    json_responses,
    text_responses,
):
    fake_llm_client = install_fake_llm(
        json_responses=json_responses,
        text_responses=text_responses
    )

    agent = agent_module.SimpleAgent(
        max_tool_steps=3,
        max_decision_rounds=5,
        state_store=state_store
    )

    side_effect_tool = SendNotificationLikeTool()
    agent.tools[side_effect_tool.name] = side_effect_tool

    return agent, side_effect_tool, fake_llm_client


def test_side_effecting_tool_pauses_for_human_approval(
    install_fake_llm,
    state_store
) -> None:
    agent, side_effect_tool, _ = build_agent_with_side_effect_tool(
        install_fake_llm=install_fake_llm,
        state_store=state_store,
        json_responses=[
            make_task_plan_result(
                steps=[
                    make_plan_step_data(
                        step_id=1,
                        goal="send notification",
                        success_criteria="notification sent"
                    )
                ]
            ),
            make_tool_decision_result(
                tool_name="send_notification_like",
                arguments={
                    "text": "send test notification"
                },
                reason="notification is needed"
            ),
        ],
        text_responses=[]
    )

    state = agent.run(
        make_task_request(
            task="send a test notification"
        )
    )

    assert state.run_status == "awaiting_approval"
    assert state.final_answer is None
    assert len(state.tool_executions) == 0
    assert side_effect_tool.execution_count == 0
    assert len(state.tool_approvals) == 1

    approval = state.tool_approvals[0]

    assert approval.status == "pending"
    assert approval.tool_call.tool_name == (
        "send_notification_like"
    )
    assert approval.side_effect_level == "side_effecting"
    assert approval.is_idempotent is False

    persisted_state = state_store.load_snapshot(
        state.run_id
    )

    assert persisted_state.run_status == "awaiting_approval"
    assert persisted_state.tool_approvals[0].status == "pending"


def test_resume_cannot_bypass_awaiting_approval(
    install_fake_llm,
    state_store
) -> None:
    agent, side_effect_tool, _ = build_agent_with_side_effect_tool(
        install_fake_llm=install_fake_llm,
        state_store=state_store,
        json_responses=[
            make_task_plan_result(
                steps=[
                    make_plan_step_data(
                        step_id=1,
                        goal="send notification",
                        success_criteria="notification sent"
                    )
                ]
            ),
            make_tool_decision_result(
                tool_name="send_notification_like",
                arguments={
                    "text": "send test notification"
                },
            ),
        ],
        text_responses=[]
    )

    waiting_state = agent.run(
        make_task_request(
            task="send a test notification"
        )
    )

    resumed_state = agent.resume(waiting_state.run_id)

    assert resumed_state.run_status == "awaiting_approval"
    assert len(resumed_state.tool_executions) == 0
    assert side_effect_tool.execution_count == 0


def test_approved_tool_executes_once_and_agent_continues(
    install_fake_llm,
    state_store
) -> None:
    agent, side_effect_tool, _ = build_agent_with_side_effect_tool(
        install_fake_llm=install_fake_llm,
        state_store=state_store,
        json_responses=[
            make_task_plan_result(
                steps=[
                    make_plan_step_data(
                        step_id=1,
                        goal="send notification",
                        success_criteria="notification sent"
                    )
                ]
            ),
            make_tool_decision_result(
                tool_name="send_notification_like",
                arguments={
                    "text": "send test notification"
                },
                reason="notification is needed"
            ),
            make_complete_step_decision_result(
                reason="notification has been sent"
            ),
        ],
        text_responses=[
            make_final_answer_result(
                text="notification completed"
            )
        ]
    )

    waiting_state = agent.run(
        make_task_request(
            task="send a test notification"
        )
    )

    approval = waiting_state.tool_approvals[0]

    final_state = agent.approve_tool_approval(
        run_id=waiting_state.run_id,
        approval_id=approval.approval_id,
        resolved_by_user_id="reviewer_001",
        note="approved for test"
    )

    assert side_effect_tool.execution_count == 1
    assert final_state.run_status == "completed"
    assert final_state.final_answer == "notification completed"
    assert final_state.plan is not None
    assert final_state.plan.steps[0].status == "completed"

    assert len(final_state.tool_approvals) == 1
    assert final_state.tool_approvals[0].status == "approved"
    assert final_state.tool_approvals[0].resolution_note == (
        "approved for test"
    )

    assert len(final_state.tool_executions) == 1
    assert final_state.tool_executions[0].status == "succeeded"
    assert final_state.tool_executions[0].tool_call.tool_name == (
        "send_notification_like"
    )

    persisted_state = state_store.load_snapshot(
        final_state.run_id
    )

    assert persisted_state.run_status == "completed"
    assert persisted_state.tool_approvals[0].status == "approved"


def test_rejected_tool_never_executes(
    install_fake_llm,
    state_store
) -> None:
    agent, side_effect_tool, _ = build_agent_with_side_effect_tool(
        install_fake_llm=install_fake_llm,
        state_store=state_store,
        json_responses=[
            make_task_plan_result(
                steps=[
                    make_plan_step_data(
                        step_id=1,
                        goal="send notification",
                        success_criteria="notification sent"
                    )
                ]
            ),
            make_tool_decision_result(
                tool_name="send_notification_like",
                arguments={
                    "text": "send test notification"
                },
                reason="notification is needed"
            ),
        ],
        text_responses=[
            make_final_answer_result(
                text="notification was rejected"
            )
        ]
    )

    waiting_state = agent.run(
        make_task_request(
            task="send a test notification"
        )
    )

    approval = waiting_state.tool_approvals[0]

    final_state = agent.reject_tool_approval(
        run_id=waiting_state.run_id,
        approval_id=approval.approval_id,
        resolved_by_user_id="reviewer_001",
        note="not allowed"
    )

    assert side_effect_tool.execution_count == 0
    assert len(final_state.tool_executions) == 0
    assert final_state.run_status == "blocked"
    assert final_state.plan is not None
    assert final_state.plan.steps[0].status == "blocked"
    assert final_state.termination_reason == (
        "Human rejected high-risk tool call: "
        "send_notification_like."
    )
    assert final_state.tool_approvals[0].status == "rejected"
    assert final_state.tool_approvals[0].resolution_note == (
        "not allowed"
    )
    assert final_state.final_answer == "notification was rejected"
