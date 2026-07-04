from typing import Any

from agent_learning.schemas.agent_schema import (
    AgentState,
    PlanStep,
    TaskPlan,
    TextInputArgs,
    ToolCall,
    ToolExecutionRecord,
    ToolResult,
)
from agent_learning.tools.base import BaseTool

from test.factories import make_task_request


class SendEmailLikeTool(BaseTool):
    name = "send_email_like"
    description = "Test-only side-effecting tool."
    args_schema = TextInputArgs
    side_effect_level = "side_effecting"
    is_idempotent = False

    def run(self, **kwargs: Any) -> ToolResult:
        return ToolResult(
            success=True,
            result={
                "message": "sent"
            }
        )


def make_running_state(
    *,
    tool_name: str,
    arguments: dict[str, Any]
) -> AgentState:
    running_execution = ToolExecutionRecord(
        tool_call=ToolCall(
            tool_name=tool_name,
            arguments=arguments
        ),
        plan_step_id=1
    )

    return AgentState(
        task_request=make_task_request(
            task="test interrupted tool recovery policy"
        ),
        run_status="running",
        plan=TaskPlan(
            steps=[
                PlanStep(
                    step_id=1,
                    goal="finish current step",
                    success_criteria="step has enough result",
                    status="in_progress"
                )
            ]
        ),
        current_plan_step_index=0,
        tool_executions=[
            running_execution
        ]
    )


def test_side_effecting_interrupted_tool_requires_review(
    simple_agent,
    state_store
) -> None:
    side_effect_tool = SendEmailLikeTool()
    simple_agent.tools[side_effect_tool.name] = side_effect_tool

    state = make_running_state(
        tool_name="send_email_like",
        arguments={
            "text": "send a notification"
        }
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
    assert "cannot be recovered automatically" in (
        loaded_state.termination_reason
    )

    execution = loaded_state.tool_executions[0]

    assert execution.status == "running"
    assert execution.result is None
    assert loaded_state.last_checkpoint_reason == (
        "resume_requires_human_review"
    )


def test_interrupted_read_only_call_does_not_block_same_retry(
    simple_agent
) -> None:
    state = make_running_state(
        tool_name="read_text_file",
        arguments={
            "relative_path": "demo.txt"
        }
    )

    running_execution = state.tool_executions[0]

    state.tool_executions[0] = running_execution.mark_finished(
        ToolResult(
            success=False,
            error="interrupted before result was persisted",
            error_type="interrupted_execution",
            retryable=True
        )
    )

    seen = simple_agent.has_seen_tool_call(
        state=state,
        tool_name="read_text_file",
        arguments={
            "relative_path": "demo.txt"
        }
    )

    assert seen is False


def test_normal_retryable_failure_still_blocks_exact_repeat(
    simple_agent
) -> None:
    state = make_running_state(
        tool_name="read_text_file",
        arguments={
            "relative_path": "missing.txt"
        }
    )

    running_execution = state.tool_executions[0]

    state.tool_executions[0] = running_execution.mark_finished(
        ToolResult(
            success=False,
            error="file not found",
            error_type="execution_error",
            retryable=True
        )
    )

    seen = simple_agent.has_seen_tool_call(
        state=state,
        tool_name="read_text_file",
        arguments={
            "relative_path": "missing.txt"
        }
    )

    assert seen is True
