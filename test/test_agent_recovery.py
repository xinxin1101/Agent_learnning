from pathlib import Path

from agent_learning.schemas.agent_schema import (
    AgentState,
    PlanStep,
    TaskPlan,
    ToolCall,
    ToolExecutionRecord,
)
from agent_learning.storage import RunStateStore

from test.factories import make_task_request


def test_resume_allows_safe_state_without_running_tool(
    simple_agent,
    tmp_path: Path
) -> None:
    """
    中断快照中没有 running 工具调用时，
    Agent 可以安全恢复。
    """
    store = RunStateStore(
        root_dir=tmp_path
    )

    simple_agent.state_store = store

    state = AgentState(
        task_request=make_task_request(
            task="恢复一个尚未开始工具调用的任务。"
        ),
        run_status="running",
        plan=TaskPlan(
            steps=[
                PlanStep(
                    step_id=1,
                    goal="读取演示文件。",
                    success_criteria="获得文件内容。",
                    status="in_progress"
                )
            ]
        ),
        current_plan_step_index=0
    )

    store.save_snapshot(state)

    loaded_state = store.load_snapshot(
        state.run_id
    )

    can_resume = simple_agent.prepare_state_for_resume(
        loaded_state
    )

    assert can_resume is True

    assert loaded_state.run_status == "running"

    assert loaded_state.last_checkpoint_reason == (
        "run_resumed"
    )

    assert "Agent run resumed from persisted snapshot." in (
        loaded_state.steps
    )

    persisted_state = store.load_snapshot(
        state.run_id
    )

    assert persisted_state.run_status == "running"

    assert persisted_state.last_checkpoint_reason == (
        "run_resumed"
    )


def test_resume_converts_read_only_running_tool_to_retryable_failure(
    simple_agent,
    tmp_path: Path
) -> None:
    """
    中断时若存在 running 工具调用，
    Agent 不允许自动恢复。
    """
    store = RunStateStore(
        root_dir=tmp_path
    )

    simple_agent.state_store = store

    unknown_execution = ToolExecutionRecord(
        tool_call=ToolCall(
            tool_name="read_text_file",
            arguments={
                "relative_path": "demo.txt"
            }
        ),
        plan_step_id=1
    )

    state = AgentState(
        task_request=make_task_request(
            task="恢复一个工具执行中被中断的任务。"
        ),
        run_status="running",
        plan=TaskPlan(
            steps=[
                PlanStep(
                    step_id=1,
                    goal="读取演示文件。",
                    success_criteria="获得文件内容。",
                    status="in_progress"
                )
            ]
        ),
        current_plan_step_index=0,
        tool_executions=[
            unknown_execution
        ]
    )

    store.save_snapshot(state)

    loaded_state = store.load_snapshot(
        state.run_id
    )

    can_resume = simple_agent.prepare_state_for_resume(
        loaded_state
    )

    assert can_resume is True
    execution = loaded_state.tool_executions[0]

    assert execution.status == "failed"
    assert execution.result is not None
    assert execution.result.success is False
    assert execution.result.error_type == "interrupted_execution"
    assert execution.result.retryable is True

    assert (
        loaded_state.last_checkpoint_reason
        == "resume_interrupted_read_only_tool"
    )

    persisted_state = store.load_snapshot(
        state.run_id
    )

    assert persisted_state.run_status == "running"
    assert persisted_state.tool_executions[0].status == "failed"
    assert persisted_state.tool_executions[0].result is not None
    assert (
        persisted_state.tool_executions[0].result.error_type
        == "interrupted_execution"
    )

def test_resume_requires_review_when_state_is_inconsistent(
    simple_agent,
    tmp_path: Path
) -> None:
    """
    计划步骤索引与步骤状态不一致时，
    不能自动恢复。
    """
    store = RunStateStore(
        root_dir=tmp_path
    )

    simple_agent.state_store = store

    state = AgentState(
        task_request=make_task_request(
            task="恢复一个状态不一致的任务。"
        ),
        run_status="running",
        plan=TaskPlan(
            steps=[
                PlanStep(
                    step_id=1,
                    goal="第一步。",
                    success_criteria="第一步完成。",
                    status="pending"
                ),
                PlanStep(
                    step_id=2,
                    goal="第二步。",
                    success_criteria="第二步完成。",
                    status="pending"
                ),
            ]
        ),
        current_plan_step_index=1
    )

    store.save_snapshot(state)

    loaded_state = store.load_snapshot(
        state.run_id
    )

    can_resume = simple_agent.prepare_state_for_resume(
        loaded_state
    )

    assert can_resume is False
    assert loaded_state.run_status == "requires_review"
    assert loaded_state.termination_reason is not None
    assert "任务快照状态不一致" in loaded_state.termination_reason
    assert (
        loaded_state.last_checkpoint_reason
        == "resume_state_validation_failed"
    )


def test_terminal_status_requires_successful_final_answer(
    simple_agent
) -> None:
    """
    计划完成但最终回答尚未成功时，不能标记为 completed。
    """
    state = AgentState(
        task_request=make_task_request(
            task="测试终态判断。"
        ),
        plan=TaskPlan(
            steps=[
                PlanStep(
                    step_id=1,
                    goal="完成任务。",
                    success_criteria="任务完成。",
                    status="completed"
                )
            ]
        ),
        final_answer_success=None
    )

    assert (
        simple_agent.determine_terminal_run_status(state)
        == "failed"
    )

    state.final_answer_success = True

    assert (
        simple_agent.determine_terminal_run_status(state)
        == "completed"
    )


def test_terminal_status_prefers_blocked_over_successful_answer(
    simple_agent
) -> None:
    """
    即使最终回答生成成功，只要计划步骤被阻塞，
    整体 Run 仍然不是 completed。
    """
    state = AgentState(
        task_request=make_task_request(
            task="测试 blocked 优先级。"
        ),
        plan=TaskPlan(
            steps=[
                PlanStep(
                    step_id=1,
                    goal="读取受限文件。",
                    success_criteria="获得文件内容。",
                    status="blocked"
                )
            ]
        ),
        final_answer_success=True
    )

    assert (
        simple_agent.determine_terminal_run_status(state)
        == "blocked"
    )
