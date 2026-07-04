import pytest
from pydantic import ValidationError

from agent_learning.schemas.agent_schema import (
    PlanStep,
    TaskPlan,
    ToolCall,
    ToolDecision,
    ToolExecutionRecord,
    ToolResult,
)


def test_task_plan_accepts_continuous_step_ids() -> None:
    """
    step_id 从 1 开始且连续时，TaskPlan 应创建成功。
    """
    plan = TaskPlan(
        steps=[
            PlanStep(
                step_id=1,
                goal="统计单词数量",
                success_criteria="获得单词总数"
            ),
            PlanStep(
                step_id=2,
                goal="提取关键词",
                success_criteria="获得关键词列表"
            ),
        ]
    )

    assert len(plan.steps) == 2
    assert plan.steps[0].step_id == 1
    assert plan.steps[1].step_id == 2


@pytest.mark.parametrize(
    "step_ids",
    [
        [1, 3],
        [2, 3],
    ],
    ids=[
        "skip_step_id_2",
        "does_not_start_from_1",
    ]
)
def test_task_plan_rejects_non_continuous_step_ids(
    step_ids: list[int]
) -> None:
    """
    step_id 不连续，或没有从 1 开始时，
    TaskPlan 应拒绝创建。
    """
    with pytest.raises(ValidationError):
        TaskPlan(
            steps=[
                PlanStep(
                    step_id=step_ids[0],
                    goal="执行第一个步骤",
                    success_criteria="第一个步骤完成"
                ),
                PlanStep(
                    step_id=step_ids[1],
                    goal="执行第二个步骤",
                    success_criteria="第二个步骤完成"
                ),
            ]
        )


@pytest.mark.parametrize(
    ("goal", "success_criteria", "expected_goal", "expected_criteria"),
    [
        (
            "  统计单词数量  ",
            "  获得单词总数  ",
            "统计单词数量",
            "获得单词总数",
        ),
        (
            "\n提取关键词\t",
            " \n获得关键词列表 ",
            "提取关键词",
            "获得关键词列表",
        ),
    ],
    ids=[
        "spaces_are_stripped",
        "newlines_and_tabs_are_stripped",
    ]
)
def test_plan_step_strips_text_fields(
    goal: str,
    success_criteria: str,
    expected_goal: str,
    expected_criteria: str
) -> None:
    """
    goal 与 success_criteria 应去除首尾空白。
    """
    step = PlanStep(
        step_id=1,
        goal=goal,
        success_criteria=success_criteria
    )

    assert step.goal == expected_goal
    assert step.success_criteria == expected_criteria


@pytest.mark.parametrize(
    ("goal", "success_criteria"),
    [
        ("   ", "获得单词总数"),
        ("\n\t", "获得单词总数"),
        ("统计单词数量", "   "),
    ],
    ids=[
        "blank_goal",
        "blank_goal_with_newline_and_tab",
        "blank_success_criteria",
    ]
)
def test_plan_step_rejects_blank_text_fields(
    goal: str,
    success_criteria: str
) -> None:
    """
    goal 与 success_criteria 不能只是空格、换行或制表符。
    """
    with pytest.raises(ValidationError):
        PlanStep(
            step_id=1,
            goal=goal,
            success_criteria=success_criteria
        )


def test_tool_decision_accepts_valid_tool_action() -> None:
    """
    action=tool 且 tool_name 存在时，应创建成功。
    """
    decision = ToolDecision(
        action="tool",
        tool_name="count_words",
        arguments={
            "text": "Agent can call tools."
        },
        reason="用户要求统计英文单词数量。"
    )

    assert decision.action == "tool"
    assert decision.tool_name == "count_words"
    assert decision.arguments == {
        "text": "Agent can call tools."
    }


@pytest.mark.parametrize(
    "payload",
    [
        {
            "action": "tool",
            "tool_name": None,
            "arguments": {},
            "reason": "需要调用工具。",
        },
        {
            "action": "complete_step",
            "tool_name": "count_words",
            "arguments": {},
            "reason": "步骤已经完成。",
        },
        {
            "action": "complete_step",
            "tool_name": None,
            "arguments": {
                "text": "hello"
            },
            "reason": "步骤已经完成。",
        },
        {
            "action": "finish",
            "tool_name": "count_words",
            "arguments": {},
            "reason": "任务无法继续。",
        },
    ],
    ids=[
        "tool_without_tool_name",
        "complete_step_with_tool_name",
        "complete_step_with_arguments",
        "finish_with_tool_name",
    ]
)
def test_tool_decision_rejects_invalid_action_field_combinations(
    payload: dict
) -> None:
    """
    ToolDecision 的 action、tool_name、arguments
    必须满足跨字段约束。
    """
    with pytest.raises(ValidationError):
        ToolDecision(**payload)


def test_tool_execution_record_starts_as_running() -> None:
    """
    新建 ToolExecutionRecord 时默认是 running，
    且 result 必须为 None。
    """
    execution = ToolExecutionRecord(
        tool_call=ToolCall(
            tool_name="count_words",
            arguments={
                "text": "Agent can call tools."
            }
        ),
        plan_step_id=1
    )

    assert execution.status == "running"
    assert execution.result is None
    assert execution.plan_step_id == 1


@pytest.mark.parametrize(
    ("result", "expected_status"),
    [
        (
            ToolResult(
                success=True,
                result={
                    "word_count": 4
                }
            ),
            "succeeded",
        ),
        (
            ToolResult(
                success=False,
                error="工具参数校验失败。",
                error_type="validation_error",
                retryable=True
            ),
            "failed",
        ),
        (
            ToolResult(
                success=False,
                error="工具内部异常。",
                error_type="execution_error",
                retryable=False
            ),
            "failed",
        ),
    ],
    ids=[
        "successful_result",
        "retryable_validation_failure",
        "non_retryable_execution_failure",
    ]
)
def test_running_execution_marks_finished_correctly(
    result: ToolResult,
    expected_status: str
) -> None:
    """
    running 状态的执行记录：
    - 成功结果应转为 succeeded；
    - 失败结果应转为 failed；
    - execution_id 必须保持不变。
    """
    running_execution = ToolExecutionRecord(
        tool_call=ToolCall(
            tool_name="count_words",
            arguments={
                "text": "hello world"
            }
        ),
        plan_step_id=1
    )

    finished_execution = running_execution.mark_finished(result)

    assert finished_execution.status == expected_status
    assert finished_execution.result == result

    assert (
        finished_execution.execution_id
        == running_execution.execution_id
    )

    assert (
        finished_execution.tool_call
        == running_execution.tool_call
    )

    assert (
        finished_execution.plan_step_id
        == running_execution.plan_step_id
    )


def test_finished_execution_cannot_finish_again() -> None:
    """
    已经结束的执行记录不能再次 mark_finished。
    """
    running_execution = ToolExecutionRecord(
        tool_call=ToolCall(
            tool_name="count_words",
            arguments={
                "text": "hello world"
            }
        ),
        plan_step_id=1
    )

    success_result = ToolResult(
        success=True,
        result={
            "word_count": 2
        }
    )

    finished_execution = running_execution.mark_finished(
        success_result
    )

    with pytest.raises(ValueError):
        finished_execution.mark_finished(success_result)
