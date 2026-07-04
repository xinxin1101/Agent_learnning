from copy import deepcopy
from typing import Any

from agent_learning.schemas.llm_schemas import (
    LLMJsonResult,
    LLMResult,
)

from agent_learning.schemas.agent_schema import (
    TaskRequest,
    ToolCall,
    ToolExecutionRecord,
    ToolResult,
)


def make_task_request(
    *,
    user_id: str = "test_user",
    task: str = "测试 Agent 任务。",
    priority: str = "medium"
) -> TaskRequest:
    """
    创建测试用 TaskRequest。

    重要字段可以在测试中显式覆盖；
    无关字段使用稳定默认值。
    """
    return TaskRequest(
        user_id=user_id,
        task=task,
        priority=priority
    )


def make_plan_step_data(
    *,
    step_id: int = 1,
    goal: str = "完成当前任务。",
    success_criteria: str = "得到当前步骤的预期结果。",
    status: str = "pending"
) -> dict[str, Any]:
    """
    创建 Planner 返回的单个计划步骤字典。

    注意：这里返回的是 dict，
    因为 LLMJsonResult.data 模拟的是模型解析后的 JSON 数据。
    """
    return {
        "step_id": step_id,
        "goal": goal,
        "success_criteria": success_criteria,
        "status": status,
    }


def make_task_plan_result(
    *,
    steps: list[dict[str, Any]] | None = None
) -> LLMJsonResult:
    """
    创建 Planner 成功返回的 LLMJsonResult。

    默认生成一个步骤的计划。
    """
    if steps is None:
        steps = [
            make_plan_step_data()
        ]

    return LLMJsonResult(
        success=True,
        data={
            "steps": deepcopy(steps)
        }
    )


def make_tool_decision_result(
    *,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    reason: str = "需要调用工具完成当前步骤。"
) -> LLMJsonResult:
    """
    创建 Executor 的 tool 决策结果。
    """
    if arguments is None:
        arguments = {}

    return LLMJsonResult(
        success=True,
        data={
            "action": "tool",
            "tool_name": tool_name,
            "arguments": deepcopy(arguments),
            "reason": reason,
        }
    )


def make_complete_step_decision_result(
    *,
    reason: str = "当前计划步骤已经完成。"
) -> LLMJsonResult:
    """
    创建 Executor 的 complete_step 决策结果。
    """
    return LLMJsonResult(
        success=True,
        data={
            "action": "complete_step",
            "tool_name": None,
            "arguments": {},
            "reason": reason,
        }
    )


def make_finish_decision_result(
    *,
    reason: str = "任务无法安全继续执行。"
) -> LLMJsonResult:
    """
    创建 Executor 的 finish 决策结果。

    当前课程暂时未使用，但后面测试提前结束、
    不可恢复失败等流程时会用到。
    """
    return LLMJsonResult(
        success=True,
        data={
            "action": "finish",
            "tool_name": None,
            "arguments": {},
            "reason": reason,
        }
    )


def make_final_answer_result(
    *,
    text: str = "测试任务已完成。"
) -> LLMResult:
    """
    创建最终回答生成器成功返回的结果。
    """
    return LLMResult(
        success=True,
        text=text
    )


def make_failed_final_answer_result(
    *,
    error: str = "模拟最终回答生成失败。"
) -> LLMResult:
    """
    创建最终回答生成器失败返回的结果。

    后续测试 fallback 最终回答时使用。
    """
    return LLMResult(
        success=False,
        error=error
    )


def make_tool_result(
    *,
    success: bool = True,
    result: Any = None,
    error: str | None = None,
    error_type: str | None = None,
    retryable: bool = False
) -> ToolResult:
    """
    创建测试用 ToolResult。

    不建议在所有测试中强制使用它。
    当某个测试的 ToolResult 内容本身很关键时，
    直接写 ToolResult(...) 反而更清楚。
    """
    return ToolResult(
        success=success,
        result=deepcopy(result),
        error=error,
        error_type=error_type,
        retryable=retryable
    )


def make_tool_execution_record(
    *,
    tool_name: str = "count_words",
    arguments: dict[str, Any] | None = None,
    plan_step_id: int | None = None
) -> ToolExecutionRecord:
    """
    创建一条 running 状态的工具执行记录。

    主要用于：
    - 重复调用检测；
    - 工具执行记录状态转换测试；
    - 执行历史测试。
    """
    if arguments is None:
        arguments = {}

    return ToolExecutionRecord(
        tool_call=ToolCall(
            tool_name=tool_name,
            arguments=deepcopy(arguments)
        ),
        plan_step_id=plan_step_id
    )
