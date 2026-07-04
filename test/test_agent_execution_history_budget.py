from agent_learning.schemas.agent_schema import (
    AgentState,
    ToolCall,
    ToolExecutionRecord,
    ToolResult,
)
from test.factories import make_task_request


def make_succeeded_execution(
    *,
    tool_name: str,
    arguments: dict,
    result: dict,
    plan_step_id: int = 1
) -> ToolExecutionRecord:
    """
    创建测试用成功工具执行记录。
    """
    running_execution = ToolExecutionRecord(
        tool_call=ToolCall(
            tool_name=tool_name,
            arguments=arguments
        ),
        plan_step_id=plan_step_id
    )

    return running_execution.mark_finished(
        ToolResult(
            success=True,
            result=result
        )
    )


def test_short_execution_history_keeps_all_details(
    simple_agent
) -> None:
    """
    历史未超过总预算时，
    应保留全部详细执行记录，
    不出现“执行历史已压缩”。
    """
    simple_agent.max_tool_output_context_chars = 256
    simple_agent.max_execution_history_context_chars = 1024

    first_execution = make_succeeded_execution(
        tool_name="count_words",
        arguments={
            "text": "hello world"
        },
        result={
            "word_count": 2
        }
    )

    second_execution = make_succeeded_execution(
        tool_name="upper_text",
        arguments={
            "text": "hello"
        },
        result={
            "upper_text": "HELLO"
        }
    )

    state = AgentState(
        task_request=make_task_request(
            task="测试短执行历史。"
        ),
        tool_executions=[
            first_execution,
            second_execution,
        ]
    )

    history = simple_agent.build_execution_history(
        state
    )

    assert "执行历史已压缩" not in history

    assert "工具：count_words" in history
    assert "工具：upper_text" in history

    assert '"word_count": 2' in history
    assert '"upper_text": "HELLO"' in history


def test_long_execution_history_compresses_old_records(
    simple_agent
) -> None:
    """
    执行历史超限时：

    - 总长度必须不超过全局预算；
    - 较早记录应变成摘要；
    - 最近记录仍保留详细预览；
    - 原始结果不应被修改。
    """
    simple_agent.max_tool_output_context_chars = 256
    simple_agent.max_execution_history_context_chars = 1024

    executions: list[ToolExecutionRecord] = []

    for index in range(1, 5):
        raw_content = (
            f"RECORD_{index}_HEAD-"
            + "A" * 500
            + f"-RECORD_{index}_MIDDLE-"
            + "B" * 500
            + f"-RECORD_{index}_TAIL"
        )

        execution = make_succeeded_execution(
            tool_name=f"tool_{index}",
            arguments={
                "text": f"input_{index}"
            },
            result={
                "content": raw_content
            }
        )

        executions.append(execution)

    state = AgentState(
        task_request=make_task_request(
            task="测试执行历史全局预算。"
        ),
        tool_executions=executions
    )

    history = simple_agent.build_execution_history(
        state
    )

    assert (
        len(history)
        <= simple_agent.max_execution_history_context_chars
    )

    assert "执行历史已压缩" in history
    assert "较早记录摘要" in history
    assert "最近记录详情" in history

    assert "工具：tool_1" in history

    assert "工具：tool_4" in history
    assert "RECORD_4_HEAD-" in history
    assert "-RECORD_4_TAIL" in history

    assert "RECORD_1_MIDDLE" not in history

    assert (
        executions[0].result is not None
    )

    assert (
        "RECORD_1_MIDDLE"
        in executions[0].result.result["content"]
    )


def test_long_tool_arguments_are_truncated_in_history(
    simple_agent
) -> None:
    """
    不仅工具结果会截断，
    超长工具参数也必须截断。
    """
    simple_agent.max_tool_output_context_chars = 256
    simple_agent.max_execution_history_context_chars = 2048

    long_argument = (
        "ARGUMENT_HEAD-"
        + "X" * 500
        + "-ARGUMENT_MIDDLE_SHOULD_NOT_BE_VISIBLE-"
        + "Y" * 500
        + "-ARGUMENT_TAIL"
    )

    execution = make_succeeded_execution(
        tool_name="summarize_text",
        arguments={
            "text": long_argument
        },
        result={
            "summary": "简短摘要。"
        }
    )

    state = AgentState(
        task_request=make_task_request(
            task="测试超长工具参数。"
        ),
        tool_executions=[
            execution
        ]
    )

    history = simple_agent.build_execution_history(
        state
    )

    assert "参数已截断：True" in history

    assert "ARGUMENT_HEAD-" in history
    assert "-ARGUMENT_TAIL" in history

    assert (
        "ARGUMENT_MIDDLE_SHOULD_NOT_BE_VISIBLE"
        not in history
    )

    assert long_argument not in history

    assert (
        execution.tool_call.arguments["text"]
        == long_argument
    )
