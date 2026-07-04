import pytest

from agent_learning.schemas.agent_schema import AgentState
from test.factories import (
    make_task_request,
    make_tool_execution_record,
)


@pytest.mark.parametrize(
    (
        "previous_tool_name",
        "previous_arguments",
        "current_tool_name",
        "current_arguments",
        "expected",
    ),
    [
        (
            "count_words",
            {
                "text": "hello world"
            },
            "count_words",
            {
                "text": "hello world"
            },
            True,
        ),
        (
            "count_words",
            {
                "text": "hello world"
            },
            "count_words",
            {
                "text": "different text"
            },
            False,
        ),
        (
            "count_words",
            {
                "text": "hello world"
            },
            "upper_text",
            {
                "text": "hello world"
            },
            False,
        ),
        (
            "count_words",
            {
                "text": "hello",
                "language": "en",
            },
            "count_words",
            {
                "language": "en",
                "text": "hello",
            },
            True,
        ),
    ],
    ids=[
        "same_tool_same_arguments",
        "same_tool_different_arguments",
        "different_tool_same_arguments",
        "dictionary_key_order_should_not_matter",
    ]
)
def test_has_seen_tool_call(
    simple_agent,
    previous_tool_name: str,
    previous_arguments: dict,
    current_tool_name: str,
    current_arguments: dict,
    expected: bool
) -> None:
    """
    验证重复调用规则：

    相同工具名 + 相同参数
    → True

    工具名不同或参数不同
    → False
    """
    state = AgentState(
        task_request=make_task_request(
            task="测试重复调用检测。"
        )
    )

    previous_execution = make_tool_execution_record(
        tool_name=previous_tool_name,
        arguments=previous_arguments
    )

    state.tool_executions.append(previous_execution)

    actual = simple_agent.has_seen_tool_call(
        state=state,
        tool_name=current_tool_name,
        arguments=current_arguments
    )

    assert actual is expected
