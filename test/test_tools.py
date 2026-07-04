from typing import Any

import pytest

from agent_learning.schemas.agent_schema import (
    TextInputArgs,
    ToolResult,
)
from agent_learning.tools.base import BaseTool
from agent_learning.tools.text_tools import (
    CountWordsTool,
    UpperTextTool,
)


class TrackingTool(BaseTool):
    """
    测试专用工具。

    用于验证：
    1. execute() 是否在 run() 之前完成参数清洗；
    2. 参数无效时 run() 是否不会执行。
    """

    name = "tracking_tool"
    description = "用于测试 BaseTool.execute 行为。"
    args_schema = TextInputArgs

    def __init__(self) -> None:
        self.received_text: str | None = None

    def run(self, **kwargs: Any) -> ToolResult:
        self.received_text = kwargs["text"]

        return ToolResult(
            success=True,
            result={
                "received_text": self.received_text
            }
        )


class ExplodingTool(BaseTool):
    """
    测试专用工具。

    参数合法时，run() 内部故意抛出异常。
    """

    name = "exploding_tool"
    description = "用于测试工具内部异常处理。"
    args_schema = TextInputArgs

    def run(self, **kwargs: Any) -> ToolResult:
        raise RuntimeError("模拟工具内部异常")


class BusinessFailureTool(BaseTool):
    """
    测试专用工具。

    不抛异常，但主动返回失败 ToolResult，
    同时故意不填写 error_type。
    """

    name = "business_failure_tool"
    description = "用于测试未分类失败的兜底处理。"
    args_schema = TextInputArgs

    def run(self, **kwargs: Any) -> ToolResult:
        return ToolResult(
            success=False,
            error="模拟业务失败。"
        )


@pytest.fixture
def tracking_tool() -> TrackingTool:
    """
    每条测试获取一个新的 TrackingTool，
    避免 received_text 被其他测试污染。
    """
    return TrackingTool()


@pytest.fixture
def exploding_tool() -> ExplodingTool:
    return ExplodingTool()


@pytest.fixture
def business_failure_tool() -> BusinessFailureTool:
    return BusinessFailureTool()


@pytest.mark.parametrize(
    ("tool_class", "arguments", "expected_result"),
    [
        (
            CountWordsTool,
            {
                "text": "Agent can call tools."
            },
            {
                "word_count": 4,
                "words": [
                    "Agent",
                    "can",
                    "call",
                    "tools.",
                ],
            },
        ),
        (
            UpperTextTool,
            {
                "text": "Agent Tool"
            },
            {
                "upper_text": "AGENT TOOL"
            },
        ),
    ],
    ids=[
        "count_words_success",
        "upper_text_success",
    ]
)
def test_real_text_tools_return_expected_results(
    tool_class: type[BaseTool],
    arguments: dict,
    expected_result: dict
) -> None:
    """
    真实文本工具通过 execute() 调用后，
    应返回预期结果。
    """
    tool = tool_class()

    result = tool.execute(arguments)

    assert result.success is True
    assert result.error is None
    assert result.error_type is None
    assert result.retryable is False
    assert result.result == expected_result


def test_execute_validates_and_cleans_arguments_before_run(
    tracking_tool: TrackingTool
) -> None:
    """
    execute() 应先运行 args_schema 校验与清洗，
    再将清洗后的参数传入 run()。
    """
    result = tracking_tool.execute(
        {
            "text": "  hello agent  "
        }
    )

    assert result.success is True

    assert tracking_tool.received_text == "hello agent"

    assert result.result == {
        "received_text": "hello agent"
    }


@pytest.mark.parametrize(
    "arguments",
    [
        {
            "text": "   "
        },
        {
            "text": "\n\t"
        },
        {
            "content": "hello world"
        },
        {},
    ],
    ids=[
        "blank_text",
        "blank_text_with_newline_and_tab",
        "wrong_argument_name",
        "missing_required_argument",
    ]
)
def test_execute_returns_validation_error_without_calling_run(
    tracking_tool: TrackingTool,
    arguments: dict
) -> None:
    """
    参数校验失败时：
    1. execute() 返回 validation_error；
    2. retryable=True；
    3. run() 不应执行。
    """
    result = tracking_tool.execute(arguments)

    assert result.success is False
    assert result.error_type == "validation_error"
    assert result.retryable is True

    assert result.error is not None
    assert "工具参数校验失败" in result.error

    assert tracking_tool.received_text is None


def test_execute_converts_internal_exception_to_execution_error(
    exploding_tool: ExplodingTool
) -> None:
    """
    工具 run() 内部抛异常时，
    execute() 应捕获异常并转成 execution_error。
    """
    result = exploding_tool.execute(
        {
            "text": "hello agent"
        }
    )

    assert result.success is False
    assert result.error_type == "execution_error"
    assert result.retryable is False

    assert result.error is not None
    assert "RuntimeError" in result.error
    assert "模拟工具内部异常" in result.error


def test_execute_adds_default_error_type_for_unclassified_failure(
    business_failure_tool: BusinessFailureTool
) -> None:
    """
    工具主动失败但没有填写 error_type 时，
    BaseTool.execute() 应补齐 execution_error。
    """
    result = business_failure_tool.execute(
        {
            "text": "hello agent"
        }
    )

    assert result.success is False
    assert result.error == "模拟业务失败。"
    assert result.error_type == "execution_error"
    assert result.retryable is False
