from pathlib import Path

import pytest

import agent_learning.agent_runtime as agent_module
import agent_learning.tools.file_tools as file_tools_module

from agent_learning.schemas.agent_schema import (
    AgentState,
    ToolCall,
    ToolExecutionRecord,
    ToolResult,
)
from test.factories import (
    make_complete_step_decision_result,
    make_final_answer_result,
    make_plan_step_data,
    make_task_plan_result,
    make_task_request,
    make_tool_decision_result,
)


def test_long_tool_result_is_truncated_only_in_llm_history(
    simple_agent
) -> None:
    """
    完整工具结果必须保留在 ToolExecutionRecord 中；
    但 build_execution_history() 只应生成截断预览。
    """
    simple_agent.max_tool_output_context_chars = 256

    raw_content = (
        "BEGIN-"
        + "A" * 500
        + "MIDDLE_SHOULD_NOT_BE_VISIBLE"
        + "B" * 500
        + "-END"
    )

    execution = ToolExecutionRecord(
        tool_call=ToolCall(
            tool_name="read_text_file",
            arguments={
                "relative_path": "demo.txt"
            }
        ),
        plan_step_id=1
    ).mark_finished(
        ToolResult(
            success=True,
            result={
                "content": raw_content
            }
        )
    )

    state = AgentState(
        task_request=make_task_request(
            task="测试长工具输出截断。"
        ),
        tool_executions=[
            execution
        ]
    )

    history = simple_agent.build_execution_history(
        state
    )

    assert execution.result is not None
    assert execution.result.result["content"] == raw_content

    assert "工具输出已截断" in history
    assert "结果已截断：True" in history

    assert "BEGIN-" in history
    assert "-END" in history

    assert "MIDDLE_SHOULD_NOT_BE_VISIBLE" not in history
    assert raw_content not in history


def test_short_tool_result_is_not_truncated(
    simple_agent
) -> None:
    """
    短工具结果不应该被额外截断或插入截断标记。
    """
    simple_agent.max_tool_output_context_chars = 256

    execution = ToolExecutionRecord(
        tool_call=ToolCall(
            tool_name="count_words",
            arguments={
                "text": "hello world"
            }
        ),
        plan_step_id=1
    ).mark_finished(
        ToolResult(
            success=True,
            result={
                "word_count": 2,
                "words": [
                    "hello",
                    "world"
                ]
            }
        )
    )

    state = AgentState(
        task_request=make_task_request(
            task="测试短工具输出。"
        ),
        tool_executions=[
            execution
        ]
    )

    history = simple_agent.build_execution_history(
        state
    )

    assert "结果已截断：False" in history
    assert "工具输出已截断" not in history
    assert '"word_count": 2' in history


def test_long_tool_error_is_truncated_in_llm_history(
    simple_agent
) -> None:
    """
    不仅成功结果需要预算控制；
    超长错误信息同样不能无限进入下一轮 Prompt。
    """
    simple_agent.max_tool_output_context_chars = 256

    long_error = (
        "ERROR_BEGIN-"
        + "X" * 500
        + "ERROR_MIDDLE_SHOULD_NOT_BE_VISIBLE"
        + "Y" * 500
        + "-ERROR_END"
    )

    execution = ToolExecutionRecord(
        tool_call=ToolCall(
            tool_name="read_text_file",
            arguments={
                "relative_path": "missing.txt"
            }
        ),
        plan_step_id=1
    ).mark_finished(
        ToolResult(
            success=False,
            error=long_error,
            error_type="execution_error",
            retryable=True
        )
    )

    state = AgentState(
        task_request=make_task_request(
            task="测试超长错误信息截断。"
        ),
        tool_executions=[
            execution
        ]
    )

    history = simple_agent.build_execution_history(
        state
    )

    assert "错误已截断：True" in history
    assert "工具输出已截断" in history

    assert "ERROR_BEGIN-" in history
    assert "-ERROR_END" in history

    assert (
        "ERROR_MIDDLE_SHOULD_NOT_BE_VISIBLE"
        not in history
    )

    assert long_error not in history


def test_agent_uses_truncated_tool_preview_in_next_decision(
    install_fake_llm,
    state_store,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    端到端验证：

    文件工具保留完整文件内容；
    下一轮 Executor 决策只看到截断预览。
    """
    monkeypatch.setattr(
        file_tools_module,
        "AGENT_WORKSPACE_DIR",
        tmp_path
    )

    monkeypatch.setattr(
        file_tools_module,
        "MAX_READ_TEXT_FILE_BYTES",
        5_000
    )

    raw_content = (
        "HEAD-"
        + "A" * 500
        + "MIDDLE_SHOULD_NOT_BE_VISIBLE"
        + "B" * 500
        + "-TAIL"
    )

    demo_file = tmp_path / "demo.txt"

    demo_file.write_text(
        raw_content,
        encoding="utf-8"
    )

    fake_llm_client = install_fake_llm(
        json_responses=[
            make_task_plan_result(
                steps=[
                    make_plan_step_data(
                        step_id=1,
                        goal="读取演示文件。",
                        success_criteria="获得文件内容。"
                    )
                ]
            ),
            make_tool_decision_result(
                tool_name="read_text_file",
                arguments={
                    "relative_path": "demo.txt"
                },
                reason="读取演示文件。"
            ),
            make_complete_step_decision_result(
                reason="已获得文件内容。"
            ),
        ],
        text_responses=[
            make_final_answer_result(
                text="演示文件已读取。"
            )
        ]
    )

    agent = agent_module.SimpleAgent(
        max_tool_steps=3,
        max_decision_rounds=5,
        max_tool_output_context_chars=256,
        state_store=state_store
    )

    final_state = agent.run(
        make_task_request(
            task="读取工作区中的 demo.txt。"
        )
    )

    assert final_state.plan is not None
    assert final_state.plan.steps[0].status == "completed"

    assert len(final_state.tool_executions) == 1

    execution = final_state.tool_executions[0]

    assert execution.result is not None
    assert execution.result.success is True

    assert execution.result.result["content"] == raw_content

    second_decision_prompt = (
        fake_llm_client.chat_json_prompts[2]
    )

    assert "工具输出已截断" in second_decision_prompt
    assert "HEAD-" in second_decision_prompt
    assert "-TAIL" in second_decision_prompt

    assert (
        "MIDDLE_SHOULD_NOT_BE_VISIBLE"
        not in second_decision_prompt
    )

    assert raw_content not in second_decision_prompt

    assert final_state.final_answer == "演示文件已读取。"

    persisted_state = state_store.load_snapshot(
        final_state.run_id
    )

    assert persisted_state.run_id == final_state.run_id
    assert persisted_state.run_status == "completed"
    assert (
        persisted_state.last_checkpoint_reason
        == "run_finalized"
    )
