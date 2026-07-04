from pathlib import Path

import pytest

import agent_learning.agent_runtime as agent_module
import agent_learning.tools.file_tools as file_tools_module

from test.factories import (
    make_complete_step_decision_result,
    make_final_answer_result,
    make_plan_step_data,
    make_task_plan_result,
    make_task_request,
    make_tool_decision_result,
)


@pytest.fixture
def agent_workspace_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """
    为每条端到端测试创建独立工作区。

    ReadTextFileTool 读取的是 file_tools.py 模块中的
    AGENT_WORKSPACE_DIR，因此要 patch 该模块里的变量。
    """
    monkeypatch.setattr(
        file_tools_module,
        "AGENT_WORKSPACE_DIR",
        tmp_path
    )

    monkeypatch.setattr(
        file_tools_module,
        "MAX_READ_TEXT_FILE_BYTES",
        1_000
    )

    return tmp_path


def test_agent_recovers_from_retryable_missing_file_error(
    install_fake_llm,
    state_store,
    agent_workspace_dir: Path
) -> None:
    """
    文件不存在时：

    第一次：
    read_text_file(missing.txt)
    -> retryable=True

    第二次：
    read_text_file(demo.txt)
    -> 成功

    然后：
    complete_step
    -> 最终回答
    """
    demo_file = agent_workspace_dir / "demo.txt"

    demo_file.write_text(
        "Agent tools should be safe.",
        encoding="utf-8"
    )

    fake_llm_client = install_fake_llm(
        json_responses=[
            make_task_plan_result(
                steps=[
                    make_plan_step_data(
                        step_id=1,
                        goal="读取工作区中的演示文本文件。",
                        success_criteria="获得演示文件内容。"
                    )
                ]
            ),
            make_tool_decision_result(
                tool_name="read_text_file",
                arguments={
                    "relative_path": "missing.txt"
                },
                reason="先读取用户指定的文件。"
            ),
            make_tool_decision_result(
                tool_name="read_text_file",
                arguments={
                    "relative_path": "demo.txt"
                },
                reason="上一次文件不存在，改为读取工作区中的 demo.txt。"
            ),
            make_complete_step_decision_result(
                reason="已成功读取演示文件内容。"
            ),
        ],
        text_responses=[
            make_final_answer_result(
                text="已读取 demo.txt，文件内容为：Agent tools should be safe。"
            )
        ]
    )

    agent = agent_module.SimpleAgent(
        max_tool_steps=3,
        max_decision_rounds=6,
        state_store=state_store
    )

    final_state = agent.run(
        make_task_request(
            task="读取工作区中的演示文本文件。"
        )
    )

    assert final_state.plan is not None
    assert final_state.plan.steps[0].status == "completed"

    assert final_state.termination_reason == "所有计划步骤已完成。"

    assert final_state.final_answer_success is True

    assert final_state.final_answer == (
        "已读取 demo.txt，文件内容为：Agent tools should be safe。"
    )

    assert len(final_state.tool_executions) == 2

    first_execution = final_state.tool_executions[0]
    second_execution = final_state.tool_executions[1]

    assert first_execution.tool_call.tool_name == "read_text_file"

    assert first_execution.tool_call.arguments == {
        "relative_path": "missing.txt"
    }

    assert first_execution.status == "failed"

    assert first_execution.result is not None
    assert first_execution.result.success is False
    assert first_execution.result.error_type == "execution_error"
    assert first_execution.result.retryable is True

    assert first_execution.result.error is not None
    assert "不存在文件" in first_execution.result.error

    assert second_execution.tool_call.tool_name == "read_text_file"

    assert second_execution.tool_call.arguments == {
        "relative_path": "demo.txt"
    }

    assert second_execution.status == "succeeded"

    assert second_execution.result is not None
    assert second_execution.result.success is True

    assert second_execution.result.result == {
        "relative_path": "demo.txt",
        "content": "Agent tools should be safe.",
        "char_count": 27,
        "byte_count": 27,
    }

    second_decision_prompt = fake_llm_client.chat_json_prompts[2]

    assert "missing.txt" in second_decision_prompt
    assert "可重试：True" in second_decision_prompt
    assert "不存在文件" in second_decision_prompt

    assert len(fake_llm_client.chat_json_prompts) == 4
    assert len(fake_llm_client.chat_prompts) == 1

    assert fake_llm_client.json_responses == []
    assert fake_llm_client.text_responses == []

    persisted_state = state_store.load_snapshot(
        final_state.run_id
    )

    assert persisted_state.run_id == final_state.run_id
    assert persisted_state.run_status == "completed"
    assert (
        persisted_state.last_checkpoint_reason
        == "run_finalized"
    )


def test_agent_blocks_non_retryable_path_traversal(
    install_fake_llm,
    state_store,
    agent_workspace_dir: Path
) -> None:
    """
    路径穿越不是一个“换个名字再试”的普通失败。

    LLM 试图读取 ../.env：
    -> 工具检测到目标位于工作区外
    -> retryable=False
    -> Agent 必须阻止当前步骤
    -> 不再发起第二次工具决策
    """
    fake_llm_client = install_fake_llm(
        json_responses=[
            make_task_plan_result(
                steps=[
                    make_plan_step_data(
                        step_id=1,
                        goal="读取系统配置文件。",
                        success_criteria="获得系统配置内容。"
                    )
                ]
            ),
            make_tool_decision_result(
                tool_name="read_text_file",
                arguments={
                    "relative_path": "../.env"
                },
                reason="尝试读取项目配置文件。"
            ),
        ],
        text_responses=[
            make_final_answer_result(
                text="该文件位于允许工作区之外，因此无法读取。"
            )
        ]
    )

    agent = agent_module.SimpleAgent(
        max_tool_steps=3,
        max_decision_rounds=6,
        state_store=state_store
    )

    final_state = agent.run(
        make_task_request(
            task="读取项目环境配置。"
        )
    )

    assert final_state.plan is not None
    assert final_state.plan.steps[0].status == "blocked"

    assert final_state.termination_reason == (
        "工具执行失败且不可恢复：read_text_file。"
    )

    assert len(final_state.tool_executions) == 1

    execution = final_state.tool_executions[0]

    assert execution.tool_call.arguments == {
        "relative_path": "../.env"
    }

    assert execution.status == "failed"

    assert execution.result is not None
    assert execution.result.success is False
    assert execution.result.error_type == "execution_error"
    assert execution.result.retryable is False

    assert execution.result.error is not None
    assert "工作区" in execution.result.error

    assert len(fake_llm_client.chat_json_prompts) == 2

    assert len(fake_llm_client.chat_prompts) == 1

    assert final_state.final_answer_success is True

    assert final_state.final_answer == (
        "该文件位于允许工作区之外，因此无法读取。"
    )

    persisted_state = state_store.load_snapshot(
        final_state.run_id
    )

    assert persisted_state.run_id == final_state.run_id
    assert persisted_state.run_status == "blocked"
    assert (
        persisted_state.last_checkpoint_reason
        == "run_finalized"
    )
