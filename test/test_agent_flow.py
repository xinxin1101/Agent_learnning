from copy import deepcopy
from typing import Any

import pytest

import agent_learning.agent_runtime as agent_module

from agent_learning.schemas.llm_schemas import (
    LLMJsonResult,
    LLMResult,
)
from test.factories import make_task_request
from test.scenario_loader import load_agent_flow_scenarios


AGENT_FLOW_SCENARIOS = load_agent_flow_scenarios()


@pytest.mark.parametrize(
    "scenario",
    AGENT_FLOW_SCENARIOS,
    ids=[
        scenario["id"]
        for scenario in AGENT_FLOW_SCENARIOS
    ]
)
def test_agent_flow_replay_scenarios(
    install_fake_llm,
    state_store,
    scenario: dict[str, Any]
) -> None:
    """
    从 JSON 场景文件中读取预设轨迹，
    并回放整个 Agent 流程。

    这里不是测试真实模型是否聪明，
    而是验证 Agent Runtime 是否能正确处理：
    - Planner 结果；
    - Executor 决策；
    - 工具调用；
    - 计划推进；
    - 非法工具拦截；
    - 最终回答；
    - 状态保存。
    """
    task_request_data = scenario["task_request"]

    request = make_task_request(
        user_id=task_request_data.get(
            "user_id",
            "test_user"
        ),
        task=task_request_data["task"],
        priority=task_request_data.get(
            "priority",
            "medium"
        )
    )

    json_responses = [
        LLMJsonResult(
            success=True,
            data=deepcopy(response_data)
        )
        for response_data in scenario["json_responses"]
    ]

    text_responses = [
        LLMResult(
            success=True,
            text=response_text
        )
        for response_text in scenario["text_responses"]
    ]

    fake_llm_client = install_fake_llm(
        json_responses=json_responses,
        text_responses=text_responses
    )

    agent = agent_module.SimpleAgent(
        max_tool_steps=3,
        max_decision_rounds=5,
        state_store=state_store
    )

    final_state = agent.run(request)

    expected = scenario["expected"]

    # ---------- 验证计划 ----------
    assert final_state.plan is not None
    assert len(final_state.plan.steps) == 1

    plan_step = final_state.plan.steps[0]

    assert plan_step.status == expected["plan_step_status"]

    assert (
        final_state.current_plan_step_index
        == expected["current_plan_step_index"]
    )

    assert (
        final_state.termination_reason
        == expected["termination_reason"]
    )

    # ---------- 验证工具执行 ----------
    expected_execution_count = expected[
        "tool_execution_count"
    ]

    assert (
        len(final_state.tool_executions)
        == expected_execution_count
    )

    if expected_execution_count > 0:
        execution = final_state.tool_executions[0]

        assert (
            execution.tool_call.tool_name
            == expected["tool_name"]
        )

        assert execution.status == expected["tool_status"]

        assert execution.result is not None
        assert execution.result.success is True

        assert (
            execution.result.result
            == expected["tool_result"]
        )

    # ---------- 验证最终回答 ----------
    assert (
        final_state.final_answer
        == expected["final_answer"]
    )

    assert (
        final_state.final_answer_success
        == expected["final_answer_success"]
    )

    assert final_state.final_answer_error is None

    # ---------- 验证 LLM 调用次数 ----------
    assert (
        len(fake_llm_client.chat_json_prompts)
        == expected["chat_json_call_count"]
    )

    assert (
        len(fake_llm_client.chat_prompts)
        == expected["chat_call_count"]
    )

    # Fake LLM 的预设返回必须被完全消费。
    assert fake_llm_client.json_responses == []
    assert fake_llm_client.text_responses == []

    # ---------- 验证保存行为 ----------
    persisted_state = state_store.load_snapshot(
        final_state.run_id
    )

    assert persisted_state.run_id == final_state.run_id
    assert persisted_state.run_status == final_state.run_status
    assert (
        persisted_state.last_checkpoint_reason
        == "run_finalized"
    )
