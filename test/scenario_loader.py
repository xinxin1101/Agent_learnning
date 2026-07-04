import json
from pathlib import Path
from typing import Any


SCENARIOS_DIR = Path(__file__).parent / "scenarios"


def load_json_scenarios(
    filename: str
) -> list[dict[str, Any]]:
    """
    读取 test/scenarios 下的 JSON 场景文件。

    同时做基础结构校验，避免 JSON 格式错误时，
    在测试执行到一半才出现难以理解的 KeyError。
    """
    scenario_path = SCENARIOS_DIR / filename

    if not scenario_path.exists():
        raise FileNotFoundError(
            f"找不到测试场景文件：{scenario_path}"
        )

    try:
        with scenario_path.open(
            "r",
            encoding="utf-8"
        ) as file:
            data = json.load(file)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"测试场景 JSON 格式错误：{scenario_path}\n"
            f"错误位置：第 {error.lineno} 行，第 {error.colno} 列。\n"
            f"错误信息：{error.msg}"
        ) from error

    if not isinstance(data, list):
        raise ValueError(
            f"测试场景文件必须是 JSON 数组：{scenario_path}"
        )

    for index, scenario in enumerate(data):
        validate_agent_flow_scenario(
            scenario=scenario,
            index=index,
            scenario_path=scenario_path
        )

    return data


def validate_agent_flow_scenario(
    scenario: Any,
    index: int,
    scenario_path: Path
) -> None:
    """
    校验单条 Agent 流程场景的最小结构。

    这里只做“场景文件结构”校验；
    Planner、ToolDecision、AgentState 的业务校验，
    仍然交给正式 Pydantic 模型与 Agent 运行逻辑。
    """
    if not isinstance(scenario, dict):
        raise ValueError(
            f"场景文件 {scenario_path} 的第 {index + 1} 条记录"
            "必须是 JSON 对象。"
        )

    scenario_id = scenario.get("id")

    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise ValueError(
            f"场景文件 {scenario_path} 的第 {index + 1} 条记录"
            "缺少有效 id。"
        )

    required_keys = [
        "task_request",
        "json_responses",
        "text_responses",
        "expected",
    ]

    for key in required_keys:
        if key not in scenario:
            raise ValueError(
                f"场景 {scenario_id!r} 缺少必需字段：{key!r}。"
            )

    if not isinstance(scenario["task_request"], dict):
        raise ValueError(
            f"场景 {scenario_id!r} 的 task_request 必须是对象。"
        )

    if not isinstance(scenario["json_responses"], list):
        raise ValueError(
            f"场景 {scenario_id!r} 的 json_responses 必须是数组。"
        )

    if not isinstance(scenario["text_responses"], list):
        raise ValueError(
            f"场景 {scenario_id!r} 的 text_responses 必须是数组。"
        )

    if not isinstance(scenario["expected"], dict):
        raise ValueError(
            f"场景 {scenario_id!r} 的 expected 必须是对象。"
        )


def load_agent_flow_scenarios() -> list[dict[str, Any]]:
    """
    加载 Agent 完整流程的回放测试场景。
    """
    return load_json_scenarios(
        filename="agent_flow_cases.json"
    )