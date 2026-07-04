import json
from pathlib import Path

import pytest

from agent_learning.schemas.agent_schema import (
    AgentState,
    PlanStep,
    TaskPlan,
    ToolCall,
    ToolExecutionRecord,
    ToolResult,
)
from agent_learning.storage import (
    RunStateStore,
    STATE_SNAPSHOT_VERSION,
)

from test.factories import make_task_request


def test_state_store_round_trip(
    tmp_path: Path
) -> None:
    """
    AgentState 保存后再加载，
    关键字段与嵌套执行记录应保持一致。
    """
    store = RunStateStore(
        root_dir=tmp_path
    )

    running_execution = ToolExecutionRecord(
        tool_call=ToolCall(
            tool_name="count_words",
            arguments={
                "text": "hello world"
            }
        ),
        plan_step_id=1
    )

    finished_execution = running_execution.mark_finished(
        ToolResult(
            success=True,
            result={
                "word_count": 2
            }
        )
    )

    state = AgentState(
        task_request=make_task_request(
            task="测试状态持久化。"
        ),
        run_status="running",
        plan=TaskPlan(
            steps=[
                PlanStep(
                    step_id=1,
                    goal="统计单词数量。",
                    success_criteria="获得单词总数。",
                    status="in_progress"
                )
            ]
        ),
        tool_executions=[
            finished_execution
        ]
    )

    state.mark_checkpoint(
        "tool_execution_finished"
    )

    snapshot_path = store.save_snapshot(
        state
    )

    assert snapshot_path.exists()
    assert snapshot_path.suffix == ".json"

    payload = json.loads(
        snapshot_path.read_text(
            encoding="utf-8"
        )
    )

    assert payload["snapshot_version"] == STATE_SNAPSHOT_VERSION
    assert isinstance(payload["state"], dict)
    assert payload["state"]["run_id"] == state.run_id

    loaded_state = store.load_snapshot(
        state.run_id
    )

    assert loaded_state.run_id == state.run_id
    assert loaded_state.run_status == "running"

    assert loaded_state.task_request == state.task_request

    assert loaded_state.plan is not None
    assert loaded_state.plan.steps[0].status == "in_progress"

    assert len(
        loaded_state.tool_executions
    ) == 1

    loaded_execution = loaded_state.tool_executions[0]

    assert loaded_execution.execution_id == (
        finished_execution.execution_id
    )

    assert loaded_execution.status == "succeeded"

    assert loaded_execution.result is not None

    assert loaded_execution.result.result == {
        "word_count": 2
    }

    assert loaded_state.last_checkpoint_reason == (
        "tool_execution_finished"
    )


def test_state_store_overwrites_same_run_snapshot(
    tmp_path: Path
) -> None:
    """
    同一个 run_id 多次保存时，
    应更新同一个快照文件。
    """
    store = RunStateStore(
        root_dir=tmp_path
    )

    state = AgentState(
        task_request=make_task_request(
            task="测试快照覆盖。"
        )
    )

    first_path = store.save_snapshot(
        state
    )

    state.steps.append(
        "第二次保存前新增的状态记录。"
    )

    state.mark_checkpoint(
        "second_checkpoint"
    )

    second_path = store.save_snapshot(
        state
    )

    assert first_path == second_path

    loaded_state = store.load_snapshot(
        state.run_id
    )

    assert loaded_state.steps == [
        "第二次保存前新增的状态记录。"
    ]

    assert loaded_state.last_checkpoint_reason == (
        "second_checkpoint"
    )

    assert list(
        tmp_path.glob("*.tmp")
    ) == []


@pytest.mark.parametrize(
    "unsafe_run_id",
    [
        "../outside",
        "folder/run_id",
        r"folder\run_id",
        ".",
        "..",
        "run id with spaces",
    ]
)
def test_state_store_rejects_unsafe_run_id(
    tmp_path: Path,
    unsafe_run_id: str
) -> None:
    """
    run_id 不应被用作目录路径，
    防止读取或写入存储目录以外的位置。
    """
    store = RunStateStore(
        root_dir=tmp_path
    )

    with pytest.raises(ValueError):
        store.get_run_path(unsafe_run_id)


def test_state_store_raises_for_missing_snapshot(
    tmp_path: Path
) -> None:
    """
    加载不存在的 run_id 时，
    应给出明确 FileNotFoundError。
    """
    store = RunStateStore(
        root_dir=tmp_path
    )

    with pytest.raises(FileNotFoundError):
        store.load_snapshot(
            "missing_run_id"
        )


def test_state_store_rejects_unsupported_snapshot_version(
    tmp_path: Path
) -> None:
    """
    快照版本不匹配时，应明确拒绝加载。
    """
    store = RunStateStore(
        root_dir=tmp_path
    )

    state = AgentState(
        task_request=make_task_request(
            task="测试快照版本。"
        )
    )

    snapshot_path = store.save_snapshot(
        state
    )

    payload = json.loads(
        snapshot_path.read_text(
            encoding="utf-8"
        )
    )

    payload["snapshot_version"] = STATE_SNAPSHOT_VERSION + 1

    snapshot_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    with pytest.raises(ValueError, match="快照版本"):
        store.load_snapshot(
            state.run_id
        )


def test_state_store_rejects_corrupted_json(
    tmp_path: Path
) -> None:
    """
    损坏 JSON 应报出明确错误。
    """
    store = RunStateStore(
        root_dir=tmp_path
    )

    run_id = "broken_snapshot_001"

    snapshot_path = store.get_run_path(run_id)

    snapshot_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    snapshot_path.write_text(
        '{"snapshot_version": 1, "state": ',
        encoding="utf-8"
    )

    with pytest.raises(ValueError, match="JSON 格式损坏"):
        store.load_snapshot(run_id)
