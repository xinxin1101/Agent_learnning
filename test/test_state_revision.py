import threading
from pathlib import Path

import pytest

from agent_learning.schemas.agent_schema import AgentState
from agent_learning.storage import (
    RunStateStore,
    StateRevisionConflictError,
)
from test.factories import make_task_request


def make_state() -> AgentState:
    return AgentState(
        task_request=make_task_request(
            task="test state revision control"
        )
    )


def test_save_snapshot_increments_revision(
    tmp_path: Path,
) -> None:
    store = RunStateStore(
        root_dir=tmp_path / "agent_runs"
    )

    state = make_state()

    assert state.state_revision == 0

    store.save_snapshot(state)

    assert state.state_revision == 1

    state.steps.append(
        "second save record"
    )

    store.save_snapshot(state)

    assert state.state_revision == 2

    loaded_state = store.load_snapshot(
        state.run_id
    )

    assert loaded_state.state_revision == 2
    assert loaded_state.steps == [
        "second save record"
    ]


def test_stale_state_cannot_overwrite_newer_snapshot(
    tmp_path: Path,
) -> None:
    store = RunStateStore(
        root_dir=tmp_path / "agent_runs"
    )

    initial_state = make_state()

    store.save_snapshot(initial_state)

    stale_state = store.load_snapshot(
        initial_state.run_id
    )

    fresh_state = store.load_snapshot(
        initial_state.run_id
    )

    assert stale_state.state_revision == 1
    assert fresh_state.state_revision == 1

    fresh_state.steps.append(
        "new request update"
    )

    store.save_snapshot(fresh_state)

    assert fresh_state.state_revision == 2

    stale_state.steps.append(
        "stale request update"
    )

    with pytest.raises(
        StateRevisionConflictError,
        match="已被其他请求更新",
    ):
        store.save_snapshot(stale_state)

    final_state = store.load_snapshot(
        initial_state.run_id
    )

    assert final_state.state_revision == 2
    assert final_state.steps == [
        "new request update"
    ]


def test_lock_run_serializes_same_run_writers(
    tmp_path: Path,
) -> None:
    store = RunStateStore(
        root_dir=tmp_path / "agent_runs"
    )

    run_id = "concurrency_test_run"

    holder_entered = threading.Event()
    release_holder = threading.Event()
    waiter_entered = threading.Event()

    def holder() -> None:
        with store.lock_run(run_id):
            holder_entered.set()
            release_holder.wait(timeout=2)

    def waiter() -> None:
        holder_entered.wait(timeout=2)

        with store.lock_run(run_id):
            waiter_entered.set()

    holder_thread = threading.Thread(
        target=holder
    )

    waiter_thread = threading.Thread(
        target=waiter
    )

    holder_thread.start()

    assert holder_entered.wait(timeout=2)

    waiter_thread.start()

    assert not waiter_entered.wait(timeout=0.1)

    release_holder.set()

    assert waiter_entered.wait(timeout=2)

    holder_thread.join(timeout=2)
    waiter_thread.join(timeout=2)

    assert not holder_thread.is_alive()
    assert not waiter_thread.is_alive()
