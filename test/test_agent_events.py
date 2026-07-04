from pathlib import Path

import pytest

from agent_learning.schemas.agent_schema import (
    AgentEvent,
    AgentState,
)
from agent_learning.storage import RunStateStore

from test.factories import make_task_request


def test_record_event_assigns_continuous_sequence() -> None:
    state = AgentState(
        task_request=make_task_request(
            task="test event sequence"
        )
    )

    first_event = state.record_event(
        event_type="run_created",
        actor="system",
        message="Run created.",
        payload={
            "priority": "medium",
        }
    )

    second_event = state.record_event(
        event_type="plan_created",
        actor="llm",
        message="Plan created.",
        payload={
            "step_count": 1,
        }
    )

    assert first_event.sequence == 1
    assert second_event.sequence == 2

    assert first_event.run_id == state.run_id
    assert second_event.run_id == state.run_id

    assert len(state.events) == 2

    state.validate_event_log()


def test_status_transition_records_audit_event() -> None:
    state = AgentState(
        task_request=make_task_request(
            task="test status event"
        )
    )

    state.transition_to(
        next_status="running",
        reason="Start run."
    )

    assert state.run_status == "running"
    assert len(state.events) == 1

    event = state.events[0]

    assert event.event_type == "run_status_changed"
    assert event.actor == "system"
    assert event.payload == {
        "previous_status": "created",
        "next_status": "running",
        "reason": "Start run.",
    }


def test_same_status_refresh_records_audit_event() -> None:
    state = AgentState(
        task_request=make_task_request(
            task="test same status refresh"
        )
    )

    state.transition_to(
        next_status="running",
        reason="Start run."
    )

    state.transition_to(
        next_status="running",
        reason="Resume from snapshot.",
        allow_same=True
    )

    assert len(state.events) == 2

    event = state.events[-1]

    assert event.event_type == "run_status_changed"
    assert event.payload["previous_status"] == "running"
    assert event.payload["next_status"] == "running"
    assert event.payload["same_status_refresh"] is True


def test_event_log_validation_rejects_wrong_run_id() -> None:
    state = AgentState(
        task_request=make_task_request(
            task="test event validation"
        )
    )

    state.events.append(
        AgentEvent(
            sequence=1,
            run_id="other-run",
            event_type="run_created",
            actor="system",
            message="Wrong run."
        )
    )

    with pytest.raises(ValueError):
        state.validate_event_log()


def test_events_survive_snapshot_round_trip(
    tmp_path: Path
) -> None:
    store = RunStateStore(
        root_dir=tmp_path
    )

    state = AgentState(
        task_request=make_task_request(
            task="test event persistence"
        )
    )

    state.record_event(
        event_type="run_created",
        actor="system",
        message="Run created."
    )

    state.transition_to(
        next_status="running",
        reason="Start run."
    )

    state.record_event(
        event_type="plan_created",
        actor="llm",
        message="Plan created.",
        payload={
            "step_count": 1,
            "step_ids": [1],
        }
    )

    store.save_snapshot(state)

    loaded_state = store.load_snapshot(
        state.run_id
    )

    assert len(loaded_state.events) == 3

    assert [
        event.sequence
        for event in loaded_state.events
    ] == [1, 2, 3]

    assert [
        event.event_type
        for event in loaded_state.events
    ] == [
        "run_created",
        "run_status_changed",
        "plan_created",
    ]

    assert loaded_state.events[-1].payload == {
        "step_count": 1,
        "step_ids": [1],
    }

    loaded_state.validate_event_log()
