import pytest

from agent_learning.schemas.agent_schema import AgentState

from test.factories import make_task_request


def make_new_state() -> AgentState:
    return AgentState(
        task_request=make_task_request(
            task="test Agent run state machine"
        )
    )


def test_legal_run_status_transition_path() -> None:
    state = make_new_state()

    assert state.run_status == "created"

    state.transition_to(
        next_status="running",
        reason="start task"
    )

    assert state.run_status == "running"
    assert state.run_status_reason == "start task"

    state.transition_to(
        next_status="awaiting_approval",
        reason="wait for tool approval"
    )

    assert state.run_status == "awaiting_approval"

    state.transition_to(
        next_status="running",
        reason="approval granted"
    )

    assert state.run_status == "running"

    state.transition_to(
        next_status="completed",
        reason="all steps completed"
    )

    assert state.run_status == "completed"
    assert state.is_auto_terminal() is True


@pytest.mark.parametrize(
    ("current_status", "next_status"),
    [
        ("created", "completed"),
        ("awaiting_approval", "completed"),
        ("completed", "running"),
        ("blocked", "running"),
        ("failed", "awaiting_approval"),
        ("requires_review", "running"),
    ],
)
def test_illegal_run_status_transition_is_rejected(
    current_status: str,
    next_status: str
) -> None:
    state = make_new_state()
    state.run_status = current_status

    with pytest.raises(
        ValueError,
        match="Illegal Agent Run status transition"
    ):
        state.transition_to(
            next_status=next_status,
            reason="try illegal transition"
        )


def test_same_status_requires_explicit_allow_same() -> None:
    state = make_new_state()

    state.transition_to(
        next_status="running",
        reason="start task"
    )

    with pytest.raises(
        ValueError,
        match="Repeated run status transition"
    ):
        state.transition_to(
            next_status="running",
            reason="set running again"
        )

    state.transition_to(
        next_status="running",
        reason="resume snapshot",
        allow_same=True
    )

    assert state.run_status == "running"
    assert state.run_status_reason == "resume snapshot"


def test_status_reason_must_not_be_blank() -> None:
    state = make_new_state()

    with pytest.raises(
        ValueError,
        match="must not be blank"
    ):
        state.transition_to(
            next_status="running",
            reason="   "
        )
