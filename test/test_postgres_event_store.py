from sqlalchemy import func, select, text

from agent_learning.db.models import AgentRunEventRow
from agent_learning.persistence.postgres_state_store import (
    PostgresRunStateStore,
)
from agent_learning.schemas.agent_schema import AgentState
from test.factories import make_task_request


def reset_postgres_test_data(
    store: PostgresRunStateStore,
) -> None:
    """
    清理测试数据库中的 Agent 数据。
    """
    with store.session_factory.begin() as session:
        session.execute(
            text(
                "TRUNCATE TABLE "
                "agent_run_events, "
                "agent_run_approvals, "
                "agent_runs "
                "RESTART IDENTITY CASCADE"
            )
        )


def test_postgres_store_persists_events_once(
    postgres_store: PostgresRunStateStore,
) -> None:
    """
    多次保存同一状态时：

    - 快照 revision 递增；
    - 已持久化事件不会重复插入；
    - 新事件会追加到独立事件表。
    """
    reset_postgres_test_data(postgres_store)

    state = AgentState(
        task_request=make_task_request(
            task="Test PostgreSQL event persistence."
        )
    )

    state.record_event(
        event_type="run_created",
        actor="system",
        message="Test run created.",
    )

    postgres_store.save_snapshot(state)

    # 第二次 checkpoint 没有新增事件。
    postgres_store.save_snapshot(state)

    state.record_event(
        event_type="plan_created",
        actor="llm",
        message="Test plan created.",
        payload={
            "step_count": 1,
        },
    )

    postgres_store.save_snapshot(state)

    events = postgres_store.list_events(
        state.run_id,
        limit=100,
    )

    assert [
        event.sequence
        for event in events
    ] == [1, 2]

    assert [
        event.event_type
        for event in events
    ] == [
        "run_created",
        "plan_created",
    ]

    with postgres_store.session_factory() as session:
        row_count = session.scalar(
            select(
                func.count()
            )
            .select_from(AgentRunEventRow)
            .where(
                AgentRunEventRow.run_id == state.run_id
            )
        )

    assert row_count == 2


def test_postgres_event_query_supports_after_sequence(
    postgres_store: PostgresRunStateStore,
) -> None:
    """
    after_sequence 支持按事件序号增量读取。
    """
    reset_postgres_test_data(postgres_store)

    state = AgentState(
        task_request=make_task_request(
            task="Test incremental event reads."
        )
    )

    for index in range(1, 5):
        state.record_event(
            event_type="plan_step_started",
            actor="system",
            message=f"Step {index} started.",
            payload={
                "plan_step_id": index,
            },
        )

    postgres_store.save_snapshot(state)

    events = postgres_store.list_events(
        state.run_id,
        after_sequence=2,
        limit=10,
    )

    assert [
        event.sequence
        for event in events
    ] == [3, 4]
