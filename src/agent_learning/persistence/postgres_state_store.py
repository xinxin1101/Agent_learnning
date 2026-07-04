from contextlib import contextmanager
from datetime import datetime
from typing import Iterator

from pydantic import ValidationError
from sqlalchemy import and_, exists, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from agent_learning.db.base import Base
from agent_learning.db.models import (
    AgentRunApprovalRow,
    AgentRunEventRow,
    AgentRunRow,
)
from agent_learning.db.session import (
    create_database_engine,
    create_session_factory,
)
from agent_learning.schemas.agent_schema import (
    AgentEvent,
    AgentState,
    ApprovalQueueItem,
    ApprovalStatus,
    ToolApprovalRequest,
    ToolCall,
)
from agent_learning.storage import (
    StateRevisionConflictError,
)


class PostgresRunStateStore:
    """
    使用 PostgreSQL 保存 AgentState。

    保存策略：

    1. 完整 AgentState 保存为 JSONB；
    2. run_id、user_id、run_status、revision、时间单独存列；
    3. state_revision 继续作为乐观锁版本；
    4. 更新时使用：
       WHERE run_id = ? AND state_revision = ?
       防止旧状态覆盖新状态。
    """

    def __init__(
        self,
        database_url: str,
        session_factory: sessionmaker[Session] | None = None,
    ) -> None:
        if session_factory is not None:
            self.session_factory = session_factory
            self.engine = None

        else:
            self.engine = create_database_engine(
                database_url
            )

            self.session_factory = (
                create_session_factory(self.engine)
            )

    def create_schema_for_local_development(
        self,
    ) -> None:
        """
        本地调试用的手动建表入口。

        正常开发流程已经改为 Alembic 迁移：
        alembic upgrade head

        默认状态存储工厂不会再调用此方法。
        """
        if self.engine is None:
            raise RuntimeError(
                "注入 SessionFactory 的测试实例"
                "不支持自动建表。"
            )

        Base.metadata.create_all(self.engine)

    @contextmanager
    def lock_run(
        self,
        run_id: str,
    ) -> Iterator[None]:
        """
        PostgreSQL 版本暂不使用 Python 进程锁。

        真正的并发保护来自：
        UPDATE ... WHERE state_revision = expected_revision

        该空上下文仅用于保持与 JSON Store 相同接口。
        """
        yield

    def assert_expected_revision(
        self,
        state: AgentState,
        expected_revision: int | None,
    ) -> None:
        """
        校验客户端提交的版本是否仍然有效。
        """
        if expected_revision is None:
            return

        if expected_revision < 0:
            raise ValueError(
                "expected_revision 不能小于 0。"
            )

        if state.state_revision != expected_revision:
            raise StateRevisionConflictError(
                "Agent Run 状态已被其他操作更新。"
                f"客户端版本为 {expected_revision}，"
                f"当前版本为 {state.state_revision}。"
                "请刷新任务状态后再操作。"
            )

    def build_state_payload(
        self,
        state: AgentState,
        next_revision: int,
    ) -> dict:
        """
        生成写入 JSONB 的完整状态快照。
        """
        payload = state.model_dump(mode="json")

        payload["state_revision"] = next_revision

        return payload

    def build_event_row_values(
        self,
        event: AgentEvent,
    ) -> dict:
        """
        将领域层 AgentEvent 转换为数据库插入参数。

        只写入事件本身已经拥有的数据，不在存储层重新生成
        event_id、sequence 或 occurred_at。
        """
        return {
            "event_id": event.event_id,
            "run_id": event.run_id,
            "sequence": event.sequence,
            "event_type": event.event_type,
            "actor": event.actor,
            "message": event.message,
            "payload": dict(event.payload),
            "occurred_at": event.occurred_at,
        }

    def append_events(
        self,
        session: Session,
        state: AgentState,
    ) -> None:
        """
        将 AgentState 中的事件追加写入 agent_run_events。

        事件按 event_id 去重：历史事件不会重复插入，新事件会
        和快照保存处于同一个数据库事务中。
        """
        if not state.events:
            return

        event_values = [
            self.build_event_row_values(event)
            for event in state.events
        ]

        statement = insert(
            AgentRunEventRow
        ).values(event_values)

        statement = statement.on_conflict_do_nothing(
            index_elements=[
                AgentRunEventRow.event_id,
            ]
        )

        session.execute(statement)

    def build_approval_row_values(
        self,
        run_id: str,
        approval: ToolApprovalRequest,
    ) -> dict:
        """
        将领域层审批请求转换为数据库写入数据。

        完整工具参数和审批备注只保存在受控数据库中；API
        Presenter 不直接把它们暴露给普通客户端。
        """
        return {
            "approval_id": approval.approval_id,
            "run_id": run_id,
            "plan_step_id": approval.plan_step_id,
            "tool_name": approval.tool_call.tool_name,
            "tool_arguments": dict(
                approval.tool_call.arguments
            ),
            "side_effect_level": approval.side_effect_level,
            "is_idempotent": approval.is_idempotent,
            "status": approval.status,
            "decision_reason": approval.decision_reason,
            "requested_at": approval.requested_at,
            "resolved_at": approval.resolved_at,
            "resolved_by_user_id": approval.resolved_by_user_id,
            "resolution_note": approval.resolution_note,
        }

    def sync_approvals(
        self,
        session: Session,
        state: AgentState,
    ) -> None:
        """
        将 AgentState.tool_approvals 同步到审批表。

        行为：
        - 第一次看到 approval_id 时插入；
        - pending 变为 approved / rejected 时更新生命周期字段；
        - 不删除旧审批记录，保留审计历史。
        """
        if not state.tool_approvals:
            return

        approval_values = [
            self.build_approval_row_values(
                run_id=state.run_id,
                approval=approval,
            )
            for approval in state.tool_approvals
        ]

        statement = insert(
            AgentRunApprovalRow
        ).values(approval_values)

        excluded = statement.excluded

        statement = statement.on_conflict_do_update(
            index_elements=[
                AgentRunApprovalRow.approval_id,
            ],
            set_={
                "status": excluded.status,
                "resolved_at": excluded.resolved_at,
                "resolved_by_user_id": (
                    excluded.resolved_by_user_id
                ),
                "resolution_note": excluded.resolution_note,
            },
        )

        session.execute(statement)

    def save_snapshot(
        self,
        state: AgentState,
        *,
        expected_revision: int | None = None,
    ) -> None:
        """
        保存状态快照并递增 state_revision。

        新 Run：
        revision 0 → 1

        已存在 Run：
        仅当数据库 revision 与 expected_revision 一致时更新。
        """
        if expected_revision is None:
            expected_revision = state.state_revision

        if expected_revision != state.state_revision:
            raise StateRevisionConflictError(
                "内存状态版本与 expected_revision 不一致。"
                f"state_revision={state.state_revision}，"
                f"expected_revision={expected_revision}。"
            )

        next_revision = expected_revision + 1

        state_payload = self.build_state_payload(
            state=state,
            next_revision=next_revision,
        )

        try:
            with self.session_factory.begin() as session:
                existing_revision = session.scalar(
                    select(
                        AgentRunRow.state_revision
                    ).where(
                        AgentRunRow.run_id == state.run_id
                    )
                )

                if existing_revision is None:
                    if expected_revision != 0:
                        raise StateRevisionConflictError(
                            "Agent Run 不存在，"
                            "但当前 expected_revision "
                            "不是 0。"
                        )

                    row = AgentRunRow(
                        run_id=state.run_id,
                        user_id=state.task_request.user_id,
                        run_status=state.run_status,
                        state_revision=next_revision,
                        state_json=state_payload,
                        created_at=state.created_at,
                        updated_at=state.updated_at,
                    )

                    session.add(row)
                    session.flush()

                else:
                    update_statement = (
                        update(AgentRunRow)
                        .where(
                            AgentRunRow.run_id
                            == state.run_id
                        )
                        .where(
                            AgentRunRow.state_revision
                            == expected_revision
                        )
                        .values(
                            user_id=(
                                state.task_request.user_id
                            ),
                            run_status=state.run_status,
                            state_revision=next_revision,
                            state_json=state_payload,
                            updated_at=state.updated_at,
                        )
                    )

                    result = session.execute(
                        update_statement
                    )

                    if result.rowcount != 1:
                        raise StateRevisionConflictError(
                            "Agent Run 已被其他请求更新。"
                            f"期望版本 "
                            f"{expected_revision}，"
                            "拒绝覆盖最新状态。"
                        )

                self.append_events(
                    session=session,
                    state=state,
                )

                self.sync_approvals(
                    session=session,
                    state=state,
                )

        except IntegrityError as error:
            raise StateRevisionConflictError(
                "创建 Agent Run 时发生并发冲突。"
            ) from error

        except StateRevisionConflictError:
            raise

        except SQLAlchemyError as error:
            raise RuntimeError(
                "保存 Agent Run 到 PostgreSQL 失败："
                f"{type(error).__name__}: {str(error)}"
            ) from error

        state.state_revision = next_revision

    def load_snapshot(
        self,
        run_id: str,
    ) -> AgentState:
        """
        从 PostgreSQL 加载完整 AgentState。
        """
        try:
            with self.session_factory() as session:
                row = session.get(
                    AgentRunRow,
                    run_id,
                )

                if row is None:
                    raise FileNotFoundError(
                        "找不到指定的 Agent Run。"
                    )

                state_payload = dict(row.state_json)

        except FileNotFoundError:
            raise

        except SQLAlchemyError as error:
            raise RuntimeError(
                "从 PostgreSQL 读取 Agent Run 失败："
                f"{type(error).__name__}: {str(error)}"
            ) from error

        try:
            state = AgentState.model_validate(
                state_payload
            )

        except ValidationError as error:
            raise ValueError(
                "数据库中的 AgentState "
                "不符合当前数据结构。"
            ) from error

        if state.run_id != run_id:
            raise ValueError(
                "数据库主键 run_id 与 JSONB "
                "快照内 run_id 不一致。"
            )

        if state.state_revision != row.state_revision:
            raise ValueError(
                "数据库 state_revision 与 JSONB "
                "快照 state_revision 不一致。"
            )

        return state

    def list_events(
        self,
        run_id: str,
        *,
        after_sequence: int | None = None,
        limit: int = 100,
    ) -> list[AgentEvent]:
        """
        从 agent_run_events 查询某个 Run 的事件时间线。

        事件按照 sequence 升序返回。
        """
        if limit < 1 or limit > 500:
            raise ValueError(
                "limit 必须在 1 到 500 之间。"
            )

        try:
            with self.session_factory() as session:
                statement = (
                    select(AgentRunEventRow)
                    .where(
                        AgentRunEventRow.run_id == run_id
                    )
                    .order_by(
                        AgentRunEventRow.sequence.asc()
                    )
                    .limit(limit)
                )

                if after_sequence is not None:
                    statement = statement.where(
                        AgentRunEventRow.sequence
                        > after_sequence
                    )

                rows = session.scalars(
                    statement
                ).all()

        except SQLAlchemyError as error:
            raise RuntimeError(
                "查询 Agent 事件失败："
                f"{type(error).__name__}: {str(error)}"
            ) from error

        return [
            AgentEvent(
                event_id=row.event_id,
                sequence=row.sequence,
                run_id=row.run_id,
                event_type=row.event_type,
                actor=row.actor,
                message=row.message,
                payload=dict(row.payload),
                occurred_at=row.occurred_at,
            )
            for row in rows
        ]

    def run_exists(
        self,
        run_id: str,
    ) -> bool:
        """
        轻量判断 Run 是否存在。

        事件时间线接口只需要确认 Run 存在，不需要加载完整 state_json。
        """
        try:
            with self.session_factory() as session:
                return bool(
                    session.scalar(
                        select(
                            exists().where(
                                AgentRunRow.run_id == run_id
                            )
                        )
                    )
                )

        except SQLAlchemyError as error:
            raise RuntimeError(
                "检查 Agent Run 是否存在失败："
                f"{type(error).__name__}: {str(error)}"
            ) from error

    def list_approvals(
        self,
        run_id: str,
        *,
        approval_status: ApprovalStatus | None = None,
        limit: int = 100,
    ) -> list[ToolApprovalRequest]:
        """
        从 agent_run_approvals 查询某个 Run 的审批记录。
        """
        if limit < 1 or limit > 500:
            raise ValueError(
                "limit 必须在 1 到 500 之间。"
            )

        try:
            with self.session_factory() as session:
                statement = (
                    select(AgentRunApprovalRow)
                    .where(
                        AgentRunApprovalRow.run_id == run_id
                    )
                    .order_by(
                        AgentRunApprovalRow.requested_at.asc(),
                        AgentRunApprovalRow.approval_id.asc(),
                    )
                    .limit(limit)
                )

                if approval_status is not None:
                    statement = statement.where(
                        AgentRunApprovalRow.status
                        == approval_status
                    )

                rows = session.scalars(
                    statement
                ).all()

        except SQLAlchemyError as error:
            raise RuntimeError(
                "查询 Agent 审批记录失败："
                f"{type(error).__name__}: {str(error)}"
            ) from error

        return [
            ToolApprovalRequest(
                approval_id=row.approval_id,
                tool_call=ToolCall(
                    tool_name=row.tool_name,
                    arguments=dict(row.tool_arguments),
                ),
                plan_step_id=row.plan_step_id,
                side_effect_level=row.side_effect_level,
                is_idempotent=row.is_idempotent,
                decision_reason=row.decision_reason,
                status=row.status,
                requested_at=row.requested_at,
                resolved_at=row.resolved_at,
                resolved_by_user_id=row.resolved_by_user_id,
                resolution_note=row.resolution_note,
            )
            for row in rows
        ]

    def list_approval_queue(
        self,
        *,
        approval_status: ApprovalStatus = "pending",
        after_requested_at: datetime | None = None,
        after_approval_id: str | None = None,
        limit: int = 50,
    ) -> list[ApprovalQueueItem]:
        """
        从独立审批表中查询全局审批队列。

        查询按 requested_at、approval_id 稳定排序，支持游标分页。
        """
        if limit < 1 or limit > 500:
            raise ValueError(
                "limit 必须在 1 到 500 之间。"
            )

        if (
            after_requested_at is None
        ) != (
            after_approval_id is None
        ):
            raise ValueError(
                "分页游标必须同时提供 requested_at 和 approval_id。"
            )

        try:
            with self.session_factory() as session:
                statement = (
                    select(
                        AgentRunApprovalRow,
                        AgentRunRow.user_id,
                    )
                    .join(
                        AgentRunRow,
                        AgentRunRow.run_id
                        == AgentRunApprovalRow.run_id,
                    )
                    .where(
                        AgentRunApprovalRow.status
                        == approval_status
                    )
                    .order_by(
                        AgentRunApprovalRow.requested_at.asc(),
                        AgentRunApprovalRow.approval_id.asc(),
                    )
                    .limit(limit)
                )

                if after_requested_at is not None:
                    assert after_approval_id is not None

                    statement = statement.where(
                        or_(
                            AgentRunApprovalRow.requested_at
                            > after_requested_at,
                            and_(
                                AgentRunApprovalRow.requested_at
                                == after_requested_at,
                                AgentRunApprovalRow.approval_id
                                > after_approval_id,
                            ),
                        )
                    )

                rows = session.execute(
                    statement
                ).all()

        except SQLAlchemyError as error:
            raise RuntimeError(
                "查询全局审批队列失败："
                f"{type(error).__name__}: {str(error)}"
            ) from error

        return [
            ApprovalQueueItem(
                run_id=approval_row.run_id,
                requester_user_id=requester_user_id,
                approval=ToolApprovalRequest(
                    approval_id=approval_row.approval_id,
                    tool_call=ToolCall(
                        tool_name=approval_row.tool_name,
                        arguments=dict(
                            approval_row.tool_arguments
                        ),
                    ),
                    plan_step_id=approval_row.plan_step_id,
                    side_effect_level=(
                        approval_row.side_effect_level
                    ),
                    is_idempotent=approval_row.is_idempotent,
                    decision_reason=(
                        approval_row.decision_reason
                    ),
                    status=approval_row.status,
                    requested_at=approval_row.requested_at,
                    resolved_at=approval_row.resolved_at,
                    resolved_by_user_id=(
                        approval_row.resolved_by_user_id
                    ),
                    resolution_note=(
                        approval_row.resolution_note
                    ),
                ),
            )
            for approval_row, requester_user_id in rows
        ]

    def list_run_ids(
        self,
    ) -> list[str]:
        """
        按最新更新时间倒序返回 Run ID。
        """
        try:
            with self.session_factory() as session:
                rows = session.scalars(
                    select(AgentRunRow.run_id)
                    .order_by(
                        AgentRunRow.updated_at.desc()
                    )
                )

                return list(rows)

        except SQLAlchemyError as error:
            raise RuntimeError(
                "查询 Agent Run 列表失败："
                f"{type(error).__name__}: {str(error)}"
            ) from error
