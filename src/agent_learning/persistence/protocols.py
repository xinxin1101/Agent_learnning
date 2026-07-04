from contextlib import AbstractContextManager
from datetime import datetime
from typing import Protocol

from agent_learning.schemas.agent_schema import (
    AgentEvent,
    AgentState,
    ApprovalQueueItem,
    ApprovalStatus,
    ToolApprovalRequest,
)


class AgentStateStore(Protocol):
    """
    Agent Runtime 所依赖的状态存储能力。

    Runtime 不需要知道底层是：
    - JSON 文件；
    - PostgreSQL；
    - Redis；
    - 云数据库；
    - 测试用内存实现。
    """

    def save_snapshot(
        self,
        state: AgentState,
        *,
        expected_revision: int | None = None,
    ) -> object:
        ...

    def load_snapshot(
        self,
        run_id: str,
    ) -> AgentState:
        ...

    def list_run_ids(
        self,
    ) -> list[str]:
        ...

    def run_exists(
        self,
        run_id: str,
    ) -> bool:
        ...

    def list_events(
        self,
        run_id: str,
        *,
        after_sequence: int | None = None,
        limit: int = 100,
    ) -> list[AgentEvent]:
        ...

    def list_approvals(
        self,
        run_id: str,
        *,
        approval_status: ApprovalStatus | None = None,
        limit: int = 100,
    ) -> list[ToolApprovalRequest]:
        ...

    def list_approval_queue(
        self,
        *,
        approval_status: ApprovalStatus = "pending",
        after_requested_at: datetime | None = None,
        after_approval_id: str | None = None,
        limit: int = 50,
    ) -> list[ApprovalQueueItem]:
        ...

    def assert_expected_revision(
        self,
        state: AgentState,
        expected_revision: int | None,
    ) -> None:
        ...

    def lock_run(
        self,
        run_id: str,
    ) -> AbstractContextManager[None]:
        ...
