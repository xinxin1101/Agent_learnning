from collections.abc import Callable
from datetime import datetime

from agent_learning.agent_runtime import SimpleAgent
from agent_learning.persistence.protocols import (
    AgentStateStore,
)
from agent_learning.schemas.agent_schema import (
    AgentEvent,
    AgentState,
    ApprovalQueueItem,
    ApprovalStatus,
    TaskRequest,
    ToolApprovalRequest,
)
from agent_learning.schemas.auth_schema import (
    ActorContext,
)
from agent_learning.storage import (
    RunStateStore,
)


class ApprovalNotFoundError(LookupError):
    """
    Raised when an approval id does not belong to the selected run.
    """


class ApprovalConflictError(ValueError):
    """
    Raised when an approval exists but cannot be resolved now.
    """


class AccessDeniedError(PermissionError):
    """
    Raised when an actor is not allowed to access or mutate a run.
    """


AgentFactory = Callable[
    [AgentStateStore],
    SimpleAgent,
]


def default_agent_factory(
    state_store: AgentStateStore,
) -> SimpleAgent:
    return SimpleAgent(
        state_store=state_store
    )


class AgentRunService:
    """
    Service boundary between FastAPI routes and Agent runtime.
    """

    def __init__(
        self,
        state_store: AgentStateStore | None = None,
        agent_factory: AgentFactory | None = None,
    ) -> None:
        self.state_store = (
            state_store
            or RunStateStore()
        )

        self.agent_factory = (
            agent_factory
            or default_agent_factory
        )

    def create_run(
        self,
        task_request: TaskRequest,
    ) -> AgentState:
        agent = self.agent_factory(
            self.state_store
        )

        return agent.run(task_request)

    def get_run(
        self,
        run_id: str,
    ) -> AgentState:
        return self.state_store.load_snapshot(
            run_id
        )

    def can_read_state(
        self,
        actor: ActorContext,
        state: AgentState,
    ) -> bool:
        return (
            actor.is_approver
            or state.task_request.user_id == actor.user_id
        )

    def get_run_for_actor(
        self,
        run_id: str,
        actor: ActorContext,
    ) -> AgentState:
        state = self.get_run(run_id)

        if not self.can_read_state(
            actor=actor,
            state=state,
        ):
            raise AccessDeniedError(
                "Actor cannot read this Agent Run."
            )

        return state

    def assert_is_approver(
        self,
        actor: ActorContext,
    ) -> None:
        if not actor.is_approver:
            raise AccessDeniedError(
                "Only approvers can perform this operation."
            )

    def list_run_events(
        self,
        run_id: str,
        *,
        after_sequence: int | None = None,
        limit: int = 100,
    ) -> list[AgentEvent]:
        """
        查询指定 Run 的事件时间线。

        先确认 Run 存在，再由底层 Store 返回事件。
        """
        if not self.state_store.run_exists(run_id):
            raise FileNotFoundError(
                "Agent Run not found."
            )

        return self.state_store.list_events(
            run_id,
            after_sequence=after_sequence,
            limit=limit,
        )

    def list_run_events_for_actor(
        self,
        run_id: str,
        actor: ActorContext,
        *,
        after_sequence: int | None = None,
        limit: int = 100,
    ) -> list[AgentEvent]:
        self.get_run_for_actor(
            run_id=run_id,
            actor=actor,
        )

        return self.list_run_events(
            run_id=run_id,
            after_sequence=after_sequence,
            limit=limit,
        )

    def list_run_approvals(
        self,
        run_id: str,
        *,
        approval_status: ApprovalStatus | None = None,
        limit: int = 100,
    ) -> list[ToolApprovalRequest]:
        """
        查询某个 Run 的审批记录。

        先确认 Run 存在，再查询审批投影表。
        """
        if not self.state_store.run_exists(run_id):
            raise FileNotFoundError(
                "Agent Run not found."
            )

        return self.state_store.list_approvals(
            run_id=run_id,
            approval_status=approval_status,
            limit=limit,
        )

    def list_run_approvals_for_actor(
        self,
        run_id: str,
        actor: ActorContext,
        *,
        approval_status: ApprovalStatus | None = None,
        limit: int = 100,
    ) -> list[ToolApprovalRequest]:
        self.get_run_for_actor(
            run_id=run_id,
            actor=actor,
        )

        return self.list_run_approvals(
            run_id=run_id,
            approval_status=approval_status,
            limit=limit,
        )

    def list_global_approval_queue(
        self,
        actor: ActorContext,
        *,
        approval_status: ApprovalStatus = "pending",
        after_requested_at: datetime | None = None,
        after_approval_id: str | None = None,
        limit: int = 50,
    ) -> list[ApprovalQueueItem]:
        self.assert_is_approver(actor)

        return self.state_store.list_approval_queue(
            approval_status=approval_status,
            after_requested_at=after_requested_at,
            after_approval_id=after_approval_id,
            limit=limit,
        )

    def get_approval_or_raise(
        self,
        state: AgentState,
        approval_id: str,
    ):
        for approval in state.tool_approvals:
            if approval.approval_id == approval_id:
                return approval

        raise ApprovalNotFoundError(
            "Approval request not found for this run."
        )

    def validate_approval_can_be_resolved(
        self,
        state: AgentState,
        approval_id: str,
    ) -> None:
        approval = self.get_approval_or_raise(
            state=state,
            approval_id=approval_id,
        )

        if state.run_status != "awaiting_approval":
            raise ApprovalConflictError(
                "Agent Run is not awaiting_approval."
            )

        if approval.status != "pending":
            raise ApprovalConflictError(
                "Approval request has already been resolved."
            )

        pending_count = sum(
            approval_item.status == "pending"
            for approval_item in state.tool_approvals
        )

        if pending_count != 1:
            raise ApprovalConflictError(
                "Approval state is inconsistent: exactly one "
                "pending approval request is required."
            )

    def approve_tool_approval(
        self,
        run_id: str,
        approval_id: str,
        expected_revision: int,
        actor: ActorContext,
        note: str | None = None,
    ) -> AgentState:
        self.assert_is_approver(actor)

        with self.state_store.lock_run(run_id):
            state = self.get_run(run_id)

            self.state_store.assert_expected_revision(
                state=state,
                expected_revision=expected_revision,
            )

            self.validate_approval_can_be_resolved(
                state=state,
                approval_id=approval_id,
            )

            agent = self.agent_factory(
                self.state_store
            )

            return agent.approve_tool_approval(
                run_id=run_id,
                approval_id=approval_id,
                note=note,
                expected_revision=expected_revision,
                resolved_by_user_id=actor.user_id,
            )

    def reject_tool_approval(
        self,
        run_id: str,
        approval_id: str,
        expected_revision: int,
        actor: ActorContext,
        note: str | None = None,
    ) -> AgentState:
        self.assert_is_approver(actor)

        with self.state_store.lock_run(run_id):
            state = self.get_run(run_id)

            self.state_store.assert_expected_revision(
                state=state,
                expected_revision=expected_revision,
            )

            self.validate_approval_can_be_resolved(
                state=state,
                approval_id=approval_id,
            )

            agent = self.agent_factory(
                self.state_store
            )

            return agent.reject_tool_approval(
                run_id=run_id,
                approval_id=approval_id,
                note=note,
                expected_revision=expected_revision,
                resolved_by_user_id=actor.user_id,
            )
