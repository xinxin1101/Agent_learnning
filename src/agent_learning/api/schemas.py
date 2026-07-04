from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from agent_learning.schemas.agent_schema import (
    AgentEventActor,
    AgentEventType,
    ApprovalStatus,
    RunStatus,
    ToolSideEffectLevel,
)
from agent_learning.schemas.auth_schema import (
    ActorRole,
)


class HealthResponse(BaseModel):
    status: Literal["ok"]


class RegisterUserRequest(BaseModel):
    """
    公开注册请求。

    不允许客户端传 role。
    """

    user_id: str = Field(
        min_length=3,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$",
    )

    password: str = Field(
        min_length=12,
        max_length=256,
    )


class PublicUserResponse(BaseModel):
    """
    对外安全用户信息。
    """

    user_id: str
    role: ActorRole


class AccessTokenResponse(BaseModel):
    """
    OAuth2 风格 Access Token 响应。
    """

    access_token: str
    token_type: str = "bearer"
    expires_in_seconds: int


class TokenPairResponse(BaseModel):
    """
    登录或刷新成功后返回的 Token 对。
    """

    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    access_expires_in_seconds: int
    refresh_expires_in_seconds: int


class RefreshTokenRequest(BaseModel):
    refresh_token: str = Field(
        min_length=20,
        max_length=2048,
    )


class CreateAgentRunRequest(BaseModel):
    task: str = Field(
        min_length=1,
        max_length=10_000,
        description="Task that the Agent should complete.",
    )

    priority: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Task priority.",
    )

    @field_validator("task")
    @classmethod
    def value_must_not_be_blank(
        cls,
        value: str,
    ) -> str:
        cleaned_value = value.strip()

        if not cleaned_value:
            raise ValueError(
                "Field must not be blank."
            )

        return cleaned_value


class TaskSummaryResponse(BaseModel):
    user_id: str
    task: str
    priority: Literal["low", "medium", "high"]


class PlanStepResponse(BaseModel):
    step_id: int
    goal: str
    success_criteria: str
    status: str


class ApprovalDecisionRequest(BaseModel):
    expected_revision: int = Field(
        ge=1,
        description=(
            "Agent Run revision observed by the client. "
            "The server returns 409 when it is stale."
        ),
    )

    note: str | None = Field(
        default=None,
        max_length=1_000,
        description="Optional human approval note.",
    )

    @field_validator("note")
    @classmethod
    def normalize_optional_note(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        cleaned_value = value.strip()

        return cleaned_value or None


class ToolApprovalResponse(BaseModel):
    approval_id: str

    status: ApprovalStatus

    tool_name: str
    argument_keys: list[str]

    plan_step_id: int

    side_effect_level: ToolSideEffectLevel
    is_idempotent: bool

    decision_reason: str

    requested_at: datetime
    resolved_at: datetime | None = None

    has_resolution_note: bool


class ApprovalQueueCursorResponse(BaseModel):
    requested_at: datetime
    approval_id: str


class ApprovalQueueItemResponse(BaseModel):
    run_id: str
    requester_user_id: str
    approval: ToolApprovalResponse


class ApprovalQueueResponse(BaseModel):
    approvals: list[ApprovalQueueItemResponse] = Field(
        default_factory=list
    )

    next_cursor: ApprovalQueueCursorResponse | None = None


class AgentRunApprovalsResponse(BaseModel):
    run_id: str

    approvals: list[ToolApprovalResponse] = Field(
        default_factory=list
    )


class AgentRunResponse(BaseModel):
    run_id: str

    state_revision: int

    task: TaskSummaryResponse

    run_status: RunStatus
    run_status_reason: str | None = None

    created_at: datetime
    updated_at: datetime

    current_plan_step_index: int
    current_plan_step_id: int | None = None

    plan_steps: list[PlanStepResponse] = Field(
        default_factory=list
    )

    tool_execution_count: int
    approval_count: int
    event_count: int

    approvals: list[ToolApprovalResponse] = Field(
        default_factory=list
    )

    pending_approval: ToolApprovalResponse | None = None

    final_answer: str | None = None
    final_answer_success: bool | None = None

    termination_reason: str | None = None
    last_checkpoint_reason: str | None = None


class AgentEventResponse(BaseModel):
    event_id: str
    sequence: int

    event_type: AgentEventType
    actor: AgentEventActor

    message: str

    payload: dict[str, Any] = Field(
        default_factory=dict
    )

    occurred_at: datetime


class AgentRunEventsResponse(BaseModel):
    run_id: str

    events: list[AgentEventResponse] = Field(
        default_factory=list
    )
