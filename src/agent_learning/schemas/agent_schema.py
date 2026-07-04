from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4
from pydantic import BaseModel, Field, field_validator, model_validator,ValidationInfo
from typing import Self
from pathlib import Path


class TaskRequest(BaseModel):
    """
    鐢ㄦ埛鎻愪氦缁?Agent 鐨勪换鍔°€?
    """
    user_id: str = Field(description="用户 ID")
    task: str = Field(description="用户任务内容")
    priority: Literal["low", "medium", "high"] = Field(default="medium")


class ToolCall(BaseModel):
    """
    Agent 鍑嗗璋冪敤鐨勫伐鍏蜂俊鎭€?
    """
    tool_name: str = Field(description="工具名称")
    arguments: dict[str, Any] = Field(default_factory=dict, description="工具参数")


ToolSideEffectLevel = Literal[
    "read_only",
    "idempotent_write",
    "side_effecting",
]


ApprovalStatus = Literal[
    "pending",
    "approved",
    "rejected",
]


ToolErrorType = Literal[
    "validation_error",
    "execution_error",
    "interrupted_execution",
]


class ToolApprovalRequest(BaseModel):
    """
    A human approval request for a tool call that has not executed yet.
    """

    approval_id: str = Field(
        default_factory=lambda: uuid4().hex
    )

    tool_call: ToolCall

    plan_step_id: int = Field(ge=1)

    side_effect_level: ToolSideEffectLevel

    is_idempotent: bool

    decision_reason: str

    status: ApprovalStatus = "pending"

    requested_at: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )

    resolved_at: datetime | None = None

    resolved_by_user_id: str | None = Field(
        default=None,
        max_length=128,
    )

    resolution_note: str | None = None

    def approve(
        self,
        *,
        note: str | None = None,
        resolved_by_user_id: str,
    ) -> "ToolApprovalRequest":
        if self.status != "pending":
            raise ValueError(
                "Only pending approval requests can be approved."
            )

        return self.model_copy(
            update={
                "status": "approved",
                "resolved_at": datetime.now(timezone.utc),
                "resolved_by_user_id": resolved_by_user_id,
                "resolution_note": note,
            }
        )

    def reject(
        self,
        *,
        note: str | None = None,
        resolved_by_user_id: str,
    ) -> "ToolApprovalRequest":
        if self.status != "pending":
            raise ValueError(
                "Only pending approval requests can be rejected."
            )

        return self.model_copy(
            update={
                "status": "rejected",
                "resolved_at": datetime.now(timezone.utc),
                "resolved_by_user_id": resolved_by_user_id,
                "resolution_note": note,
            }
        )


class ApprovalQueueItem(BaseModel):
    """
    A pending approval together with the run owner that requested it.
    """

    run_id: str
    requester_user_id: str
    approval: ToolApprovalRequest


class ToolResult(BaseModel):
    """
    宸ュ叿鎵ц缁撴灉銆?
    """

    success: bool
    result: Any = None
    error: str | None = None

    error_type: ToolErrorType | None = None

    retryable: bool = False


class ToolDecision(BaseModel):
    """
    Executor 瀵瑰綋鍓嶈鍒掓楠ょ殑涓嬩竴姝ュ喅绛栥€?

    action:
    - tool锛氳皟鐢ㄤ竴涓湡瀹炲伐鍏?
    - complete_step锛氬綋鍓嶈鍒掓楠ゅ凡缁忓畬鎴?
    - finish锛氫换鍔℃棤娉曠户缁紝鎻愬墠缁撴潫鏁翠釜浠诲姟
    """

    action: Literal["tool", "complete_step", "finish"] = Field(
        description=(
            "Next action: tool calls a tool; "
            "complete_step marks the current step complete; "
            "finish 表示提前结束整个任务"
        )
    )

    tool_name: str | None = Field(
        default=None,
        description="当 action 为 tool 时，需要调用的工具名称"
    )

    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="工具调用参数"
    )

    reason: str = Field(
        min_length=1,
        description="Reason for choosing the current action."
    )

    @field_validator("tool_name", "reason")
    @classmethod
    def strip_and_validate_text(
        cls,
        value: str | None
    ) -> str | None:
        """
        鍘绘帀棣栧熬绌虹櫧锛屽苟鎷掔粷绾┖鐧藉瓧绗︿覆銆?

        tool_name 鍙互涓?None锛?
        reason 涓嶅厑璁镐负 None锛岀敱 reason: str 淇濊瘉銆?
        """
        if value is None:
            return None

        cleaned_value = value.strip()

        if not cleaned_value:
            raise ValueError("Field must not be blank.")

        return cleaned_value

    @model_validator(mode="after")
    def validate_action_fields(self) -> "ToolDecision":
        """
        鏍￠獙 action銆乼ool_name銆乤rguments 涔嬮棿鐨勫叧绯汇€?
        """
        if self.action == "tool":
            if self.tool_name is None:
                raise ValueError(
                    "tool_name is required when action is 'tool'."
                )

        else:
            if self.tool_name is not None:
                raise ValueError(
                    "tool_name must be None unless action is 'tool'."
                )

            if self.arguments:
                raise ValueError(
                    "arguments must be empty unless action is 'tool'."
                )

        return self

class PlanStep(BaseModel):
    """
    涓€涓彲妫€鏌ョ殑璁″垝姝ラ銆?
    """

    step_id: int = Field(
        ge=1,
        description="Plan step id, starting from 1."
    )

    goal: str = Field(
        min_length=1,
        description="当前步骤需要完成的目标"
    )

    success_criteria: str = Field(
        min_length=1,
        description="Criteria for deciding whether this step is complete."
    )

    status: Literal[
        "pending",
        "in_progress",
        "completed",
        "failed",
        "blocked"
    ] = Field(
        default="pending",
        description="Current execution status of the plan step."
    )

    @field_validator("goal", "success_criteria")
    @classmethod
    def strip_and_validate_text(cls, value: str) -> str:
        cleaned_value = value.strip()

        if not cleaned_value:
            raise ValueError("Plan step text must not be blank.")

        return cleaned_value


class TaskPlan(BaseModel):
    """
    涓€涓换鍔＄殑楂樺眰璁″垝銆?

    褰撳墠闄愬埗鏈€澶?4 涓楠わ紝
    闃叉 Planner 鎶婄畝鍗曚换鍔℃媶寰楄繃纰庛€?
    """

    steps: list[PlanStep] = Field(
        min_length=1,
        max_length=4,
        description="按执行顺序排列的计划步骤"
    )

    @model_validator(mode="after")
    def validate_step_ids(self) -> "TaskPlan":
        """
        瑕佹眰 step_id 蹇呴』浠?1 寮€濮嬭繛缁紪鍙凤紝
        骞朵笖涓庡垪琛ㄤ腑鐨勯『搴忎竴鑷淬€?
        """
        actual_ids = [step.step_id for step in self.steps]
        expected_ids = list(range(1, len(self.steps) + 1))

        if actual_ids != expected_ids:
            raise ValueError(
                "Plan step ids must be continuous from 1 "
                "and match the list order."
            )

        return self


class TextInputArgs(BaseModel):
    """
    鏂囨湰绫诲伐鍏风殑閫氱敤鍙傛暟妯″瀷銆?
    """
    text: str = Field(
        min_length=1,
        description="工具需要处理的文本内容"
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        """
        绂佹绾┖鏍笺€佺函鎹㈣鏂囨湰銆?
        """
        if not value.strip():
            raise ValueError("text must not be blank.")

        return value.strip()

class FinalAnswerResult(BaseModel):
    """
    鏈€缁堝洖绛旈樁娈电殑缁撴瀯鍖栫粨鏋溿€?

    success锛?
    鏈€缁堝洖绛旀槸鍚︾敱 LLM 鎴愬姛鐢熸垚銆?

    answer锛?
    鏃犺鎴愬姛杩樻槸澶辫触锛岄兘蹇呴』鏈変竴娈靛彲浠ヨ繑鍥炵粰鐢ㄦ埛鐨勬枃鏈€?
    澶辫触鏃堕€氬父鏄厹搴曟彁绀恒€?

    error锛?
    鏈€缁堝洖绛旂敓鎴愬け璐ユ椂鐨勫唴閮ㄩ敊璇師鍥犮€?
    涓昏鐢ㄤ簬鏃ュ織涓庤皟璇曪紝涓嶅簲鐩存帴鏆撮湶缁欐櫘閫氱敤鎴枫€?
    """

    success: bool

    answer: str = Field(
        min_length=1,
        description="Final answer text shown to the user."
    )

    error: str | None = Field(
        default=None,
        description="Internal final-answer generation error."
    )


class ToolExecutionRecord(BaseModel):
    """
    涓€娆″畬鏁寸殑宸ュ叿鎵ц璁板綍銆?

    瀹冩妸锛?
    - 宸ュ叿璋冪敤璇锋眰锛?
    - 褰撳墠鎵ц鐘舵€侊紱
    - 宸ュ叿杩斿洖缁撴灉锛?
    - 鎵€灞炶鍒掓楠わ紱

    鏀舵嫝鍒板悓涓€涓璞′腑銆?
    """

    execution_id: str = Field(
        default_factory=lambda: uuid4().hex,
        min_length=1,
        description="本次工具执行的唯一标识"
    )

    tool_call: ToolCall = Field(
        description="The concrete tool call executed in this record."
    )

    plan_step_id: int | None = Field(
        default=None,
        ge=1,
        description="本次工具调用所属的计划步骤编号"
    )

    status: Literal[
        "running",
        "succeeded",
        "failed"
    ] = Field(
        default="running",
        description="Lifecycle status of the tool execution."
    )

    result: ToolResult | None = Field(
        default=None,
        description=(
            "Result returned after tool execution. "
            "Result must be None while status is running."
        )
    )

    def mark_finished(
            self,
            result: ToolResult
    ) -> "ToolExecutionRecord":
        """
        鏍规嵁宸ュ叿鎵ц缁撴灉锛岀敓鎴愪竴鏉″凡缁撴潫鐨勫伐鍏锋墽琛岃褰曘€?

        瑙勫垯锛?
        - 鍙湁 running 鐘舵€佺殑璁板綍鍙互缁撴潫锛?
        - result.success 涓?True 鏃讹紝鐘舵€佸彉涓?succeeded锛?
        - result.success 涓?False 鏃讹紝鐘舵€佸彉涓?failed锛?
        - 淇濈暀 execution_id銆乼ool_call 鍜?plan_step_id銆?
        """
        if self.status != "running":
            raise ValueError(
                "Only a running tool execution can be finished."
            )

        final_status = (
            "succeeded"
            if result.success
            else "failed"
        )

        return ToolExecutionRecord(
            execution_id=self.execution_id,
            tool_call=self.tool_call,
            plan_step_id=self.plan_step_id,
            status=final_status,
            result=result
        )

    @model_validator(mode="after")
    def validate_status_and_result(
        self
    ) -> "ToolExecutionRecord":
        """
        淇濊瘉 status 涓?result 鐨勭粍鍚堝叧绯诲悎鐞嗐€?
        """
        if self.status == "running":
            if self.result is not None:
                raise ValueError(
                    "result must be None while status is running."
                )

        elif self.status == "succeeded":
            if self.result is None:
                raise ValueError(
                    "result is required when status is succeeded."
                )

            if not self.result.success:
                raise ValueError(
                    "result.success must be True when status is succeeded."
                )

        elif self.status == "failed":
            if self.result is None:
                raise ValueError(
                    "result is required when status is failed."
                )

            if self.result.success:
                raise ValueError(
                    "result.success must be False when status is failed."
                )

        return self


class CountWordsArgs(TextInputArgs):
    """
    count_words 宸ュ叿鍙傛暟銆?
    """
    pass


class ExtractKeywordsArgs(TextInputArgs):
    """
    extract_keywords 宸ュ叿鍙傛暟銆?
    """
    pass


class SummarizeTextArgs(TextInputArgs):
    """
    summarize_text 宸ュ叿鍙傛暟銆?
    """
    pass


class ReverseTextArgs(TextInputArgs):
    """
    reverse_text 宸ュ叿鍙傛暟銆?
    """
    pass

class UpperTextArgs(TextInputArgs):
    """
    upper_text 宸ュ叿鍙傛暟銆?
    """
    pass

AgentEventType = Literal[
    "run_created",
    "run_started",
    "run_status_changed",
    "plan_created",
    "plan_failed",
    "plan_step_started",
    "plan_step_completed",
    "plan_step_blocked",
    "decision_started",
    "decision_made",
    "tool_execution_started",
    "tool_execution_finished",
    "tool_approval_requested",
    "tool_approval_approved",
    "tool_approval_rejected",
    "tool_call_started",
    "tool_call_succeeded",
    "tool_call_failed",
    "run_resumed",
    "recovery_requires_review",
    "final_answer_started",
    "final_answer_succeeded",
    "final_answer_failed",
    "run_finalized",
    "run_finished",
    "runtime_error",
]

AgentEventActor = Literal[
    "system",
    "llm",
    "tool",
    "human",
]

AgentEventLevel = Literal[
    "info",
    "warning",
    "error",
]


class AgentEvent(BaseModel):
    """
    One immutable audit event in an Agent run.

    Payload should contain metadata only. Full tool output,
    raw file contents, secrets, and large values belong in
    domain records such as ToolExecutionRecord, not here.
    """

    event_id: str = Field(
        default_factory=lambda: uuid4().hex
    )

    sequence: int = Field(
        ge=1
    )

    run_id: str

    event_type: AgentEventType

    actor: AgentEventActor

    message: str = Field(
        min_length=1,
        max_length=500
    )

    payload: dict[str, Any] = Field(
        default_factory=dict
    )

    occurred_at: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(
        cls,
        value: str
    ) -> str:
        cleaned_value = value.strip()

        if not cleaned_value:
            raise ValueError(
                "Event message must not be blank."
            )

        return cleaned_value


class ReadTextFileArgs(BaseModel):
    """
    read_text_file 宸ュ叿鐨勮緭鍏ュ弬鏁般€?

    relative_path 蹇呴』鏄浉瀵逛簬 Agent 宸ヤ綔鍖虹殑璺緞锛?
    渚嬪锛?
    - demo.txt
    - notes/todo.md
    - data/example.json

    涓嶅厑璁镐紶鍏ョ鐩樼粷瀵硅矾寰勩€?
    """

    relative_path: str = Field(
        min_length=1,
        description=(
            "Text file path relative to the Agent workspace. "
            "For example: demo.txt or notes/todo.md."
        )
    )

    @field_validator("relative_path")
    @classmethod
    def relative_path_must_be_safe_format(
        cls,
        value: str
    ) -> str:
        cleaned_value = value.strip()

        if not cleaned_value:
            raise ValueError(
                "relative_path must not be blank."
            )

        if "\x00" in cleaned_value:
            raise ValueError(
                "relative_path must not contain null bytes."
            )

        path = Path(cleaned_value)

        # 涓嶅厑璁?Windows 缁濆璺緞锛屼緥濡傦細
        # E:\private\secret.txt
        #
        # 涔熶笉鍏佽 Unix 缁濆璺緞锛屼緥濡傦細
        # /etc/passwd
        if path.is_absolute() or path.drive:
            raise ValueError(
                "relative_path 必须是相对于工作区的路径，"
                "不能使用绝对路径。"
            )

        return cleaned_value


RunStatus = Literal[
    "created",
    "running",
    "awaiting_approval",
    "completed",
    "blocked",
    "failed",
    "requires_review",
]


RUN_STATUS_TRANSITIONS: dict[str, frozenset[str]] = {
    "created": frozenset(
        {
            "running",
            "failed",
        }
    ),
    "running": frozenset(
        {
            "awaiting_approval",
            "completed",
            "blocked",
            "failed",
            "requires_review",
        }
    ),
    "awaiting_approval": frozenset(
        {
            "running",
            "blocked",
            "failed",
            "requires_review",
        }
    ),
    "completed": frozenset(),
    "blocked": frozenset(),
    "failed": frozenset(),
    "requires_review": frozenset(),
}


AUTO_TERMINAL_RUN_STATUSES = frozenset(
    {
        "completed",
        "blocked",
        "failed",
        "requires_review",
    }
)


class AgentState(BaseModel):
    """
    Agent 鎵ц杩囩▼涓殑瀹屾暣鐘舵€併€?
    """

    task_request: TaskRequest

    run_id: str = Field(
        default_factory=lambda: uuid4().hex,
        min_length=1,
        description="本次 Agent 运行的唯一标识"
    )

    state_revision: int = Field(
        default=0,
        ge=0,
        description=(
            "当前 AgentState 最近一次成功持久化后的版本号。"
            "用于检测并发写入冲突。"
        )
    )

    run_status: RunStatus = "created"

    run_status_reason: str | None = None

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )

    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )

    last_checkpoint_reason: str | None = None

    plan: TaskPlan | None = None

    current_plan_step_index: int = Field(
        default=0,
        ge=0,
        description="Index of the current plan step."
    )

    events: list[AgentEvent] = Field(
        default_factory=list,
        description="Structured audit events for this run."
    )

    steps: list[str] = Field(
        default_factory=list,
        description="Short human-readable execution log."
    )

    tool_executions: list[ToolExecutionRecord] = Field(
        default_factory=list,
        description="本次任务中的完整工具执行记录"
    )

    tool_approvals: list[ToolApprovalRequest] = Field(
        default_factory=list,
        description="Human approval requests for high-risk tool calls."
    )

    termination_reason: str | None = None

    final_answer: str | None = None

    final_answer_success: bool | None = Field(
        default=None,
        description=(
            "Whether the final answer was generated successfully. "
            "None means the final-answer phase has not run."
        )
    )

    final_answer_error: str | None = Field(
        default=None,
        description="Internal error from final-answer generation."
    )

    def record_event(
        self,
        event_type: AgentEventType,
        actor: AgentEventActor,
        message: str,
        payload: dict[str, Any] | None = None
    ) -> AgentEvent:
        event = AgentEvent(
            sequence=len(self.events) + 1,
            run_id=self.run_id,
            event_type=event_type,
            actor=actor,
            message=message,
            payload={} if payload is None else payload,
        )

        self.events.append(event)
        self.updated_at = event.occurred_at

        return event

    def validate_event_log(self) -> None:
        for expected_sequence, event in enumerate(
            self.events,
            start=1
        ):
            if event.run_id != self.run_id:
                raise ValueError(
                    "Event belongs to a different run_id: "
                    f"{event.event_id}"
                )

            if event.sequence != expected_sequence:
                raise ValueError(
                    "Event sequence is not continuous: "
                    f"expected {expected_sequence}, "
                    f"got {event.sequence}."
                )

    def validate_status_reason(
        self,
        reason: str
    ) -> str:
        if not isinstance(reason, str):
            raise ValueError(
                "Status transition reason must be a string."
            )

        cleaned_reason = reason.strip()

        if not cleaned_reason:
            raise ValueError(
                "Status transition reason must not be blank."
            )

        return cleaned_reason

    def transition_to(
        self,
        next_status: RunStatus,
        reason: str,
        allow_same: bool = False
    ) -> None:
        cleaned_reason = self.validate_status_reason(
            reason
        )

        current_status = self.run_status

        if next_status not in RUN_STATUS_TRANSITIONS:
            raise ValueError(
                f"Unknown target run status: {next_status}"
            )

        if current_status == next_status:
            if not allow_same:
                raise ValueError(
                    "Repeated run status transition is not allowed: "
                    f"{current_status}"
                )

            self.run_status_reason = cleaned_reason
            self.updated_at = datetime.now(
                timezone.utc
            )

            self.record_event(
                event_type="run_status_changed",
                actor="system",
                message=(
                    "Agent Run status refreshed: "
                    f"{current_status}."
                ),
                payload={
                    "previous_status": current_status,
                    "next_status": next_status,
                    "reason": cleaned_reason,
                    "same_status_refresh": True,
                }
            )
            return

        allowed_next_statuses = RUN_STATUS_TRANSITIONS.get(
            current_status
        )

        if allowed_next_statuses is None:
            raise ValueError(
                f"Unknown current run status: {current_status}"
            )

        if next_status not in allowed_next_statuses:
            raise ValueError(
                "Illegal Agent Run status transition: "
                f"{current_status} -> {next_status}"
            )

        previous_status = self.run_status

        self.run_status = next_status
        self.run_status_reason = cleaned_reason
        self.updated_at = datetime.now(
            timezone.utc
        )

        self.record_event(
            event_type="run_status_changed",
            actor="system",
            message=(
                "Agent Run status changed: "
                f"{previous_status} -> {next_status}."
            ),
            payload={
                "previous_status": previous_status,
                "next_status": next_status,
                "reason": cleaned_reason,
            }
        )

    def is_auto_terminal(self) -> bool:
        return self.run_status in AUTO_TERMINAL_RUN_STATUSES

    def mark_checkpoint(
        self,
        reason: str
    ) -> None:
        """
        鏇存柊蹇収鍏冧俊鎭€?
        鐪熸鍐欏叆纾佺洏鐢?RunStateStore 璐熻矗銆?        """
        self.updated_at = datetime.now(
            timezone.utc
        )

        self.last_checkpoint_reason = reason

    @model_validator(mode="after")
    def validate_state_integrity(self) -> "AgentState":
        self.validate_event_log()

        return self
