import json
from typing import Any

from pydantic import ValidationError

from agent_learning.schemas.agent_schema import (
    AgentEventActor,
    AgentEventLevel,
    AgentEventType,
    AgentState,
    FinalAnswerResult,
    PlanStep,
    RunStatus,
    TaskPlan,
    TaskRequest,
    ToolApprovalRequest,
    ToolCall,
    ToolDecision,
    ToolExecutionRecord,
    ToolResult,
)

from agent_learning.config import (
    MAX_EXECUTION_HISTORY_CONTEXT_CHARS,
    MAX_TOOL_OUTPUT_CONTEXT_CHARS,
)
from agent_learning.persistence.protocols import (
    AgentStateStore,
)
from agent_learning.storage import (
    RunStateStore,
    StateRevisionConflictError,
)
from agent_learning.llm_client import LLMClient
from agent_learning.tools.base import BaseTool
from agent_learning.tools.file_tools import (
    ReadTextFileTool,
)
from agent_learning.tools.text_tools import (
    CountWordsTool,
    ExtractKeywordsTool,
    ReverseTextTool,
    SummarizeTextTool,
    UpperTextTool,
)


class SimpleAgent:
    """
    甯︽樉寮忚鍒掔殑澶氭 Agent銆?

    褰撳墠鑳藉姏锛?
    1. 鑷姩娉ㄥ唽宸ュ叿锛?
    2. 鑷姩鐢熸垚宸ュ叿璇存槑锛?
    3. 鍏堢敓鎴愰珮灞備换鍔¤鍒掞紱
    4. 鍥寸粫褰撳墠璁″垝姝ラ杩涜澶氳疆鍐崇瓥锛?
    5. 鏀寔宸ュ叿璋冪敤銆佸畬鎴愭楠ゅ拰鎻愬墠缁撴潫锛?
    6. 鏀寔閲嶅璋冪敤妫€娴嬪拰澶辫触鎭㈠锛?
    7. 闄愬埗宸ュ叿璋冪敤娆℃暟鍜屽喅绛栬疆鏁帮紱
    8. 鏈€鍚庢牴鎹鍒掋€佸伐鍏风粨鏋滃拰缁撴潫鍘熷洜鐢熸垚鏈€缁堝洖绛斻€?
    """

    def __init__(
        self,
        max_tool_steps: int = 3,
        max_decision_rounds: int = 8,
        max_tool_output_context_chars: int = (
            MAX_TOOL_OUTPUT_CONTEXT_CHARS
        ),
        max_execution_history_context_chars: int = (
            MAX_EXECUTION_HISTORY_CONTEXT_CHARS
        ),
        state_store: AgentStateStore | None = None
    ) -> None:
        """
        max_tool_steps锛?
        涓€娆′换鍔℃渶澶氬厑璁稿疄闄呰皟鐢ㄥ灏戞宸ュ叿銆?

        max_decision_rounds锛?
        涓€娆′换鍔℃渶澶氬厑璁?LLM 鍋氬灏戞鈥滀笅涓€姝ュ喅绛栤€濄€?
        鍐崇瓥鍖呮嫭 tool銆乧omplete_step銆乫inish銆?
        """
        if max_tool_steps < 1:
            raise ValueError("max_tool_steps must be at least 1.")

        if max_decision_rounds < 1:
            raise ValueError(
                "max_decision_rounds must be at least 1."
            )

        if max_tool_output_context_chars < 256:
            raise ValueError(
                "max_tool_output_context_chars "
                "must be at least 256."
            )

        if max_execution_history_context_chars < 1024:
            raise ValueError(
                "max_execution_history_context_chars "
                "must be at least 1024."
            )

        tool_list = [
            CountWordsTool(),
            ExtractKeywordsTool(),
            SummarizeTextTool(),
            ReverseTextTool(),
            UpperTextTool(),
            ReadTextFileTool(),
        ]

        self.tools = self.build_tool_registry(tool_list)
        self.llm_client = LLMClient()

        self.max_tool_steps = max_tool_steps
        self.max_decision_rounds = max_decision_rounds
        self.max_tool_output_context_chars = (
            max_tool_output_context_chars
        )
        self.max_execution_history_context_chars = (
            max_execution_history_context_chars
        )
        self.state_store = state_store or RunStateStore()

    def checkpoint_state(
        self,
        state: AgentState,
        reason: str
    ) -> None:
        """
        鏇存柊鐘舵€佸揩鐓у厓淇℃伅骞跺啓鍏ョ鐩樸€?
        """
        state.mark_checkpoint(reason)

        self.state_store.save_snapshot(state)

    def transition_and_checkpoint(
        self,
        state: AgentState,
        next_status: RunStatus,
        status_reason: str,
        checkpoint_reason: str,
        allow_same: bool = False
    ) -> None:
        state.transition_to(
            next_status=next_status,
            reason=status_reason,
            allow_same=allow_same
        )

        self.checkpoint_state(
            state,
            reason=checkpoint_reason
        )

    def determine_terminal_run_status(
        self,
        state: AgentState
    ) -> RunStatus:
        """
        鏍规嵁鏈€缁堢姸鎬佺‘瀹氫竴娆?Agent Run 鐨勬暣浣撶姸鎬併€?
        """
        if (
            state.plan is not None
            and any(
                step.status in {
                    "blocked",
                    "failed",
                }
                for step in state.plan.steps
            )
        ):
            return "blocked"

        if (
            state.final_answer_success is True
            and
            state.plan is not None
            and state.plan.steps
            and all(
                step.status == "completed"
                for step in state.plan.steps
            )
        ):
            return "completed"

        return "failed"

    def validate_state_for_resume(
        self,
        state: AgentState
    ) -> None:
        """
        ????????????????
        """
        pending_approvals = [
            approval
            for approval in state.tool_approvals
            if approval.status == "pending"
        ]

        if state.run_status == "awaiting_approval":
            if len(pending_approvals) != 1:
                raise ValueError(
                    "awaiting_approval requires exactly one "
                    "pending approval request."
                )

        elif pending_approvals:
            raise ValueError(
                "pending approval request exists while run is not "
                "awaiting_approval."
            )

        if state.plan is None:
            if state.current_plan_step_index != 0:
                raise ValueError(
                    "任务尚未生成计划，但当前步骤索引不是 0。"
                )

            if state.tool_executions:
                raise ValueError(
                    "任务尚未生成计划，但已经存在工具执行记录。"
                )

            return

        step_count = len(state.plan.steps)

        if not (
            0
            <= state.current_plan_step_index
            <= step_count
        ):
            raise ValueError(
                "当前计划步骤索引超出计划范围。"
            )

        for index, step in enumerate(state.plan.steps):
            if (
                index
                < state.current_plan_step_index
                and step.status != "completed"
            ):
                raise ValueError(
                    "当前步骤索引之前存在未完成步骤，"
                    "任务状态不一致。"
                )

        if state.current_plan_step_index == step_count:
            if not all(
                step.status == "completed"
                for step in state.plan.steps
            ):
                raise ValueError(
                    "当前步骤索引已到达计划末尾，"
                    "但计划中仍存在未完成步骤。"
                )

            return

        current_step = state.plan.steps[
            state.current_plan_step_index
        ]

        if current_step.status == "completed":
            raise ValueError(
                "当前步骤已完成，但当前步骤索引尚未推进到下一步。"
            )

    def has_unfinished_tool_execution(
        self,
        state: AgentState
    ) -> bool:
        """
        ????????? running ????????
        """
        return any(
            execution.status == "running"
            for execution in state.tool_executions
        )

    def get_running_tool_executions(
        self,
        state: AgentState
    ) -> list[ToolExecutionRecord]:
        return [
            execution
            for execution in state.tool_executions
            if execution.status == "running"
        ]

    def replace_tool_execution(
        self,
        state: AgentState,
        updated_execution: ToolExecutionRecord
    ) -> None:
        for index, execution in enumerate(
            state.tool_executions
        ):
            if (
                execution.execution_id
                == updated_execution.execution_id
            ):
                state.tool_executions[index] = updated_execution
                return

        raise RuntimeError(
            "Tool execution record not found: "
            f"{updated_execution.execution_id}"
        )

    def mark_interrupted_read_only_execution_retryable(
        self,
        state: AgentState,
        execution: ToolExecutionRecord
    ) -> bool:
        tool_name = execution.tool_call.tool_name
        tool = self.tools.get(tool_name)

        if tool is None:
            return False

        if not tool.can_resume_after_interruption():
            return False

        interrupted_result = ToolResult(
            success=False,
            error=(
                "Tool execution was interrupted before a reliable "
                "result was persisted. The tool is read-only and "
                "idempotent, so the Agent may decide whether to "
                "retry it in a later decision round."
            ),
            error_type="interrupted_execution",
            retryable=True,
        )

        finished_execution = execution.mark_finished(
            interrupted_result
        )

        self.replace_tool_execution(
            state=state,
            updated_execution=finished_execution
        )

        state.steps.append(
            "Interrupted read-only tool execution converted to "
            f"retryable failure: {tool_name}."
        )

        return True

    def prepare_state_for_resume(
        self,
        state: AgentState
    ) -> bool:
        """
        涓烘仮澶嶈繍琛屽仛瀹夊叏妫€鏌ャ€?
        """
        if state.run_status in {
            "completed",
            "blocked",
            "failed",
            "requires_review",
        }:
            return False

        try:
            self.validate_state_for_resume(state)

        except ValueError as error:
            state.termination_reason = (
                "任务快照状态不一致，不能自动恢复："
                f"{str(error)}"
            )

            state.steps.append(
                state.termination_reason
            )

            self.record_event(
                state=state,
                event_type="recovery_requires_review",
                message="Resume requires human review.",
                level="warning",
                details={
                    "reason_type": "state_validation_failed",
                }
            )

            self.transition_and_checkpoint(
                state=state,
                next_status="requires_review",
                status_reason=(
                    "Resume state consistency validation failed."
                ),
                checkpoint_reason="resume_state_validation_failed"
            )

            return False

        if state.run_status == "awaiting_approval":
            return False

        running_executions = self.get_running_tool_executions(
            state
        )

        if not running_executions:
            state.steps.append(
                "Agent run resumed from persisted snapshot."
            )

            self.record_event(
                state=state,
                event_type="run_resumed",
                message=(
                    "Agent run resumed from persisted snapshot."
                ),
                details={
                    "tool_execution_count": len(
                        state.tool_executions
                    ),
                    "approval_count": len(
                        state.tool_approvals
                    ),
                }
            )

            self.transition_and_checkpoint(
                state=state,
                next_status="running",
                status_reason=(
                    "Agent run resumed from persisted snapshot."
                ),
                checkpoint_reason="run_resumed",
                allow_same=True
            )

            return True

        if len(running_executions) > 1:
            state.termination_reason = (
                "Multiple running tool executions were found in "
                "the snapshot, so automatic recovery is not safe."
            )

            state.steps.append(
                state.termination_reason
            )

            self.record_event(
                state=state,
                event_type="recovery_requires_review",
                message="Resume requires human review.",
                level="warning",
                details={
                    "reason_type": "multiple_running_tools",
                }
            )

            self.transition_and_checkpoint(
                state=state,
                next_status="requires_review",
                status_reason=(
                    "Multiple running tool executions were found."
                ),
                checkpoint_reason="resume_multiple_running_tools"
            )

            return False

        running_execution = running_executions[0]

        can_resume = (
            self.mark_interrupted_read_only_execution_retryable(
                state=state,
                execution=running_execution
            )
        )

        if not can_resume:
            state.termination_reason = (
                "Interrupted tool execution cannot be recovered "
                "automatically because the tool is unknown or may "
                "have side effects: "
                f"{running_execution.tool_call.tool_name}."
            )

            state.steps.append(
                state.termination_reason
            )

            self.record_event(
                state=state,
                event_type="recovery_requires_review",
                message="Resume requires human review.",
                level="warning",
                details={
                    "reason_type": (
                        "side_effecting_tool_interrupted"
                    ),
                    "tool_name": (
                        running_execution.tool_call.tool_name
                    ),
                }
            )

            self.transition_and_checkpoint(
                state=state,
                next_status="requires_review",
                status_reason=(
                    "Interrupted tool execution requires review."
                ),
                checkpoint_reason="resume_requires_human_review"
            )

            return False

        state.steps.append(
            "Agent run resumed from persisted snapshot."
        )

        self.record_event(
            state=state,
            event_type="run_resumed",
            message="Agent run resumed from persisted snapshot.",
            details={
                "tool_execution_count": len(
                    state.tool_executions
                ),
                "approval_count": len(
                    state.tool_approvals
                ),
            }
        )

        self.transition_and_checkpoint(
            state=state,
            next_status="running",
            status_reason=(
                "Interrupted read-only tool was marked retryable."
            ),
            checkpoint_reason="resume_interrupted_read_only_tool",
            allow_same=True
        )

        return True

    def build_tool_registry(
        self,
        tools: list[BaseTool]
    ) -> dict[str, BaseTool]:
        """
        鏍规嵁宸ュ叿瀵硅薄鍒楄〃锛岃嚜鍔ㄦ瀯寤哄伐鍏锋敞鍐岃〃銆?

        娉ㄥ唽琛ㄧ殑 key 鑷姩浣跨敤 tool.name锛?
        閬垮厤鎵嬪啓 key 涓庡伐鍏峰唴閮?name 涓嶄竴鑷淬€?
        """
        registry: dict[str, BaseTool] = {}

        for tool in tools:
            if tool.name in registry:
                raise ValueError(
                    f"工具注册失败：发现重复工具名 {tool.name!r}"
                )

            registry[tool.name] = tool

        return registry

    def get_valid_tool_names(self) -> set[str]:
        """
        杩斿洖褰撳墠 Agent 宸叉敞鍐岀殑鐪熷疄宸ュ叿鍚嶃€?
        """
        return set(self.tools.keys())

    def is_valid_tool_name(self, tool_name: str) -> bool:
        """
        鍒ゆ柇宸ュ叿鍚嶆槸鍚﹀瓨鍦ㄤ簬褰撳墠宸ュ叿娉ㄥ唽琛ㄣ€?
        """
        return tool_name in self.get_valid_tool_names()

    def requires_human_approval(
        self,
        tool: BaseTool
    ) -> bool:
        return tool.side_effect_level != "read_only"

    def get_pending_tool_approval(
        self,
        state: AgentState
    ) -> ToolApprovalRequest | None:
        pending_requests = [
            approval
            for approval in state.tool_approvals
            if approval.status == "pending"
        ]

        if not pending_requests:
            return None

        if len(pending_requests) > 1:
            raise RuntimeError(
                "Multiple pending approval requests found."
            )

        return pending_requests[0]

    def replace_tool_approval(
        self,
        state: AgentState,
        updated_approval: ToolApprovalRequest
    ) -> None:
        for index, approval in enumerate(
            state.tool_approvals
        ):
            if approval.approval_id == updated_approval.approval_id:
                state.tool_approvals[index] = updated_approval
                return

        raise RuntimeError(
            "Tool approval request not found: "
            f"{updated_approval.approval_id}"
        )

    def request_tool_approval(
        self,
        state: AgentState,
        current_plan_step: PlanStep,
        tool: BaseTool,
        tool_call: ToolCall,
        decision_reason: str
    ) -> ToolApprovalRequest:
        existing_pending = self.get_pending_tool_approval(
            state
        )

        if existing_pending is not None:
            raise RuntimeError(
                "A pending tool approval already exists."
            )

        approval = ToolApprovalRequest(
            tool_call=tool_call,
            plan_step_id=current_plan_step.step_id,
            side_effect_level=tool.side_effect_level,
            is_idempotent=tool.is_idempotent,
            decision_reason=decision_reason,
        )

        state.tool_approvals.append(approval)

        state.steps.append(
            "Tool approval requested: "
            f"{tool_call.tool_name}; "
            f"approval_id={approval.approval_id}."
        )

        self.record_event(
            state=state,
            event_type="tool_approval_requested",
            message=(
                "Tool approval requested: "
                f"{tool_call.tool_name}."
            ),
            plan_step_id=current_plan_step.step_id,
            details={
                "approval_id": approval.approval_id,
                "tool_name": tool_call.tool_name,
                "side_effect_level": tool.side_effect_level,
                "is_idempotent": tool.is_idempotent,
            }
        )

        self.transition_and_checkpoint(
            state=state,
            next_status="awaiting_approval",
            status_reason=(
                "Tool call requires human approval: "
                f"{tool_call.tool_name}."
            ),
            checkpoint_reason=(
                "tool_approval_requested:"
                f"{approval.approval_id}"
            )
        )

        return approval

    def approve_tool_approval(
        self,
        run_id: str,
        approval_id: str,
        resolved_by_user_id: str,
        note: str | None = None,
        expected_revision: int | None = None,
    ) -> AgentState:
        """
        Approve one pending high-risk tool call.

        expected_revision is used by API callers to reject stale
        browser tabs or stale in-memory decisions.
        """
        with self.state_store.lock_run(run_id):
            state = self.state_store.load_snapshot(run_id)

            self.state_store.assert_expected_revision(
                state=state,
                expected_revision=expected_revision,
            )

            if state.run_status != "awaiting_approval":
                raise ValueError(
                    "Run is not awaiting approval."
                )

            approval = self.get_pending_tool_approval(state)

            if approval is None:
                raise ValueError(
                    "No pending tool approval exists."
                )

            if approval.approval_id != approval_id:
                raise ValueError(
                    "approval_id does not match the pending request."
                )

            if state.plan is None:
                raise RuntimeError(
                    "Awaiting approval state has no plan."
                )

            if not (
                0
                <= state.current_plan_step_index
                < len(state.plan.steps)
            ):
                raise RuntimeError(
                    "Current plan step index is invalid."
                )

            current_plan_step = state.plan.steps[
                state.current_plan_step_index
            ]

            if current_plan_step.step_id != approval.plan_step_id:
                raise RuntimeError(
                    "Approval does not match the current plan step."
                )

            tool = self.tools.get(
                approval.tool_call.tool_name
            )

            if tool is None:
                current_plan_step.status = "blocked"

                state.termination_reason = (
                    "Approved tool is no longer registered: "
                    f"{approval.tool_call.tool_name}."
                )

                self.checkpoint_state(
                    state,
                    reason="approved_tool_missing"
                )

                return self.finalize_run(state)

            approved_approval = approval.approve(
                note=note,
                resolved_by_user_id=resolved_by_user_id,
            )

            self.replace_tool_approval(
                state=state,
                updated_approval=approved_approval
            )

            state.steps.append(
                "Tool approval approved: "
                f"{approval.tool_call.tool_name}; "
                f"approval_id={approval.approval_id}."
            )

            self.record_event(
                state=state,
                event_type="tool_approval_approved",
                message=(
                    "Tool approval approved: "
                    f"{approval.tool_call.tool_name}."
                ),
                plan_step_id=approval.plan_step_id,
                details={
                    "approval_id": approval.approval_id,
                    "tool_name": approval.tool_call.tool_name,
                    "has_note": note is not None,
                }
            )

            self.transition_and_checkpoint(
                state=state,
                next_status="running",
                status_reason=(
                    "Human approved tool call; Agent will continue."
                ),
                checkpoint_reason=(
                    "tool_approval_approved:"
                    f"{approval.approval_id}"
                )
            )

            return self.execute_approved_tool_and_continue(
                state=state,
                current_plan_step=current_plan_step,
                tool=tool,
                tool_call=approval.tool_call,
            )

    def execute_approved_tool_and_continue(
        self,
        state: AgentState,
        current_plan_step: PlanStep,
        tool: BaseTool,
        tool_call: ToolCall
    ) -> AgentState:
        if len(state.tool_executions) >= self.max_tool_steps:
            current_plan_step.status = "blocked"

            state.termination_reason = (
                "Maximum tool execution budget reached."
            )

            self.checkpoint_state(
                state,
                reason="approved_tool_budget_exhausted"
            )

            return self.finalize_run(state)

        running_execution = ToolExecutionRecord(
            tool_call=tool_call,
            plan_step_id=current_plan_step.step_id
        )

        state.tool_executions.append(running_execution)

        execution_index = len(state.tool_executions) - 1

        self.record_event(
            state=state,
            event_type="tool_execution_started",
            message=(
                "Tool execution started: "
                f"{tool_call.tool_name}."
            ),
            plan_step_id=current_plan_step.step_id,
            details={
                "execution_id": running_execution.execution_id,
                "tool_name": tool_call.tool_name,
                "side_effect_level": tool.side_effect_level,
                "is_idempotent": tool.is_idempotent,
            }
        )

        self.checkpoint_state(
            state,
            reason=(
                "approved_tool_execution_started:"
                f"{running_execution.execution_id}"
            )
        )

        result = tool.execute(tool_call.arguments)

        finished_execution = running_execution.mark_finished(
            result
        )

        state.tool_executions[execution_index] = (
            finished_execution
        )

        self.record_event(
            state=state,
            event_type="tool_execution_finished",
            message=(
                "Tool execution finished: "
                f"{tool_call.tool_name}."
            ),
            plan_step_id=current_plan_step.step_id,
            details={
                "execution_id": finished_execution.execution_id,
                "tool_name": tool_call.tool_name,
                "success": result.success,
                "error_type": result.error_type,
                "retryable": result.retryable,
            }
        )

        self.checkpoint_state(
            state,
            reason=(
                "approved_tool_execution_finished:"
                f"{finished_execution.execution_id}"
            )
        )

        if result.success:
            state.steps.append(
                "Approved tool executed: "
                f"{tool_call.tool_name}."
            )

            return self._run_state(state)

        should_continue = self.handle_failed_tool_execution(
            state=state,
            current_plan_step=current_plan_step,
            execution=finished_execution
        )

        if should_continue:
            return self._run_state(state)

        return self.finalize_run(state)

    def reject_tool_approval(
        self,
        run_id: str,
        approval_id: str,
        resolved_by_user_id: str,
        note: str | None = None,
        expected_revision: int | None = None,
    ) -> AgentState:
        """
        Reject one pending high-risk tool call.
        """
        with self.state_store.lock_run(run_id):
            state = self.state_store.load_snapshot(run_id)

            self.state_store.assert_expected_revision(
                state=state,
                expected_revision=expected_revision,
            )

            if state.run_status != "awaiting_approval":
                raise ValueError(
                    "Run is not awaiting approval."
                )

            approval = self.get_pending_tool_approval(state)

            if approval is None:
                raise ValueError(
                    "No pending tool approval exists."
                )

            if approval.approval_id != approval_id:
                raise ValueError(
                    "approval_id does not match the pending request."
                )

            if state.plan is None:
                raise RuntimeError(
                    "Awaiting approval state has no plan."
                )

            current_plan_step = state.plan.steps[
                state.current_plan_step_index
            ]

            rejected_approval = approval.reject(
                note=note,
                resolved_by_user_id=resolved_by_user_id,
            )

            self.replace_tool_approval(
                state=state,
                updated_approval=rejected_approval
            )

            current_plan_step.status = "blocked"

            state.termination_reason = (
                "Human rejected high-risk tool call: "
                f"{approval.tool_call.tool_name}."
            )

            state.steps.append(
                "Tool approval rejected: "
                f"{approval.tool_call.tool_name}; "
                f"approval_id={approval.approval_id}."
            )

            self.record_event(
                state=state,
                event_type="tool_approval_rejected",
                message=(
                    "Tool approval rejected: "
                    f"{approval.tool_call.tool_name}."
                ),
                plan_step_id=approval.plan_step_id,
                details={
                    "approval_id": approval.approval_id,
                    "tool_name": approval.tool_call.tool_name,
                    "has_note": note is not None,
                }
            )

            self.transition_and_checkpoint(
                state=state,
                next_status="blocked",
                status_reason=(
                    "Human rejected pending high-risk tool call."
                ),
                checkpoint_reason=(
                    "tool_approval_rejected:"
                    f"{approval.approval_id}"
                )
            )

            return self.finalize_run(state)

    def record_event(
            self,
            state: AgentState,
            event_type: AgentEventType,
            message: str,
            level: AgentEventLevel = "info",
            plan_step_id: int | None = None,
            details: dict[str, Any] | None = None
    ) -> None:
        """
        Append a structured audit event while preserving the legacy
        human-readable steps log used by main.py.
        """
        payload = {} if details is None else dict(details)

        if plan_step_id is not None:
            payload.setdefault(
                "plan_step_id",
                plan_step_id
            )

        if level != "info":
            payload.setdefault(
                "level",
                level
            )

        state.record_event(
            event_type=event_type,
            actor=self.infer_event_actor(event_type),
            message=message,
            payload=payload
        )

        state.steps.append(message)

    def infer_event_actor(
        self,
        event_type: AgentEventType
    ) -> AgentEventActor:
        if event_type in {
            "plan_created",
            "plan_failed",
            "decision_started",
            "decision_made",
            "plan_step_completed",
            "plan_step_blocked",
            "final_answer_started",
            "final_answer_succeeded",
            "final_answer_failed",
        }:
            return "llm"

        if event_type in {
            "tool_execution_finished",
            "tool_call_succeeded",
            "tool_call_failed",
        }:
            return "tool"

        if event_type in {
            "tool_approval_approved",
            "tool_approval_rejected",
        }:
            return "human"

        return "system"

    def get_current_plan_step(
        self,
        state: AgentState
    ) -> PlanStep | None:
        """
        鑾峰彇褰撳墠姝ｅ湪鎵ц鐨勮鍒掓楠ゃ€?

        娌℃湁璁″垝锛屾垨鑰呮墍鏈夋楠ゅ潎宸插畬鎴愭椂锛岃繑鍥?None銆?
        """
        if state.plan is None:
            return None

        if state.current_plan_step_index >= len(state.plan.steps):
            return None

        return state.plan.steps[state.current_plan_step_index]

    def build_plan_summary(self, state: AgentState) -> str:
        """
        灏嗕换鍔¤鍒掑強姣忎竴姝ョ姸鎬佹暣鐞嗕负鏂囨湰锛?
        鐢ㄤ簬 Executor 鍐崇瓥鍜屾渶缁堝洖绛旂敓鎴愩€?
        """
        if state.plan is None:
            return "当前没有可用任务计划。"

        summary_items = []

        for step in state.plan.steps:
            summary_items.append(
                f"""
Step {step.step_id}
Goal: {step.goal}
Success criteria: {step.success_criteria}
Status: {step.status}
""".strip()
            )

        return "\n\n".join(summary_items)

    def create_task_plan(self, task: str) -> TaskPlan | None:
        """
        Ask the LLM to create a concise, executable task plan.
        """
        tools_prompt = self.build_tools_prompt()

        prompt = f"""
你是一个 AI Agent 的任务规划器。

请把用户任务拆解成少量、可执行、可验证的步骤。

当前 Agent 可用工具如下：

{tools_prompt}

用户任务：
{task}

要求：
1. 只生成 1 到 4 个步骤。
2. 每个步骤都应该有明确目标和成功标准。
3. 不要生成无法验证的泛泛步骤。
4. 不要调用不存在的工具。
5. 不要假设 Agent 可以访问未声明的能力。
6. 不要输出额外解释。
7. 如果任务可以直接完成，也仍然生成一个简短步骤。
8. 如果用户任务超出 Agent 能力范围，请生成用于确认限制或停止的步骤。
9. 只返回 JSON，不要 Markdown，不要代码块。

返回格式必须是：

{{
  "steps": [
    {{
      "step_id": 1,
      "goal": "步骤目标",
      "success_criteria": "成功标准"
    }}
  ]
}}
"""

        llm_result = self.llm_client.chat_json(prompt)

        if not llm_result.success:
            print("任务计划生成失败：", llm_result.error)
            print("模型原始输出：", llm_result.text)
            return None

        try:
            return TaskPlan(**llm_result.data)

        except ValidationError as e:
            print("TaskPlan 结构校验失败：")
            print(e)
            print("模型解析后的数据：", llm_result.data)
            return None
    def build_tool_call_signature(
        self,
        tool_name: str,
        arguments: dict[str, Any]
    ) -> str:
        """
        鏍规嵁宸ュ叿鍚嶅拰鍙傛暟锛岀敓鎴愮ǔ瀹氱殑璋冪敤绛惧悕銆?

        鐩稿悓宸ュ叿鍚?+ 鐩稿悓鍙傛暟锛?
        搴斿綋寰楀埌鐩稿悓绛惧悕銆?
        """
        arguments_text = json.dumps(
            arguments,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str
        )

        return f"{tool_name}|{arguments_text}"

    def is_interrupted_retryable_execution(
        self,
        execution: ToolExecutionRecord
    ) -> bool:
        result = execution.result

        return (
            execution.status == "failed"
            and result is not None
            and result.success is False
            and result.error_type == "interrupted_execution"
            and result.retryable is True
        )

    def has_seen_tool_call(
        self,
        state: AgentState,
        tool_name: str,
        arguments: dict[str, Any]
    ) -> bool:
        """
        鍒ゆ柇褰撳墠宸ュ叿璋冪敤鏄惁宸茬粡鍦ㄥ巻鍙茶褰曚腑鍑虹幇杩囥€?

        鍙嫤鎴€滃伐鍏峰悕鐩稿悓涓斿弬鏁板畬鍏ㄧ浉鍚屸€濈殑璋冪敤銆?
        """
        current_signature = self.build_tool_call_signature(
            tool_name=tool_name,
            arguments=arguments
        )

        for previous_execution in state.tool_executions:
            previous_call = previous_execution.tool_call
            previous_signature = self.build_tool_call_signature(
                tool_name=previous_call.tool_name,
                arguments=previous_call.arguments
            )

            if previous_signature != current_signature:
                continue

            if self.is_interrupted_retryable_execution(
                previous_execution
            ):
                continue

            return True

        return False

    def finalize_run(self, state: AgentState) -> AgentState:
        """
        缁熶竴澶勭悊涓€娆?Agent 浠诲姟鐨勬敹灏鹃€昏緫銆?

        璐熻矗锛?
        1. 鐢熸垚鏈€缁堝洖绛旓紱
        2. 淇濆瓨鏈€缁堝洖绛旂姸鎬侊紱
        3. 璁板綍鏈€缁堝洖绛旀垚鍔熸垨澶辫触锛?
        4. 璁板綍鏈浠诲姟缁撴潫锛?
        5. 淇濆瓨瀹屾暣鐘舵€佸揩鐓с€?
        """
        self.record_event(
            state=state,
            event_type="final_answer_started",
            message="开始生成最终回答。"
        )

        answer_result: FinalAnswerResult = self.generate_final_answer(
            task=state.task_request.task,
            state=state
        )

        state.final_answer = answer_result.answer
        state.final_answer_success = answer_result.success
        state.final_answer_error = answer_result.error

        if answer_result.success:
            self.record_event(
                state=state,
                event_type="final_answer_succeeded",
                message="最终回答生成成功。"
            )
        else:
            self.record_event(
                state=state,
                event_type="final_answer_failed",
                level="error",
                message="最终回答生成失败，已返回兜底提示。",
                details={
                    "has_internal_error": answer_result.error is not None
                }
            )

        self.record_event(
            state=state,
            event_type="run_finished",
            message="Agent 本次运行结束，准备保存执行记录。",
            details={
                "termination_reason": state.termination_reason,
                "final_answer_success": state.final_answer_success,
                "tool_execution_count": len(state.tool_executions)
            }
        )

        terminal_status = self.determine_terminal_run_status(
            state
        )

        self.record_event(
            state=state,
            event_type="run_finalized",
            message=(
                "Agent run finalized with terminal status."
            ),
            details={
                "final_status": terminal_status,
                "final_answer_success": (
                    state.final_answer_success
                ),
                "tool_execution_count": len(
                    state.tool_executions
                ),
                "approval_count": len(
                    state.tool_approvals
                ),
            }
        )

        self.transition_and_checkpoint(
            state=state,
            next_status=terminal_status,
            status_reason=(
                "Agent finalized final answer and terminal status."
            ),
            checkpoint_reason="run_finalized",
            allow_same=True
        )

        return state


    def run(self, task_request: TaskRequest) -> AgentState:
        """
        鍒涘缓涓€娆″叏鏂扮殑 Agent Run銆?
        """
        state = AgentState(
            task_request=task_request
        )

        state.steps.append(
            "已创建新的 Agent 任务。"
        )

        self.record_event(
            state=state,
            event_type="run_created",
            message="New Agent run created.",
            details={
                "run_id": state.run_id,
                "priority": task_request.priority
            }
        )

        self.transition_and_checkpoint(
            state=state,
            next_status="running",
            status_reason="New Agent run started.",
            checkpoint_reason="run_started"
        )

        return self._run_state(state)

    def resume(
        self,
        run_id: str
    ) -> AgentState:
        """
        浠庢湰鍦板揩鐓ф仮澶嶄竴娆″皻鏈畬鎴愮殑 Agent Run銆?
        """
        state = self.state_store.load_snapshot(
            run_id
        )

        can_resume = self.prepare_state_for_resume(
            state
        )

        if not can_resume:
            return state

        return self._run_state(state)

    def _run_state(
        self,
        state: AgentState
    ) -> AgentState:
        """
        鎵ц鎴栫户缁墽琛屼竴涓凡鏈?AgentState锛屽苟鍦ㄦ湭澶勭悊寮傚父鏃跺敖閲忚惤鐩樸€?
        """
        try:
            return self._run_state_impl(state)

        except StateRevisionConflictError:
            raise

        except Exception as error:
            state.termination_reason = (
                "Agent 运行发生未处理异常："
                f"{type(error).__name__}: {str(error)}"
            )

            state.steps.append(
                state.termination_reason
            )

            try:
                self.record_event(
                    state=state,
                    event_type="runtime_error",
                    message=(
                        "Unexpected Agent runtime error."
                    ),
                    level="error",
                    details={
                        "exception_type": type(error).__name__,
                    }
                )

                self.transition_and_checkpoint(
                    state=state,
                    next_status="failed",
                    status_reason="Unexpected runtime error.",
                    checkpoint_reason="unexpected_runtime_error"
                )

            except Exception:
                pass

            return state

    def _run_state_impl(
        self,
        state: AgentState
    ) -> AgentState:
        """
        鎵ц鎴栫户缁墽琛屼竴涓凡鏈?AgentState銆?
        """
        task_request = state.task_request

        if state.plan is None:
            plan = self.create_task_plan(task_request.task)

            if plan is None:
                self.record_event(
                    state=state,
                    event_type="plan_failed",
                    level="error",
                    message="任务计划生成失败，不调用工具。"
                )
                state.termination_reason = "任务计划生成失败。"

                self.transition_and_checkpoint(
                    state=state,
                    next_status="failed",
                    status_reason="Task plan creation failed.",
                    checkpoint_reason="plan_creation_failed"
                )

                return self.finalize_run(state)

            state.plan = plan

            self.record_event(
                state=state,
                event_type="plan_created",
                message=f"任务计划生成成功，共 {len(plan.steps)} 个步骤。",
                details={
                    "plan_step_count": len(plan.steps),
                    "step_ids": [
                        step.step_id
                        for step in plan.steps
                    ],
                }
            )

            self.checkpoint_state(
                state,
                reason="plan_created"
            )

        for decision_round in range(
            1,
            self.max_decision_rounds + 1
        ):
            current_plan_step = self.get_current_plan_step(state)

            if current_plan_step is None:
                state.termination_reason = "所有计划步骤已完成。"
                state.steps.append("所有计划步骤均已完成。")
                break

            if current_plan_step.status == "pending":
                current_plan_step.status = "in_progress"

                self.record_event(
                    state=state,
                    event_type="plan_step_started",
                    message=(
                        "Plan step started: "
                        f"{current_plan_step.step_id}."
                    ),
                    plan_step_id=current_plan_step.step_id,
                    details={
                        "plan_step_id": current_plan_step.step_id,
                    }
                )

                self.checkpoint_state(
                    state,
                    reason=(
                        "plan_step_started:"
                        f"{current_plan_step.step_id}"
                    )
                )

            state.steps.append(
                f"开始第 {decision_round} 次决策，"
                f"当前执行计划步骤 {current_plan_step.step_id}。"
            )

            decision = self.llm_select_next_action(
                task=task_request.task,
                state=state,
                current_plan_step=current_plan_step
            )

            if decision is None:
                current_plan_step.status = "blocked"

                state.steps.append(
                    "LLM 下一步决策无效，停止继续执行。"
                )

                state.termination_reason = (
                    "LLM 下一步决策无效。"
                )

                self.checkpoint_state(
                    state,
                    reason="run_blocked"
                )
                break

            self.record_event(
                state=state,
                event_type="decision_made",
                message=(
                    f"LLM 决策动作：{decision.action}；"
                    f"决策原因：{decision.reason}"
                ),
                plan_step_id=current_plan_step.step_id,
                details={
                    "action": decision.action,
                    "tool_name": decision.tool_name,
                    "argument_keys": list(decision.arguments.keys())
                }
            )

            if decision.action == "complete_step":
                current_plan_step.status = "completed"

                self.record_event(
                    state=state,
                    event_type="plan_step_completed",
                    message=f"计划步骤 {current_plan_step.step_id} 已完成。",
                    plan_step_id=current_plan_step.step_id,
                    details={
                        "goal": current_plan_step.goal
                    }
                )

                state.current_plan_step_index += 1

                self.checkpoint_state(
                    state,
                    reason=(
                        "plan_step_completed:"
                        f"{current_plan_step.step_id}"
                    )
                )

                # 鏈€鍚庝竴涓楠ゅ畬鎴愬悗锛岀珛鍗崇粨鏉燂紝
                # 閬垮厤鍒氬ソ鐢ㄥ敖鍐崇瓥杞暟鏃惰璇垽涓衡€滆揪鍒颁笂闄愨€濄€?
                if self.get_current_plan_step(state) is None:
                    state.termination_reason = "所有计划步骤已完成。"
                    state.steps.append("所有计划步骤均已完成。")
                    break

                continue

            if decision.action == "finish":
                current_plan_step.status = "blocked"

                state.steps.append(
                    "LLM 判断任务无法安全继续，提前结束。"
                )

                state.termination_reason = (
                    f"任务提前结束：{decision.reason}"
                )

                self.checkpoint_state(
                    state,
                    reason="run_blocked"
                )
                break

            # ToolDecision 宸查檺鍒?action 鍙湁涓夌銆?
            # 杩欎竴灞傛槸棰濆闃插尽锛岄伩鍏嶆湭鏉ユ墿灞?action 鏃舵倓鎮勮惤鍏ュ伐鍏烽€昏緫銆?
            if decision.action != "tool":
                current_plan_step.status = "blocked"

                state.steps.append(
                    f"发现未知决策动作：{decision.action}。"
                )

                state.termination_reason = "发现未知决策动作。"

                self.checkpoint_state(
                    state,
                    reason="run_blocked"
                )
                break

            if decision.tool_name is None:
                current_plan_step.status = "blocked"

                state.steps.append(
                    "决策要求调用工具，但没有提供工具名。"
                )

                state.termination_reason = (
                    "工具决策缺少工具名。"
                )

                self.checkpoint_state(
                    state,
                    reason="run_blocked"
                )
                break

            if not self.is_valid_tool_name(decision.tool_name):
                current_plan_step.status = "blocked"

                state.steps.append(
                    f"工具名校验失败：{decision.tool_name} "
                    "不在当前注册表中。"
                )

                state.termination_reason = (
                    "工具名不在当前注册表中。"
                )

                self.checkpoint_state(
                    state,
                    reason="run_blocked"
                )
                break

            if len(state.tool_executions) >= self.max_tool_steps:
                current_plan_step.status = "blocked"

                state.steps.append(
                    f"已达到最大工具调用次数："
                    f"{self.max_tool_steps}。"
                )

                state.termination_reason = (
                    "达到最大工具调用次数。"
                )

                self.checkpoint_state(
                    state,
                    reason="run_blocked"
                )
                break

            tool = self.tools.get(decision.tool_name)

            if tool is None:
                current_plan_step.status = "blocked"

                state.steps.append(
                    f"注册表中找不到工具：{decision.tool_name}。"
                )

                state.termination_reason = (
                    "工具注册表中找不到对应工具。"
                )

                self.checkpoint_state(
                    state,
                    reason="run_blocked"
                )
                break

            if self.has_seen_tool_call(
                state=state,
                tool_name=decision.tool_name,
                arguments=decision.arguments
            ):
                current_plan_step.status = "blocked"

                state.steps.append(
                    "检测到重复工具调用："
                    f"{decision.tool_name} 的参数与历史调用完全相同。"
                )

                state.termination_reason = (
                    "检测到无意义重复工具调用。"
                )

                self.checkpoint_state(
                    state,
                    reason="run_blocked"
                )
                break

            tool_call = ToolCall(
                tool_name=decision.tool_name,
                arguments=decision.arguments
            )

            if self.requires_human_approval(tool):
                self.request_tool_approval(
                    state=state,
                    current_plan_step=current_plan_step,
                    tool=tool,
                    tool_call=tool_call,
                    decision_reason=decision.reason,
                )

                return state

            execution_index = len(state.tool_executions)

            running_execution = ToolExecutionRecord(
                tool_call=tool_call,
                plan_step_id=current_plan_step.step_id,
                status="running"
            )

            state.tool_executions.append(running_execution)

            self.record_event(
                state=state,
                event_type="tool_execution_started",
                message=(
                    "Tool execution started: "
                    f"{tool_call.tool_name}."
                ),
                plan_step_id=current_plan_step.step_id,
                details={
                    "execution_id": running_execution.execution_id,
                    "tool_name": tool_call.tool_name,
                    "side_effect_level": tool.side_effect_level,
                    "is_idempotent": tool.is_idempotent,
                }
            )

            self.checkpoint_state(
                state,
                reason=(
                    "tool_execution_started:"
                    f"{running_execution.execution_id}"
                )
            )

            self.record_event(
                state=state,
                event_type="tool_call_started",
                message=f"准备调用工具：{decision.tool_name}",
                plan_step_id=current_plan_step.step_id,
                details={
                    "tool_name": decision.tool_name,
                    "argument_keys": list(decision.arguments.keys())
                }
            )

            # 蹇呴』缁熶竴璧?execute()銆?
            # execute() 璐熻矗鍙傛暟鏍￠獙銆佸弬鏁版竻娲楀拰寮傚父淇濇姢銆?
            result = tool.execute(
                running_execution.tool_call.arguments
            )

            finished_execution = running_execution.mark_finished(result)

            state.tool_executions[execution_index] = finished_execution

            self.record_event(
                state=state,
                event_type="tool_execution_finished",
                message=(
                    "Tool execution finished: "
                    f"{tool_call.tool_name}."
                ),
                plan_step_id=current_plan_step.step_id,
                details={
                    "execution_id": finished_execution.execution_id,
                    "tool_name": tool_call.tool_name,
                    "success": result.success,
                    "error_type": result.error_type,
                    "retryable": result.retryable,
                }
            )

            self.checkpoint_state(
                state,
                reason=(
                    "tool_execution_finished:"
                    f"{finished_execution.execution_id}"
                )
            )

            if result.success:
                result_type = (
                    type(result.result).__name__
                    if result.result is not None
                    else None
                )

                self.record_event(
                    state=state,
                    event_type="tool_call_succeeded",
                    message=f"工具 {decision.tool_name} 调用成功。",
                    plan_step_id=current_plan_step.step_id,
                    details={
                        "tool_name": decision.tool_name,
                        "result_type": result_type
                    }
                )

                state.steps.append(
                    "工具调用成功："
                    f"{tool_call.tool_name}。"
                )

                # 宸ュ叿鎴愬姛 鈮?褰撳墠璁″垝姝ラ瀹屾垚銆?
                # 涓嬩竴杞敱 LLM 鏍规嵁瀹屾垚鏍囧噯鍜屽伐鍏风粨鏋滃垽鏂槸鍚?complete_step銆?
                continue

            event_level: AgentEventLevel = (
                "warning"
                if result.retryable
                else "error"
            )

            self.record_event(
                state=state,
                event_type="tool_call_failed",
                level=event_level,
                message=(
                    f"工具 {decision.tool_name} 调用失败。"
                    f"失败类型：{result.error_type}；"
                    f"是否允许继续决策：{result.retryable}"
                ),
                plan_step_id=current_plan_step.step_id,
                details={
                    "tool_name": decision.tool_name,
                    "error_type": result.error_type,
                    "retryable": result.retryable
                }
            )

            should_continue = self.handle_failed_tool_execution(
                state=state,
                current_plan_step=current_plan_step,
                execution=finished_execution
            )

            if should_continue:
                continue

            self.checkpoint_state(
                state,
                reason="run_blocked"
            )

            break

        else:
            # for 寰幆鑷劧鑰楀敖锛岃鏄庢病鏈夎 break 鎻愬墠缁堟銆?
            current_plan_step = self.get_current_plan_step(state)

            if current_plan_step is None:
                state.termination_reason = "所有计划步骤已完成。"
                state.steps.append("所有计划步骤均已完成。")
            else:
                current_plan_step.status = "blocked"

                state.steps.append(
                    f"达到最大决策次数："
                    f"{self.max_decision_rounds}。"
                )

                state.termination_reason = "达到最大决策次数。"

                self.checkpoint_state(
                    state,
                    reason="run_blocked"
                )

        return self.finalize_run(state)

    def build_tools_prompt(self) -> str:
        """
        鑷姩鐢熸垚鎵€鏈夊凡娉ㄥ唽宸ュ叿鐨勮缁嗚鏄庛€?
        """
        tool_descriptions = []

        for tool in self.tools.values():
            tool_descriptions.append(
                tool.to_prompt_description()
            )

        return "\n\n".join(tool_descriptions)

    def serialize_value_for_context(
        self,
        value: Any
    ) -> str:
        """
        灏嗕换鎰忓伐鍏风粨鏋滆浆鎹㈡垚閫傚悎鏀惧叆 LLM 涓婁笅鏂囩殑鏂囨湰銆?

        姝ｅ父鎯呭喌涓嬩娇鐢?JSON锛屼究浜庢ā鍨嬬悊瑙ｇ粨鏋勩€?
        濡傛灉 value 鏃犳硶 JSON 搴忓垪鍖栵紝鍒欓€€鍖栦负 repr(value)銆?
        """
        try:
            return json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                default=str
            )

        except (TypeError, ValueError):
            return repr(value)

    def truncate_text_with_budget(
        self,
        text: str,
        max_chars: int,
        marker_label: str
    ) -> tuple[str, bool]:
        """
        鎸夋寚瀹氬瓧绗﹂绠楁埅鏂枃鏈€?

        杩斿洖锛?
        - 棰勮鏂囨湰锛?
        - 鏄惁鍙戠敓鎴柇銆?

        鎴柇鍚庝繚鐣欏紑澶村拰缁撳熬锛?
        鍥犱负寮€澶撮€氬父鍖呭惈鏍囬銆佸瓧娈靛悕銆佷笂涓嬫枃锛?
        缁撳熬閫氬父鍖呭惈缁撴灉銆佺姸鎬佹垨缁撹銆?
        """
        if max_chars < 1:
            raise ValueError(
                "max_chars must be at least 1."
            )

        if len(text) <= max_chars:
            return text, False

        marker = (
            "\n\n"
            f"... [{marker_label}已截断：原始长度 {len(text)} 字符，"
            "仅保留开头与结尾] ..."
            "\n\n"
        )

        visible_budget = max_chars - len(marker)

        if visible_budget <= 0:
            fallback = (
                f"[{marker_label}已截断]"
            )

            return fallback[:max_chars], True

        head_chars = visible_budget * 2 // 3
        tail_chars = visible_budget - head_chars

        preview = (
            text[:head_chars]
            + marker
            + text[-tail_chars:]
        )

        return preview, True

    def truncate_text_for_context(
        self,
        text: str
    ) -> tuple[str, bool]:
        """
        浣跨敤鈥滃崟鏉″伐鍏疯緭鍑洪绠椻€濇埅鏂枃鏈€?
        """
        return self.truncate_text_with_budget(
            text=text,
            max_chars=self.max_tool_output_context_chars,
            marker_label="工具输出"
        )

    def build_tool_output_preview(
        self,
        value: Any
    ) -> tuple[str, int, bool]:
        """
        鎶婂伐鍏风粨鏋滆浆鎹负鈥滅粰 LLM 鐪嬬殑棰勮鈥濄€?

        杩斿洖锛?
        - preview锛氭埅鏂悗鐨勬枃鏈紱
        - original_char_count锛氬師濮嬫枃鏈暱搴︼紱
        - truncated锛氭槸鍚﹀彂鐢熸埅鏂€?
        """
        raw_text = self.serialize_value_for_context(value)

        preview, truncated = self.truncate_text_for_context(
            raw_text
        )

        return preview, len(raw_text), truncated

    def build_tool_arguments_preview(
        self,
        arguments: dict[str, Any]
    ) -> tuple[str, int, bool]:
        """
        宸ュ叿鍙傛暟涔熷彲鑳藉緢闀匡紝鍥犳涔熻闄愬埗杩涘叆 Prompt 鐨勯暱搴︺€?
        """
        raw_text = self.serialize_value_for_context(
            arguments
        )

        preview, truncated = self.truncate_text_with_budget(
            text=raw_text,
            max_chars=self.max_tool_output_context_chars,
            marker_label="工具参数"
        )

        return preview, len(raw_text), truncated

    def build_detailed_execution_history_block(
        self,
        execution: ToolExecutionRecord
    ) -> str:
        """
        构建单条工具执行记录的详细版本。
        """
        tool_call = execution.tool_call
        result = execution.result

        (
            arguments_preview,
            arguments_char_count,
            arguments_truncated
        ) = self.build_tool_arguments_preview(
            tool_call.arguments
        )

        common_lines = [
            f"执行 ID：{execution.execution_id}",
            f"计划步骤：{execution.plan_step_id}",
            f"工具：{tool_call.tool_name}",
            f"参数原始字符数：{arguments_char_count}",
            f"参数已截断：{arguments_truncated}",
            "参数预览：",
            arguments_preview,
        ]

        if execution.status == "running":
            return "\n".join(
                common_lines
                + [
                    "状态：running",
                ]
            )

        if result is None:
            return "\n".join(
                common_lines
                + [
                    f"状态：{execution.status}",
                    "结果：缺少 ToolResult。",
                ]
            )

        if result.success:
            (
                result_preview,
                result_char_count,
                result_truncated
            ) = self.build_tool_output_preview(
                result.result
            )

            return "\n".join(
                common_lines
                + [
                    "状态：succeeded",
                    f"结果原始字符数：{result_char_count}",
                    f"结果已截断：{result_truncated}",
                    "结果预览：",
                    result_preview,
                ]
            )

        error_text = (
            result.error
            or "工具执行失败，但未返回错误信息。"
        )

        (
            error_preview,
            error_char_count,
            error_truncated
        ) = self.build_tool_output_preview(
            error_text
        )

        return "\n".join(
            common_lines
            + [
                "状态：failed",
                f"错误类型：{result.error_type}",
                f"可重试：{result.retryable}",
                f"错误原始字符数：{error_char_count}",
                f"错误已截断：{error_truncated}",
                "错误信息预览：",
                error_preview,
            ]
        )

    def build_compact_execution_history_block(
        self,
        execution: ToolExecutionRecord
    ) -> str:
        """
        构建单条工具执行记录的简短摘要版本。
        """
        tool_call = execution.tool_call
        result = execution.result

        if isinstance(tool_call.arguments, dict):
            argument_keys = ", ".join(
                sorted(
                    str(key)
                    for key in tool_call.arguments.keys()
                )
            )

            if not argument_keys:
                argument_keys = "无"

        else:
            argument_keys = "非字典参数"

        summary_parts = [
            f"执行 ID：{execution.execution_id}",
            f"步骤：{execution.plan_step_id}",
            f"工具：{tool_call.tool_name}",
            f"参数键：{argument_keys}",
            f"状态：{execution.status}",
        ]

        if result is None:
            summary_parts.append(
                "结果：缺少 ToolResult"
            )

        elif result.success:
            summary_parts.append(
                "结果：成功，完整结果已保存在执行记录中"
            )

        else:
            error_text = (
                result.error
                or "工具执行失败，但未返回错误信息。"
            )

            error_preview, _ = self.truncate_text_with_budget(
                text=error_text,
                max_chars=180,
                marker_label="错误摘要"
            )

            summary_parts.extend(
                [
                    f"错误类型：{result.error_type}",
                    f"可重试：{result.retryable}",
                    f"错误摘要：{error_preview}",
                ]
            )

        return " | ".join(summary_parts)

    def build_compressed_execution_history(
        self,
        detailed_blocks: list[str],
        compact_blocks: list[str]
    ) -> str:
        """
        当完整执行历史超出全局预算时，保留最近详情并压缩较早记录。
        """
        budget = self.max_execution_history_context_chars
        record_count = len(detailed_blocks)

        compression_header = (
            "执行历史已压缩："
            f"共 {record_count} 条工具执行记录。"
            "较早记录以摘要形式呈现，"
            "最近记录保留较详细的上下文预览。"
        )

        recent_heading = "最近记录详情："
        old_heading = "较早记录摘要："

        detailed_budget = budget * 2 // 3

        selected_recent_reversed: list[str] = []
        used_chars = 0
        first_recent_index = record_count

        for index in range(
            record_count - 1,
            -1,
            -1
        ):
            block = detailed_blocks[index]

            separator_chars = (
                2
                if selected_recent_reversed
                else 0
            )

            if (
                used_chars
                + separator_chars
                + len(block)
                <= detailed_budget
            ):
                selected_recent_reversed.append(block)

                used_chars += (
                    separator_chars
                    + len(block)
                )

                first_recent_index = index

            else:
                break

        if not selected_recent_reversed:
            latest_block = detailed_blocks[-1]

            latest_preview, _ = self.truncate_text_with_budget(
                text=latest_block,
                max_chars=detailed_budget,
                marker_label="最近执行详情"
            )

            selected_recent_reversed.append(
                latest_preview
            )

            first_recent_index = record_count - 1

        recent_blocks = list(
            reversed(selected_recent_reversed)
        )

        recent_text = "\n\n".join(recent_blocks)

        recent_section = (
            f"{recent_heading}\n"
            f"{recent_text}"
        )

        fixed_sections = [
            compression_header,
            recent_section,
        ]

        fixed_text = "\n\n".join(
            fixed_sections
        )

        old_summary_text = "\n".join(
            compact_blocks[:first_recent_index]
        )

        if not old_summary_text:
            final_text, _ = self.truncate_text_with_budget(
                text=fixed_text,
                max_chars=budget,
                marker_label="执行历史"
            )

            return final_text

        old_prefix = (
            f"{old_heading}\n"
        )

        available_old_chars = (
            budget
            - len(fixed_text)
            - len("\n\n")
            - len(old_prefix)
        )

        if available_old_chars <= 0:
            final_text, _ = self.truncate_text_with_budget(
                text=fixed_text,
                max_chars=budget,
                marker_label="执行历史"
            )

            return final_text

        old_preview, _ = self.truncate_text_with_budget(
            text=old_summary_text,
            max_chars=available_old_chars,
            marker_label="较早记录摘要"
        )

        candidate = "\n\n".join(
            [
                compression_header,
                (
                    f"{old_heading}\n"
                    f"{old_preview}"
                ),
                recent_section,
            ]
        )

        final_text, _ = self.truncate_text_with_budget(
            text=candidate,
            max_chars=budget,
            marker_label="执行历史"
        )

        return final_text

    def build_execution_history(
            self,
            state: AgentState
    ) -> str:
        """
        灏嗗伐鍏锋墽琛岃褰曟暣鐞嗘垚鎻愪緵缁欎笅涓€杞?LLM 鐨勪笂涓嬫枃銆?

        瑙勫垯锛?
        1. 鍗曟潯璁板綍鍐呴儴鏈夊弬鏁般€佺粨鏋溿€侀敊璇埅鏂紱
        2. 鏁存鎵ц鍘嗗彶鏈夊叏灞€瀛楃棰勭畻锛?
        3. 瓒呭嚭棰勭畻鏃讹細
           - 杈冩棭璁板綍淇濈暀鎽樿锛?
           - 鏈€杩戣褰曞敖閲忎繚鐣欒缁嗛瑙堬紱
           - 鍘熷 ToolResult 瀹屾暣淇濈暀鍦?AgentState 涓€?
        """
        if not state.tool_executions:
            return "暂无工具执行记录。"

        detailed_blocks = [
            self.build_detailed_execution_history_block(
                execution
            )
            for execution in state.tool_executions
        ]

        full_history = "\n\n".join(
            detailed_blocks
        )

        if (
            len(full_history)
            <= self.max_execution_history_context_chars
        ):
            return full_history

        compact_blocks = [
            self.build_compact_execution_history_block(
                execution
            )
            for execution in state.tool_executions
        ]

        return self.build_compressed_execution_history(
            detailed_blocks=detailed_blocks,
            compact_blocks=compact_blocks
        )

    def handle_failed_tool_execution(
            self,
            state: AgentState,
            current_plan_step: PlanStep,
            execution: ToolExecutionRecord
    ) -> bool:
        """
        澶勭悊宸茬粡缁撴潫浣嗙粨鏋滃け璐ョ殑宸ュ叿鎵ц銆?

        杩斿洖鍊硷細
        - True锛氬厑璁哥户缁笅涓€杞?LLM 鍐崇瓥锛?
        - False锛氬綋鍓?Agent Run 蹇呴』缁堟銆?
        """
        result = execution.result

        if result is None:
            raise RuntimeError(
                "失败的工具执行记录缺少 ToolResult。"
            )

        error_message = result.error or "工具执行失败，但未返回错误信息。"

        if result.retryable:
            state.steps.append(
                "工具调用失败，但允许模型修正参数后继续尝试："
                f"{execution.tool_call.tool_name}。"
                f"错误类型：{result.error_type}。"
                f"原因：{error_message}"
            )

            return True

        current_plan_step.status = "blocked"

        state.steps.append(
            "工具调用失败且不可恢复，已阻止当前计划步骤："
            f"{execution.tool_call.tool_name}。"
            f"错误类型：{result.error_type}。"
            f"原因：{error_message}"
        )

        state.termination_reason = (
            "工具执行失败且不可恢复："
            f"{execution.tool_call.tool_name}。"
        )

        return False

    def llm_select_next_action(
        self,
        task: str,
        state: AgentState,
        current_plan_step: PlanStep
    ) -> ToolDecision | None:
        """
        Ask the LLM to choose the next action for the current plan step.
        """
        tools_prompt = self.build_tools_prompt()
        execution_history = self.build_execution_history(state)
        plan_summary = self.build_plan_summary(state)

        valid_tool_names = sorted(self.get_valid_tool_names())
        valid_tool_names_text = ", ".join(valid_tool_names)
        recovery_rules = """
Recovery rule:
- If execution history contains error_type=interrupted_execution
  and retryable=True, the previous call was interrupted before a
  reliable result was persisted.
- That interrupted call came from a read-only idempotent tool.
- You may retry the same tool arguments if the current step still
  needs that result and the tool budget allows it.
- Do not treat interrupted_execution as a successful tool result.
- For ordinary execution_error retryable failures, do not repeat
  the exact same tool name and arguments.
""".strip()

        prompt = f"""
你是一个多步骤 AI Agent 的执行决策器。

请根据当前计划、工具历史和恢复规则，决定下一步动作。

当前允许使用的工具名称：
{valid_tool_names_text}

可用工具说明：

{tools_prompt}

用户任务：
{task}

当前计划摘要：
{plan_summary}

当前正在执行的计划步骤：
步骤编号：{current_plan_step.step_id}
步骤目标：{current_plan_step.goal}
成功标准：{current_plan_step.success_criteria}

已有工具执行历史：
{execution_history}

恢复规则：
{recovery_rules}

要求：
1. 只能选择 tool、complete_step 或 finish。
2. 当前步骤仍然需要工具结果时，选择 action 为 tool。
3. 当前步骤的成功标准已经满足时，选择 complete_step。
4. 不要把失败的工具结果当作成功结果使用。
5. finish 只能在整个任务可以结束时使用。
6. 如果所有计划步骤都完成了，应选择 finish，而不是 complete_step。
7. 当 action 为 tool 时，tool_name 必须是允许列表中的工具名。
8. 不要编造工具。
9. 传给 arguments 的字段必须符合工具 Schema。
10. 不要重复完全相同且已经成功的工具调用。
11. 对于 validation_error，不要重复同样的错误参数。
12. 对于普通 execution_error，不要重复同样的工具名和参数。
13. 当 action 为 complete_step 或 finish 时，tool_name 必须为 null，arguments 必须为 {{}}。
14. 处理失败记录时：
    - 如果 retryable=True，可以在仍需要该结果且预算允许时重试。
    - 如果 retryable=False，必须停止重试相同工具调用。
    - 如果失败导致当前步骤无法完成，应选择 finish。
15. 如果发现当前快照状态异常或历史不一致，请选择 finish 并说明原因。
16. reason 要说明为什么选择这个动作。
17. 只返回 JSON，不要 Markdown，不要代码块。

返回格式：
{{
  "action": "tool | complete_step | finish",
  "tool_name": "工具名，或 null",
  "arguments": {{}},
  "reason": "选择该动作的原因"
}}
"""

        llm_result = self.llm_client.chat_json(prompt)

        if not llm_result.success:
            print("LLM 下一步决策失败：", llm_result.error)
            print("模型原始输出：", llm_result.text)
            return None

        try:
            decision = ToolDecision(**llm_result.data)

        except ValidationError as e:
            print("ToolDecision 结构校验失败：")
            print(e)
            print("模型解析后的数据：", llm_result.data)
            return None

        if decision.action == "tool":
            if decision.tool_name is None:
                print("LLM 选择 tool，但没有提供 tool_name。")
                return None

            if not self.is_valid_tool_name(decision.tool_name):
                print(
                    "LLM 选择了未注册工具："
                    f"{decision.tool_name}；"
                    f"允许的工具为：{valid_tool_names_text}"
                )
                return None

        return decision
    def generate_final_answer(
            self,
            task: str,
            state: AgentState
    ) -> FinalAnswerResult:
        """
        Generate a user-facing final answer from the run state.
        """
        plan_summary = self.build_plan_summary(state)
        execution_history = self.build_execution_history(state)
        termination_reason = state.termination_reason or "任务已结束。"

        prompt = f"""
你是一个 AI Agent 的最终回答生成器。

用户任务：
{task}

任务计划状态：
{plan_summary}

工具执行历史：
{execution_history}

终止原因：
{termination_reason}

请基于以上信息，给用户一个简洁、真实、可追溯的最终回答。

要求：
1. 只总结已经完成或已经确认的信息，不要编造工具没有得到的结果。
2. 如果任务成功完成，请直接说明结果。
3. 如果任务 failed 或 blocked，请说明失败或阻塞原因。
4. 语言要自然、简洁。
5. 不要暴露 Agent 内部调试细节，但可以说明关键工具执行结果。
6. 不要返回 Python 对象、JSON 或 Markdown 代码块。
7. 如果工具输出被截断，请提醒用户当前回答基于可见预览。
8. 直接输出最终回答文本。
"""

        llm_result = self.llm_client.chat(prompt)

        if llm_result.success and llm_result.text is not None:
            return FinalAnswerResult(
                success=True,
                answer=llm_result.text
            )

        fallback_answer = (
            "任务执行已经结束，但最终回答生成阶段出现问题。"
            "请查看当前 Agent Run 的执行记录与事件时间线。"
        )

        return FinalAnswerResult(
            success=False,
            answer=fallback_answer,
            error=(
                llm_result.error
                or "LLM 未返回有效的最终回答文本。"
            )
        )
