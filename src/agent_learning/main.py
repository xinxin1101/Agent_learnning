import argparse
from pathlib import Path

from agent_learning.agent_runtime import SimpleAgent
from agent_learning.schemas.agent_schema import (
    AgentState,
    PlanStep,
    TaskPlan,
    TaskRequest,
    ToolCall,
    ToolExecutionRecord,
    ToolResult,
)
from agent_learning.storage import RunStateStore


def print_state_summary(
    state: AgentState,
    snapshot_path: Path | None = None
) -> None:
    """
    打印适合命令行查看的 AgentState 摘要。
    """
    print(f"Run ID: {state.run_id}")
    print(f"Run Status: {state.run_status}")
    print(f"Run Status Reason: {state.run_status_reason}")
    print(f"Checkpoint: {state.last_checkpoint_reason}")
    print(f"Created At: {state.created_at}")
    print(f"Updated At: {state.updated_at}")
    print(f"Termination Reason: {state.termination_reason}")

    if snapshot_path is not None:
        print(f"Snapshot Path: {snapshot_path}")

    if state.plan is not None:
        print("\nPlan:")
        for step in state.plan.steps:
            print(
                f"  - step {step.step_id}: "
                f"{step.status} | {step.goal}"
            )

    print("\nTool Executions:")
    if not state.tool_executions:
        print("  - none")
    else:
        for execution in state.tool_executions:
            print(
                f"  - {execution.execution_id}: "
                f"{execution.status} | "
                f"{execution.tool_call.tool_name}"
            )

    print("\nTool Approvals:")
    if not state.tool_approvals:
        print("  - none")
    else:
        for approval in state.tool_approvals:
            print(
                f"  - {approval.approval_id}: "
                f"{approval.status} | "
                f"{approval.tool_call.tool_name} | "
                f"{approval.side_effect_level}"
            )

    print("\nFinal Answer:")
    print(state.final_answer)


def create_demo_snapshot(
    store: RunStateStore
) -> AgentState:
    """
    创建一个不调用 LLM 的演示快照。

    这个入口专门用来验证长期存储：
    - AgentState 可以写入 agent_runs；
    - 重新加载后嵌套的 plan/tool execution 仍然完整；
    - run_id 可以用于后续 --show-run-id 查看。
    """
    running_execution = ToolExecutionRecord(
        tool_call=ToolCall(
            tool_name="count_words",
            arguments={
                "text": "Agent state can survive process restart."
            }
        ),
        plan_step_id=1
    )

    finished_execution = running_execution.mark_finished(
        ToolResult(
            success=True,
            result={
                "word_count": 6,
                "words": [
                    "Agent",
                    "state",
                    "can",
                    "survive",
                    "process",
                    "restart.",
                ],
            }
        )
    )

    state = AgentState(
        task_request=TaskRequest(
            user_id="demo_user",
            task="演示 AgentState JSON 快照持久化。",
            priority="medium"
        ),
        run_status="completed",
        plan=TaskPlan(
            steps=[
                PlanStep(
                    step_id=1,
                    goal="统计一段演示文本的单词数。",
                    success_criteria="得到 word_count。",
                    status="completed"
                )
            ]
        ),
        current_plan_step_index=1,
        tool_executions=[
            finished_execution
        ],
        termination_reason="演示快照已完成。",
        final_answer="演示快照保存成功，重新加载后状态保持完整。",
        final_answer_success=True,
    )

    state.steps.append(
        "创建了一个用于测试持久化的演示 AgentState。"
    )

    state.mark_checkpoint(
        "demo_snapshot_created"
    )

    store.save_snapshot(state)

    return state


def list_runs(
    store: RunStateStore
) -> None:
    """
    列出本地已保存的 run_id。
    """
    run_ids = store.list_run_ids()

    print(f"Snapshot Directory: {store.root_dir}")

    if not run_ids:
        print("No saved runs.")
        return

    print("Saved Runs:")
    for run_id in run_ids:
        print(f"  - {run_id}")


def run_real_agent(
    args: argparse.Namespace,
    store: RunStateStore
) -> AgentState:
    """
    创建一次真实 Agent 运行，会调用 LLM。
    """
    agent = SimpleAgent(
        max_tool_steps=args.max_tool_steps,
        max_decision_rounds=args.max_decision_rounds,
        state_store=store
    )

    request = TaskRequest(
        user_id=args.user_id,
        task=args.task,
        priority=args.priority
    )

    return agent.run(request)


def resume_agent(
    args: argparse.Namespace,
    store: RunStateStore
) -> AgentState:
    """
    从已有快照恢复 Agent 运行。
    """
    agent = SimpleAgent(
        max_tool_steps=args.max_tool_steps,
        max_decision_rounds=args.max_decision_rounds,
        state_store=store
    )

    return agent.resume(
        args.resume_run_id
    )


def approve_agent_tool(
    args: argparse.Namespace,
    store: RunStateStore
) -> AgentState:
    agent = SimpleAgent(
        max_tool_steps=args.max_tool_steps,
        max_decision_rounds=args.max_decision_rounds,
        state_store=store
    )

    return agent.approve_tool_approval(
        run_id=args.approve_run_id,
        approval_id=args.approval_id,
        resolved_by_user_id="cli_user",
        note=args.approval_note
    )


def reject_agent_tool(
    args: argparse.Namespace,
    store: RunStateStore
) -> AgentState:
    agent = SimpleAgent(
        max_tool_steps=args.max_tool_steps,
        max_decision_rounds=args.max_decision_rounds,
        state_store=store
    )

    return agent.reject_tool_approval(
        run_id=args.reject_run_id,
        approval_id=args.approval_id,
        resolved_by_user_id="cli_user",
        note=args.approval_note
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Agent Learning 持久化与恢复演示入口。"
    )

    parser.add_argument(
        "--demo-storage",
        action="store_true",
        help="不调用 LLM，创建并重新加载一个演示快照。"
    )

    parser.add_argument(
        "--list-runs",
        action="store_true",
        help="列出 agent_runs 中已有的 run_id。"
    )

    parser.add_argument(
        "--show-run-id",
        type=str,
        default=None,
        help="加载并展示指定 run_id 的快照摘要。"
    )

    parser.add_argument(
        "--resume-run-id",
        type=str,
        default=None,
        help="从指定 run_id 的快照恢复 Agent 任务。"
    )

    parser.add_argument(
        "--approve-run-id",
        type=str,
        default=None,
        help="Approve a pending high-risk tool call for a run."
    )

    parser.add_argument(
        "--reject-run-id",
        type=str,
        default=None,
        help="Reject a pending high-risk tool call for a run."
    )

    parser.add_argument(
        "--approval-id",
        type=str,
        default=None,
        help="Approval request id to approve or reject."
    )

    parser.add_argument(
        "--approval-note",
        type=str,
        default=None,
        help="Optional note for approval or rejection."
    )

    parser.add_argument(
        "--task",
        type=str,
        default="读取工作区中的 demo.txt，并简要说明文件内容。",
        help="新建真实 Agent 任务时使用的任务文本。"
    )

    parser.add_argument(
        "--user-id",
        type=str,
        default="user_001",
        help="新建真实 Agent 任务时使用的 user_id。"
    )

    parser.add_argument(
        "--priority",
        choices=["low", "medium", "high"],
        default="medium",
        help="新建真实 Agent 任务时使用的优先级。"
    )

    parser.add_argument(
        "--max-tool-steps",
        type=int,
        default=3,
        help="Agent 最大工具调用次数。"
    )

    parser.add_argument(
        "--max-decision-rounds",
        type=int,
        default=8,
        help="Agent 最大决策轮数。"
    )

    args = parser.parse_args()

    store = RunStateStore()

    if args.list_runs:
        list_runs(store)
        return

    if args.show_run_id:
        state = store.load_snapshot(
            args.show_run_id
        )

        print_state_summary(
            state,
            snapshot_path=store.get_run_path(state.run_id)
        )
        return

    if args.demo_storage:
        created_state = create_demo_snapshot(store)
        loaded_state = store.load_snapshot(
            created_state.run_id
        )

        print("Demo snapshot saved and loaded successfully.\n")
        print_state_summary(
            loaded_state,
            snapshot_path=store.get_run_path(loaded_state.run_id)
        )
        return

    if args.approve_run_id:
        if not args.approval_id:
            parser.error(
                "--approve-run-id requires --approval-id."
            )

        final_state = approve_agent_tool(
            args=args,
            store=store
        )

    elif args.reject_run_id:
        if not args.approval_id:
            parser.error(
                "--reject-run-id requires --approval-id."
            )

        final_state = reject_agent_tool(
            args=args,
            store=store
        )

    elif args.resume_run_id:
        final_state = resume_agent(
            args=args,
            store=store
        )
    else:
        final_state = run_real_agent(
            args=args,
            store=store
        )

    print_state_summary(
        final_state,
        snapshot_path=store.get_run_path(final_state.run_id)
    )


if __name__ == "__main__":
    main()
