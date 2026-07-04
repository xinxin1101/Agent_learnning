import json
import os
import re
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from pydantic import ValidationError

from agent_learning.config import AGENT_RUNS_DIR
from agent_learning.schemas.agent_schema import (
    AgentEvent,
    AgentState,
    ApprovalQueueItem,
    ApprovalStatus,
    ToolApprovalRequest,
)


STATE_SNAPSHOT_VERSION = 1

SAFE_RUN_ID_PATTERN = re.compile(
    r"^[A-Za-z0-9_-]{1,128}$"
)

_GLOBAL_RUN_LOCKS: dict[
    tuple[str, str],
    threading.RLock,
] = {}

_GLOBAL_RUN_LOCKS_GUARD = threading.Lock()


class StateRevisionConflictError(RuntimeError):
    """
    Raised when a caller tries to save or resolve a stale AgentState.
    """


class RunStateStore:
    """
    Local JSON snapshot storage for AgentState.

    This store protects writes within one Python process by combining:
    - a per-run reentrant lock;
    - state_revision optimistic locking;
    - temp-file writes followed by atomic replace.
    """

    def __init__(
        self,
        root_dir: Path | None = None
    ) -> None:
        self.root_dir = (
            root_dir or AGENT_RUNS_DIR
        ).expanduser().resolve()

    def ensure_root_dir(self) -> None:
        self.root_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def validate_run_id(
        self,
        run_id: str
    ) -> None:
        if not isinstance(run_id, str):
            raise ValueError(
                "run_id 必须是字符串。"
            )

        if not SAFE_RUN_ID_PATTERN.fullmatch(run_id):
            raise ValueError(
                "run_id 格式不合法，只允许字母、数字、"
                "下划线和连字符，长度最大 128。"
            )

    def get_run_path(
        self,
        run_id: str
    ) -> Path:
        self.validate_run_id(run_id)

        return self.root_dir / f"{run_id}.json"

    def _get_run_lock(
        self,
        run_id: str
    ) -> threading.RLock:
        self.validate_run_id(run_id)

        lock_key = (
            str(self.root_dir),
            run_id,
        )

        with _GLOBAL_RUN_LOCKS_GUARD:
            lock = _GLOBAL_RUN_LOCKS.get(lock_key)

            if lock is None:
                lock = threading.RLock()
                _GLOBAL_RUN_LOCKS[lock_key] = lock

            return lock

    @contextmanager
    def lock_run(
        self,
        run_id: str
    ) -> Iterator[None]:
        lock = self._get_run_lock(run_id)

        lock.acquire()

        try:
            yield

        finally:
            lock.release()

    def _read_snapshot_payload(
        self,
        run_id: str
    ) -> dict:
        target_path = self.get_run_path(run_id)

        if not target_path.exists():
            raise FileNotFoundError(
                f"找不到 Agent 任务快照：{target_path}"
            )

        try:
            raw_text = target_path.read_text(
                encoding="utf-8"
            )

            payload = json.loads(raw_text)

        except json.JSONDecodeError as error:
            raise ValueError(
                "Agent 任务快照 JSON 格式损坏："
                f"{target_path}"
            ) from error

        except OSError as error:
            raise OSError(
                "读取 Agent 任务快照失败："
                f"{type(error).__name__}: {str(error)}"
            ) from error

        if not isinstance(payload, dict):
            raise ValueError(
                "Agent 快照最外层必须是 JSON 对象。"
            )

        snapshot_version = payload.get(
            "snapshot_version"
        )

        if snapshot_version != STATE_SNAPSHOT_VERSION:
            raise ValueError(
                "当前程序不支持该 Agent 快照版本："
                f"{snapshot_version}"
            )

        state_payload = payload.get("state")

        if not isinstance(state_payload, dict):
            raise ValueError(
                "Agent 快照缺少有效的 state 对象。"
            )

        return payload

    def load_snapshot(
        self,
        run_id: str
    ) -> AgentState:
        payload = self._read_snapshot_payload(
            run_id
        )

        state_payload = payload["state"]

        try:
            state = AgentState.model_validate(
                state_payload
            )

        except ValidationError as error:
            raise ValueError(
                "Agent 任务快照不符合当前 AgentState 结构。"
            ) from error

        if state.run_id != run_id:
            raise ValueError(
                "快照文件名与内部 run_id 不一致。"
            )

        return state

    def assert_expected_revision(
        self,
        state: AgentState,
        expected_revision: int | None,
    ) -> None:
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

    def save_snapshot(
        self,
        state: AgentState,
        *,
        expected_revision: int | None = None,
    ) -> Path:
        self.ensure_root_dir()
        self.validate_run_id(state.run_id)

        if expected_revision is None:
            expected_revision = state.state_revision

        if expected_revision != state.state_revision:
            raise StateRevisionConflictError(
                "内存状态版本与 expected_revision 不一致。"
                f"state_revision={state.state_revision}，"
                f"expected_revision={expected_revision}。"
            )

        target_path = self.get_run_path(
            state.run_id
        )

        with self.lock_run(state.run_id):
            if target_path.exists():
                persisted_state = self.load_snapshot(
                    state.run_id
                )

                current_revision = (
                    persisted_state.state_revision
                )

            else:
                current_revision = 0

            if current_revision != expected_revision:
                raise StateRevisionConflictError(
                    "Agent Run 已被其他请求更新。"
                    f"期望版本 {expected_revision}，"
                    f"当前版本 {current_revision}。"
                    "拒绝覆盖新状态。"
                )

            next_revision = current_revision + 1

            state_payload = state.model_dump(
                mode="json"
            )

            state_payload["state_revision"] = (
                next_revision
            )

            payload = {
                "snapshot_version": STATE_SNAPSHOT_VERSION,
                "state": state_payload,
            }

            temp_path = self.root_dir / (
                f".{state.run_id}.{uuid4().hex}.tmp"
            )

            try:
                with temp_path.open(
                    "w",
                    encoding="utf-8"
                ) as file:
                    json.dump(
                        payload,
                        file,
                        ensure_ascii=False,
                        indent=2
                    )

                    file.flush()
                    os.fsync(file.fileno())

                temp_path.replace(target_path)

            finally:
                if temp_path.exists():
                    temp_path.unlink(
                        missing_ok=True
                    )

            state.state_revision = next_revision

            return target_path

    def list_run_ids(self) -> list[str]:
        if not self.root_dir.exists():
            return []

        snapshot_paths = sorted(
            self.root_dir.glob("*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True
        )

        return [
            path.stem
            for path in snapshot_paths
        ]

    def run_exists(
        self,
        run_id: str,
    ) -> bool:
        """
        判断指定 Run 快照是否存在。
        """
        return self.get_run_path(run_id).exists()

    def list_events(
        self,
        run_id: str,
        *,
        after_sequence: int | None = None,
        limit: int = 100,
    ) -> list[AgentEvent]:
        """
        JSON Store 的兼容事件查询实现。

        当前仍然从完整快照中读取事件；PostgreSQL Store
        会直接查询 agent_run_events 表。
        """
        if limit < 1 or limit > 500:
            raise ValueError(
                "limit 必须在 1 到 500 之间。"
            )

        state = self.load_snapshot(run_id)

        events = state.events

        if after_sequence is not None:
            events = [
                event
                for event in events
                if event.sequence > after_sequence
            ]

        return events[:limit]

    def list_approvals(
        self,
        run_id: str,
        *,
        approval_status: ApprovalStatus | None = None,
        limit: int = 100,
    ) -> list[ToolApprovalRequest]:
        """
        JSON Store 的兼容审批查询实现。

        当前仍然从完整 AgentState 快照中读取审批记录。
        """
        if limit < 1 or limit > 500:
            raise ValueError(
                "limit 必须在 1 到 500 之间。"
            )

        state = self.load_snapshot(run_id)

        approvals = state.tool_approvals

        if approval_status is not None:
            approvals = [
                approval
                for approval in approvals
                if approval.status == approval_status
            ]

        approvals = sorted(
            approvals,
            key=lambda approval: (
                approval.requested_at,
                approval.approval_id,
            ),
        )

        return approvals[:limit]

    def list_approval_queue(
        self,
        *,
        approval_status: ApprovalStatus = "pending",
        after_requested_at: datetime | None = None,
        after_approval_id: str | None = None,
        limit: int = 50,
    ) -> list[ApprovalQueueItem]:
        """
        扫描本地 JSON 快照，生成全局审批队列。

        JSON Store 主要用于本地学习和测试；PostgreSQL Store 会走索引查询。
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

        items: list[ApprovalQueueItem] = []

        for run_id in self.list_run_ids():
            state = self.load_snapshot(run_id)

            for approval in state.tool_approvals:
                if approval.status != approval_status:
                    continue

                items.append(
                    ApprovalQueueItem(
                        run_id=state.run_id,
                        requester_user_id=(
                            state.task_request.user_id
                        ),
                        approval=approval,
                    )
                )

        items = sorted(
            items,
            key=lambda item: (
                item.approval.requested_at,
                item.approval.approval_id,
            ),
        )

        if after_requested_at is not None:
            assert after_approval_id is not None

            items = [
                item
                for item in items
                if (
                    item.approval.requested_at,
                    item.approval.approval_id,
                )
                > (
                    after_requested_at,
                    after_approval_id,
                )
            ]

        return items[:limit]


def save_task_log(
    state: AgentState
) -> Path:
    store = RunStateStore()

    return store.save_snapshot(state)
