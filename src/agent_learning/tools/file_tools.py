from pathlib import Path
from typing import Any

from agent_learning.config import (
    AGENT_WORKSPACE_DIR,
    ALLOWED_TEXT_FILE_SUFFIXES,
    MAX_READ_TEXT_FILE_BYTES,
)
from agent_learning.schemas.agent_schema import (
    ReadTextFileArgs,
    ToolResult,
)
from agent_learning.tools.base import BaseTool


class ReadTextFileTool(BaseTool):
    """
    安全读取 Agent 工作区内的 UTF-8 文本文件。

    安全边界：
    1. 仅允许读取 AGENT_WORKSPACE_DIR 内的文件；
    2. 不允许绝对路径；
    3. 不允许通过 ../ 跳出工作区；
    4. 只允许白名单中的文本扩展名；
    5. 限制最大文件字节数；
    6. 只读取 UTF-8 编码文本。
    """

    name = "read_text_file"

    description = (
        "读取 Agent 工作区内的 UTF-8 文本文件。"
        "仅支持相对路径，例如 demo.txt、notes/todo.md。"
        "只能读取工作区内扩展名受允许的文本文件。"
    )

    args_schema = ReadTextFileArgs
    side_effect_level = "read_only"
    is_idempotent = True

    def get_workspace_root(self) -> Path:
        """
        返回规范化后的工作区根目录。
        """
        return AGENT_WORKSPACE_DIR.resolve()

    def resolve_workspace_file(
        self,
        relative_path: str
    ) -> Path:
        """
        将相对路径解析为最终文件路径，并确保路径没有逃离工作区。

        例如：
        workspace = E:\\project\\workspace

        demo.txt
        → E:\\project\\workspace\\demo.txt

        ../secret.txt
        → E:\\project\\secret.txt
        → 不在 workspace 中
        → 抛出 PermissionError
        """
        workspace_root = self.get_workspace_root()

        target_path = (
            workspace_root / relative_path
        ).resolve()

        try:
            target_path.relative_to(workspace_root)

        except ValueError as error:
            raise PermissionError(
                "目标路径不在 Agent 工作区内。"
            ) from error

        return target_path

    def run(
        self,
        **kwargs: Any
    ) -> ToolResult:
        relative_path: str = kwargs["relative_path"]

        workspace_root = self.get_workspace_root()

        try:
            target_path = self.resolve_workspace_file(
                relative_path
            )

        except PermissionError as error:
            return ToolResult(
                success=False,
                error=f"文件访问被拒绝：{error}",
                error_type="execution_error",
                retryable=False
            )

        suffix = target_path.suffix.lower()

        if suffix not in ALLOWED_TEXT_FILE_SUFFIXES:
            allowed_suffixes = ", ".join(
                sorted(ALLOWED_TEXT_FILE_SUFFIXES)
            )

            return ToolResult(
                success=False,
                error=(
                    f"不允许读取扩展名为 {suffix or '无扩展名'} 的文件。"
                    f"当前允许的扩展名为：{allowed_suffixes}"
                ),
                error_type="execution_error",
                retryable=False
            )

        if not target_path.exists():
            return ToolResult(
                success=False,
                error=(
                    f"工作区中不存在文件：{relative_path}"
                ),
                error_type="execution_error",
                retryable=True
            )

        if not target_path.is_file():
            return ToolResult(
                success=False,
                error=(
                    f"目标路径不是普通文件：{relative_path}"
                ),
                error_type="execution_error",
                retryable=False
            )

        try:
            file_size = target_path.stat().st_size

        except OSError as error:
            return ToolResult(
                success=False,
                error=(
                    f"无法获取文件大小："
                    f"{type(error).__name__}: {str(error)}"
                ),
                error_type="execution_error",
                retryable=False
            )

        if file_size > MAX_READ_TEXT_FILE_BYTES:
            return ToolResult(
                success=False,
                error=(
                    f"文件过大：{file_size} bytes。"
                    f"当前最大允许读取 "
                    f"{MAX_READ_TEXT_FILE_BYTES} bytes。"
                ),
                error_type="execution_error",
                retryable=False
            )

        try:
            content = target_path.read_text(
                encoding="utf-8"
            )

        except UnicodeDecodeError:
            return ToolResult(
                success=False,
                error=(
                    "文件不是可读取的 UTF-8 文本文件。"
                ),
                error_type="execution_error",
                retryable=False
            )

        except OSError as error:
            return ToolResult(
                success=False,
                error=(
                    f"读取文件失败："
                    f"{type(error).__name__}: {str(error)}"
                ),
                error_type="execution_error",
                retryable=False
            )

        safe_relative_path = target_path.relative_to(
            workspace_root
        ).as_posix()

        return ToolResult(
            success=True,
            result={
                "relative_path": safe_relative_path,
                "content": content,
                "char_count": len(content),
                "byte_count": file_size,
            }
        )
