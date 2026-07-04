from pathlib import Path

import pytest

import agent_learning.tools.file_tools as file_tools_module

from agent_learning.tools.file_tools import (
    ReadTextFileTool,
)


@pytest.fixture
def workspace_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """
    为每条测试提供独立临时工作区。

    tmp_path 是 pytest 内置 fixture，
    每条测试都会拿到不同的临时目录。

    同时 monkeypatch 文件工具模块中的工作区配置，
    避免测试读取真实项目的 workspace。
    """
    monkeypatch.setattr(
        file_tools_module,
        "AGENT_WORKSPACE_DIR",
        tmp_path
    )

    monkeypatch.setattr(
        file_tools_module,
        "MAX_READ_TEXT_FILE_BYTES",
        100
    )

    return tmp_path


def test_read_text_file_reads_allowed_utf8_file(
    workspace_dir: Path
) -> None:
    """
    工作区内允许的 UTF-8 文本文件应能正确读取。
    """
    test_file = workspace_dir / "demo.txt"

    test_file.write_text(
        "hello agent",
        encoding="utf-8"
    )

    tool = ReadTextFileTool()

    result = tool.execute(
        {
            "relative_path": "  demo.txt  "
        }
    )

    assert result.success is True
    assert result.error is None
    assert result.error_type is None

    assert result.result == {
        "relative_path": "demo.txt",
        "content": "hello agent",
        "char_count": 11,
        "byte_count": 11,
    }


def test_read_text_file_rejects_absolute_path(
    workspace_dir: Path
) -> None:
    """
    绝对路径应在 args_schema 阶段被拒绝。
    """
    test_file = workspace_dir / "demo.txt"

    test_file.write_text(
        "hello agent",
        encoding="utf-8"
    )

    tool = ReadTextFileTool()

    result = tool.execute(
        {
            "relative_path": str(
                test_file.resolve()
            )
        }
    )

    assert result.success is False
    assert result.error_type == "validation_error"
    assert result.retryable is True

    assert result.error is not None
    assert "绝对路径" in result.error


def test_read_text_file_blocks_path_traversal(
    workspace_dir: Path
) -> None:
    """
    ../ 路径穿越不能逃离 Agent 工作区。
    """
    outside_file = workspace_dir.parent / "outside.txt"

    outside_file.write_text(
        "this file is outside workspace",
        encoding="utf-8"
    )

    tool = ReadTextFileTool()

    result = tool.execute(
        {
            "relative_path": "../outside.txt"
        }
    )

    assert result.success is False
    assert result.error_type == "execution_error"
    assert result.retryable is False

    assert result.error is not None
    assert "工作区" in result.error


def test_read_text_file_returns_retryable_error_for_missing_file(
    workspace_dir: Path
) -> None:
    """
    文件不存在时，工具应返回可恢复错误，
    允许 Agent 在下一轮尝试修正路径。
    """
    tool = ReadTextFileTool()

    result = tool.execute(
        {
            "relative_path": "missing.txt"
        }
    )

    assert result.success is False
    assert result.error_type == "execution_error"
    assert result.retryable is True

    assert result.error is not None
    assert "不存在文件" in result.error


def test_read_text_file_rejects_unsupported_file_suffix(
    workspace_dir: Path
) -> None:
    """
    不在白名单内的文件扩展名应被拒绝。
    """
    test_file = workspace_dir / "secret.env"

    test_file.write_text(
        "API_KEY=not-a-real-key",
        encoding="utf-8"
    )

    tool = ReadTextFileTool()

    result = tool.execute(
        {
            "relative_path": "secret.env"
        }
    )

    assert result.success is False
    assert result.error_type == "execution_error"
    assert result.retryable is False

    assert result.error is not None
    assert "不允许读取扩展名" in result.error


def test_read_text_file_rejects_too_large_file(
    workspace_dir: Path
) -> None:
    """
    文件超过 MAX_READ_TEXT_FILE_BYTES 时应被拒绝。
    """
    test_file = workspace_dir / "large.txt"

    test_file.write_text(
        "a" * 101,
        encoding="utf-8"
    )

    tool = ReadTextFileTool()

    result = tool.execute(
        {
            "relative_path": "large.txt"
        }
    )

    assert result.success is False
    assert result.error_type == "execution_error"
    assert result.retryable is False

    assert result.error is not None
    assert "文件过大" in result.error