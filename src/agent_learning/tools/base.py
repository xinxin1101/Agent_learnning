import json
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ValidationError

from agent_learning.schemas.agent_schema import (
    ToolResult,
    ToolSideEffectLevel,
)


class BaseTool(ABC):
    """
    所有工具的基类。

    每个工具都应该有：
    1. name：工具名称
    2. description：工具说明
    3. args_schema：工具参数模型
    4. execute()：统一执行入口，负责参数校验和异常保护
    5. run()：真正执行工具逻辑
    """

    name: str
    description: str
    args_schema: type[BaseModel]

    side_effect_level: ToolSideEffectLevel = "side_effecting"
    is_idempotent: bool = False

    def can_resume_after_interruption(self) -> bool:
        """
        Only read-only and idempotent tools are allowed to continue
        Agent recovery after a process interruption.
        """
        return (
            self.side_effect_level == "read_only"
            and self.is_idempotent
        )

    def get_safety_description(self) -> str:
        """
        Return concise safety metadata for prompts, logs and tests.
        """
        return (
            f"side_effect_level={self.side_effect_level}; "
            f"is_idempotent={self.is_idempotent}; "
            "can_resume_after_interruption="
            f"{self.can_resume_after_interruption()}"
        )

    def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """
        工具统一执行入口。

        流程：
        1. 用 args_schema 校验并清洗参数
        2. 参数失败：返回 validation_error
        3. 调用 run()
        4. run() 异常：返回 execution_error
        5. 成功：返回正常 ToolResult
        """

        try:
            validated_args = self.args_schema(**arguments)

        except ValidationError as e:
            return ToolResult(
                success=False,
                error=f"工具参数校验失败：{e}",
                error_type="validation_error",
                retryable=True
            )

        try:
            result = self.run(**validated_args.model_dump())

        except Exception as e:
            return ToolResult(
                success=False,
                error=(
                    f"工具执行异常："
                    f"{type(e).__name__}: {str(e)}"
                ),
                error_type="execution_error",
                retryable=False
            )

        # 某个具体工具可能主动返回 success=False。
        # 如果它没有标记错误类型，当前先统一归类为 execution_error。
        if not result.success and result.error_type is None:
            return result.model_copy(
                update={
                    "error_type": "execution_error",
                    "retryable": False
                }
            )

        return result

    def get_tool_schema(self) -> dict:
        """
        生成工具的结构化说明。
        """
        return {
            "name": self.name,
            "description": (
                f"{self.description}\n"
                f"Safety metadata: {self.get_safety_description()}"
            ),
            "parameters": self.args_schema.model_json_schema()
        }

    def to_prompt_description(self) -> str:
        """
        将工具信息转换成适合放进 prompt 的文本。
        """
        tool_schema = self.get_tool_schema()

        return f"""
工具名称：{tool_schema["name"]}
工具说明：{tool_schema["description"]}
参数 Schema：
{json.dumps(tool_schema["parameters"], ensure_ascii=False, indent=2)}
""".strip()

    @abstractmethod
    def run(self, **kwargs) -> ToolResult:
        """
        真正的工具执行逻辑。
        """
        pass
