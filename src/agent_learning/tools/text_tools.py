from agent_learning.schemas.agent_schema import (
    ToolResult,
    CountWordsArgs,
    ExtractKeywordsArgs,
    SummarizeTextArgs,
    ReverseTextArgs,
    UpperTextArgs,
)
from agent_learning.tools.base import BaseTool


class CountWordsTool(BaseTool):
    name = "count_words"
    description = "统计文本中的英文单词数量。"
    args_schema = CountWordsArgs
    side_effect_level = "read_only"
    is_idempotent = True

    def run(self, **kwargs) -> ToolResult:
        text = kwargs["text"]

        words = text.split()

        return ToolResult(
            success=True,
            result={
                "word_count": len(words),
                "words": words
            }
        )


class ExtractKeywordsTool(BaseTool):
    name = "extract_keywords"
    description = "从文本中提取简单关键词。"
    args_schema = ExtractKeywordsArgs
    side_effect_level = "read_only"
    is_idempotent = True

    def run(self, **kwargs) -> ToolResult:
        text = kwargs["text"]

        cleaned_text = (
            text.replace(",", " ")
            .replace(".", " ")
            .replace("：", " ")
            .replace("，", " ")
            .replace("。", " ")
        )

        words = cleaned_text.split()

        keywords = []
        for word in words:
            if len(word) > 5:
                keywords.append(word)

        unique_keywords = list(dict.fromkeys(keywords))

        return ToolResult(
            success=True,
            result={
                "keywords": unique_keywords
            }
        )


class SummarizeTextTool(BaseTool):
    name = "summarize_text"
    description = "对文本做一个非常简单的摘要。"
    args_schema = SummarizeTextArgs
    side_effect_level = "read_only"
    is_idempotent = True

    def run(self, **kwargs) -> ToolResult:
        text = kwargs["text"]

        summary = text[:50]

        return ToolResult(
            success=True,
            result={
                "summary": summary + "..."
            }
        )


class ReverseTextTool(BaseTool):
    name = "reverse_text"
    description = "把输入文本反转。"
    args_schema = ReverseTextArgs
    side_effect_level = "read_only"
    is_idempotent = True

    def run(self, **kwargs) -> ToolResult:
        text = kwargs["text"]

        return ToolResult(
            success=True,
            result={
                "reversed_text": text[::-1]
            }
        )

class UpperTextTool(BaseTool):
    """
    将英文文本转换为大写。
    """

    name = "upper_text"
    description = (
        "当用户要求把英文文本转换为大写、全大写或 uppercase 时使用。"
        "输入参数 text 是需要转换的原始文本。"
    )
    args_schema = UpperTextArgs
    side_effect_level = "read_only"
    is_idempotent = True

    def run(self, **kwargs) -> ToolResult:
        """
        真正执行大写转换。
        """
        text = kwargs["text"]

        return ToolResult(
            success=True,
            result={
                "upper_text": text.upper()
            }
        )
