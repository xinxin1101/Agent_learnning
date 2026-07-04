import json
import re

import httpx
from pydantic import BaseModel
from agent_learning.config import (
    SILICONFLOW_API_KEY,
    SILICONFLOW_BASE_URL,
    SILICONFLOW_MODEL,
)
from agent_learning.schemas.llm_schemas import LLMResult, LLMJsonResult



class LLMClient:
    """
    负责请求硅基流动 SiliconFlow Chat Completions API 的客户端。
    """

    def __init__(self) -> None:
        if not SILICONFLOW_API_KEY:
            raise ValueError(
                "缺少 SILICONFLOW_API_KEY，无法创建 LLMClient。"
            )

        self.api_key = SILICONFLOW_API_KEY
        self.model = SILICONFLOW_MODEL
        self.base_url = SILICONFLOW_BASE_URL

    def chat(self, user_input: str) -> LLMResult:
        """
        普通文本对话。
        """
        if not user_input.strip():
            return LLMResult(
                success=False,
                error="用户输入为空，无法请求大模型。"
            )

        messages = [
            {
                "role": "system",
                "content": "你是一个严谨、清晰的 AI Agent 学习助手，回答使用中文。"
            },
            {
                "role": "user",
                "content": user_input
            }
        ]

        result = self._request(messages=messages, temperature=0.7, max_tokens=1024)

        if not result.success:
            return LLMResult(
                success=False,
                error=result.error,
                raw_response=result.raw_response
            )

        return LLMResult(
            success=True,
            text=result.text,
            raw_response=result.raw_response
        )

    def chat_json(self, prompt: str) -> LLMJsonResult:
        """
        要求模型输出 JSON，并尝试解析成 Python dict。
        """
        if not prompt.strip():
            return LLMJsonResult(
                success=False,
                error="prompt 为空，无法请求大模型。"
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个工具路由器。"
                    "你必须只输出 JSON，不要输出解释，不要输出 Markdown，不要使用 ``` 包裹。"
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        result = self._request(messages=messages, temperature=0.1, max_tokens=512)

        if not result.success:
            return LLMJsonResult(
                success=False,
                error=result.error,
                raw_response=result.raw_response
            )

        text = result.text or ""

        try:
            data = self._parse_json_from_text(text)
            return LLMJsonResult(
                success=True,
                data=data,
                text=text,
                raw_response=result.raw_response
            )
        except Exception as e:
            return LLMJsonResult(
                success=False,
                text=text,
                error=f"JSON 解析失败：{str(e)}",
                raw_response=result.raw_response
            )

    def _request(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 1024
    ) -> LLMResult:
        """
        底层请求函数。
        """

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        try:
            response = httpx.post(
                self.base_url,
                headers=headers,
                json=payload,
                timeout=60.0
            )

            response.raise_for_status()
            data = response.json()

            text = self.extract_text(data)

            return LLMResult(
                success=True,
                text=text,
                raw_response=data
            )

        except httpx.HTTPStatusError as e:
            return LLMResult(
                success=False,
                error=f"HTTP 状态码错误：{e.response.status_code}，返回内容：{e.response.text}"
            )

        except httpx.TimeoutException:
            return LLMResult(
                success=False,
                error="请求超时，请稍后重试。"
            )

        except httpx.RequestError as e:
            return LLMResult(
                success=False,
                error=f"网络请求错误：{str(e)}"
            )

        except Exception as e:
            return LLMResult(
                success=False,
                error=f"未知错误：{str(e)}"
            )

    def extract_text(self, data: dict) -> str:
        """
        从 OpenAI 兼容 Chat Completions 返回结果中提取文本。
        """
        choices = data.get("choices", [])

        if not choices:
            return "模型返回结果中没有 choices 字段。"

        first_choice = choices[0]
        # print(first_choice)

        if not isinstance(first_choice, dict):
            return "choices[0] 不是字典格式，无法解析。"

        message = first_choice.get("message", {})

        if not isinstance(message, dict):
            return "message 不是字典格式，无法解析。"

        content = message.get("content")

        if content:
            return content

        return "未能从模型返回结果中解析出 content 文本。"

    def _parse_json_from_text(self, text: str) -> dict:
        """
        从模型输出中提取 JSON。

        兼容这几种情况：
        1. 纯 JSON
        2. ```json ... ```
        3. 前后带少量解释文字
        """

        cleaned = text.strip()

        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```json\s*", "", cleaned)
            cleaned = re.sub(r"^```\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
            cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{.*\}", cleaned, re.DOTALL)

        if not match:
            raise ValueError(f"没有找到 JSON 对象，模型原始输出：{text}")

        json_text = match.group(0)
        return json.loads(json_text)
