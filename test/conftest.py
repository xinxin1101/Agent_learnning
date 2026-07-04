from collections.abc import Callable
import os
from pathlib import Path
import subprocess
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

import agent_learning.agent_runtime as agent_module

from agent_learning.schemas.llm_schemas import (
    LLMJsonResult,
    LLMResult,
)

from agent_learning.schemas.agent_schema import (
    AgentState,
)
from agent_learning.persistence.postgres_state_store import (
    PostgresRunStateStore,
)
from agent_learning.storage import RunStateStore


class FakeLLMClient:
    """
    测试专用 LLM Client。

    不会发起网络请求。
    每次调用 chat_json() 或 chat() 时，
    按预设顺序返回测试数据。
    """

    def __init__(
        self,
        json_responses: list[LLMJsonResult],
        text_responses: list[LLMResult]
    ) -> None:
        self.json_responses = json_responses.copy()
        self.text_responses = text_responses.copy()

        self.chat_json_prompts: list[str] = []
        self.chat_prompts: list[str] = []

    def chat_json(self, prompt: str) -> LLMJsonResult:
        """
        模拟 Planner 或 Executor 的 JSON 输出。
        """
        self.chat_json_prompts.append(prompt)

        if not self.json_responses:
            raise AssertionError(
                "FakeLLMClient 收到了未预期的 chat_json() 调用。"
            )

        return self.json_responses.pop(0)

    def chat(self, prompt: str) -> LLMResult:
        """
        模拟最终回答生成器的文本输出。
        """
        self.chat_prompts.append(prompt)

        if not self.text_responses:
            raise AssertionError(
                "FakeLLMClient 收到了未预期的 chat() 调用。"
            )

        return self.text_responses.pop(0)


@pytest.fixture
def install_fake_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[
    [list[LLMJsonResult], list[LLMResult]],
    FakeLLMClient,
]:
    """
    返回一个“安装 Fake LLM”的函数。

    每个测试可传入不同的：
    - json_responses：Planner / Executor 的预设输出；
    - text_responses：最终回答生成器的预设输出。

    安装后：
    1. agent_runtime.py 中的 LLMClient() 会返回 FakeLLMClient；
    2. 持久化由测试显式注入 state_store 后直接验证快照；
    3. 返回 fake_llm_client，供测试断言提示词调用。
    """

    def _install(
        json_responses: list[LLMJsonResult],
        text_responses: list[LLMResult]
    ) -> FakeLLMClient:
        fake_llm_client = FakeLLMClient(
            json_responses=json_responses,
            text_responses=text_responses
        )

        monkeypatch.setattr(
            agent_module,
            "LLMClient",
            lambda: fake_llm_client
        )

        return fake_llm_client

    return _install


@pytest.fixture
def state_store(
    tmp_path: Path
) -> RunStateStore:
    """
    每条测试使用独立快照目录，避免污染真实项目 agent_runs/。
    """
    return RunStateStore(
        root_dir=tmp_path / "agent_runs"
    )


@pytest.fixture
def postgres_test_database_url() -> str:
    value = os.getenv(
        "POSTGRES_TEST_DATABASE_URL"
    )

    if not value:
        pytest.skip(
            "未配置 POSTGRES_TEST_DATABASE_URL，"
            "跳过 PostgreSQL 集成测试。"
        )

    return value


@pytest.fixture
def postgres_store(
    postgres_test_database_url: str,
) -> PostgresRunStateStore:
    """
    使用已经由 Alembic 迁移到 head 的 PostgreSQL 测试库。

    该 fixture 不调用 Base.metadata.create_all()，避免绕过真实迁移。
    """
    url = make_url(postgres_test_database_url)

    if url.database is None or (
        "test" not in url.database
        and "pytest" not in url.database
    ):
        raise RuntimeError(
            "PostgreSQL 集成测试只能连接专用测试数据库。"
        )

    project_root = Path(__file__).resolve().parents[1]

    command_env = os.environ.copy()
    command_env["DATABASE_URL"] = postgres_test_database_url

    subprocess.run(
        [
            "python",
            "-m",
            "alembic",
            "upgrade",
            "head",
        ],
        cwd=project_root,
        env=command_env,
        check=True,
    )

    engine = create_engine(
        postgres_test_database_url
    )

    session_factory = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    return PostgresRunStateStore(
        database_url=postgres_test_database_url,
        session_factory=session_factory,
    )


@pytest.fixture
def simple_agent(
    monkeypatch: pytest.MonkeyPatch,
    state_store: RunStateStore,
):
    """
    用于不需要真正调用 LLM 的 Agent 测试。

    例如：
    - has_seen_tool_call()
    - 工具注册表相关逻辑
    - 纯状态判断逻辑

    这些测试只需要创建 SimpleAgent，
    不需要真实 LLMClient。
    """

    class UnusedLLMClient:
        def __init__(self) -> None:
            pass

    monkeypatch.setattr(
        agent_module,
        "LLMClient",
        UnusedLLMClient
    )

    return agent_module.SimpleAgent(
        max_tool_steps=3,
        max_decision_rounds=5,
        state_store=state_store
    )
