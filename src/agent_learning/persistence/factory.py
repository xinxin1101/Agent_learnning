from functools import lru_cache

from agent_learning.config import (
    STATE_STORE_BACKEND,
    require_database_url,
)
from agent_learning.persistence.protocols import (
    AgentStateStore,
)
from agent_learning.storage import RunStateStore


@lru_cache
def get_default_state_store() -> AgentStateStore:
    """
    根据环境变量创建默认状态存储器。

    PostgreSQL 表结构现在由 Alembic 管理。
    这里不再在应用启动时自动 create_all()。
    """
    if STATE_STORE_BACKEND == "json":
        return RunStateStore()

    if STATE_STORE_BACKEND == "postgres":
        from agent_learning.db.runtime import (
            get_database_session_factory,
        )
        from agent_learning.persistence.postgres_state_store import (
            PostgresRunStateStore,
        )

        store = PostgresRunStateStore(
            database_url=require_database_url(),
            session_factory=get_database_session_factory(),
        )

        return store

    raise ValueError(
        "STATE_STORE_BACKEND 只能是 'json' 或 'postgres'。"
    )
