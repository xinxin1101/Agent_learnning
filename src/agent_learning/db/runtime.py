from functools import lru_cache

from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from agent_learning.config import (
    require_database_url,
)
from agent_learning.db.session import (
    create_database_engine,
    create_session_factory,
)


@lru_cache
def get_database_engine() -> Engine:
    """
    当前进程内复用一个 SQLAlchemy Engine。
    """
    return create_database_engine(
        require_database_url()
    )


@lru_cache
def get_database_session_factory() -> sessionmaker[
    Session
]:
    """
    当前进程内复用 Session 工厂。

    每次数据库操作仍然创建独立 Session。
    """
    return create_session_factory(
        get_database_engine()
    )
