from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker


def create_database_engine(
    database_url: str,
) -> Engine:
    """
    创建可复用数据库 Engine。

    Engine 可以长期复用；
    真正的 Session 应按一次存储操作创建，
    不应跨请求共享。
    """
    return create_engine(
        database_url,
        pool_pre_ping=True,
    )


def create_session_factory(
    engine: Engine,
) -> sessionmaker[Session]:
    """
    创建 Session 工厂。

    每次调用 session_factory()，
    都得到一个独立的数据库 Session。
    """
    return sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )