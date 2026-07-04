from logging.config import fileConfig
from pathlib import Path
import sys

from alembic import context
from sqlalchemy import engine_from_config, pool


# 确保直接运行 alembic 命令时，也能找到 src/ 下的 agent_learning 包。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

for import_path in (PROJECT_ROOT, SRC_DIR):
    import_path_text = str(import_path)
    if import_path_text not in sys.path:
        sys.path.insert(0, import_path_text)


from agent_learning.config import require_database_url  # noqa: E402
from agent_learning.db.base import Base  # noqa: E402
from agent_learning.db import models  # noqa: F401,E402


config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)


target_metadata = Base.metadata


def get_database_url() -> str:
    """
    从 .env 或系统环境变量读取数据库连接地址。
    """
    return require_database_url()


def run_migrations_offline() -> None:
    """
    离线模式：不连接数据库，只生成 SQL 文本。
    """
    url = get_database_url()

    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={
            "paramstyle": "named",
        },
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """
    在线模式：连接数据库并直接执行迁移。
    """
    configuration = config.get_section(
        config.config_ini_section
    )

    if configuration is None:
        raise RuntimeError(
            "Alembic 配置缺失。"
        )

    # 使用 .env 中的 DATABASE_URL 覆盖 alembic.ini 里的占位连接串。
    configuration["sqlalchemy.url"] = get_database_url()

    connectable = engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            compare_server_default=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()

else:
    run_migrations_online()
