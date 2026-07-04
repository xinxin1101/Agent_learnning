import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


# 先保留调用方显式传入的环境变量；.env 只作为本地开发的默认值。
load_dotenv(override=False)

# 当前文件：
# E:\study\Agent_Learning\Setp_One\src\agent_learning\config.py
#
# parents[0] = agent_learning
# parents[1] = src
# parents[2] = Setp_One
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_AGENT_RUNS_DIR = PROJECT_ROOT / "agent_runs"

AGENT_RUNS_DIR = Path(
    os.getenv(
        "AGENT_RUNS_DIR",
        str(DEFAULT_AGENT_RUNS_DIR)
    )
).expanduser().resolve()

SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY")

SILICONFLOW_BASE_URL = os.getenv(
    "SILICONFLOW_BASE_URL",
    "https://api.siliconflow.cn/v1/chat/completions"
)

SILICONFLOW_MODEL = os.getenv(
    "SILICONFLOW_MODEL",
    "deepseek-ai/DeepSeek-V4-Flash"
)

DEFAULT_WORKSPACE_DIR = PROJECT_ROOT / "workspace"

AGENT_WORKSPACE_DIR = Path(
    os.getenv(
        "AGENT_WORKSPACE_DIR",
        str(DEFAULT_WORKSPACE_DIR)
    )
).expanduser().resolve()

try:
    MAX_READ_TEXT_FILE_BYTES = int(
        os.getenv(
            "MAX_READ_TEXT_FILE_BYTES",
            "100000"
        )
    )
except ValueError as error:
    raise ValueError(
        "MAX_READ_TEXT_FILE_BYTES 必须是整数。"
    ) from error

if MAX_READ_TEXT_FILE_BYTES < 1:
    raise ValueError(
        "MAX_READ_TEXT_FILE_BYTES 必须大于或等于 1。"
    )

try:
    MAX_TOOL_OUTPUT_CONTEXT_CHARS = int(
        os.getenv(
            "MAX_TOOL_OUTPUT_CONTEXT_CHARS",
            "6000"
        )
    )
except ValueError as error:
    raise ValueError(
        "MAX_TOOL_OUTPUT_CONTEXT_CHARS 必须是整数。"
    ) from error

if MAX_TOOL_OUTPUT_CONTEXT_CHARS < 256:
    raise ValueError(
        "MAX_TOOL_OUTPUT_CONTEXT_CHARS 必须大于或等于 256。"
    )

try:
    MAX_EXECUTION_HISTORY_CONTEXT_CHARS = int(
        os.getenv(
            "MAX_EXECUTION_HISTORY_CONTEXT_CHARS",
            "12000"
        )
    )
except ValueError as error:
    raise ValueError(
        "MAX_EXECUTION_HISTORY_CONTEXT_CHARS 必须是整数。"
    ) from error

if MAX_EXECUTION_HISTORY_CONTEXT_CHARS < 1024:
    raise ValueError(
        "MAX_EXECUTION_HISTORY_CONTEXT_CHARS "
        "必须大于或等于 1024。"
    )

ALLOWED_TEXT_FILE_SUFFIXES = frozenset(
    {
        ".txt",
        ".md",
        ".json",
        ".csv",
        ".py",
        ".log",
        ".yaml",
        ".yml",
    }
)

STATE_STORE_BACKEND = os.getenv(
    "STATE_STORE_BACKEND",
    "json",
).strip().lower()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
)


def read_secret(
    name: str,
) -> str:
    """
    优先从 <NAME>_FILE 读取密钥，否则从环境变量 <NAME> 读取。

    本地开发可以继续使用 .env；生产部署可以使用 Docker Secrets 等文件挂载。
    """
    file_path = os.getenv(
        f"{name}_FILE",
        "",
    ).strip()

    if file_path:
        value = Path(file_path).read_text(
            encoding="utf-8",
        ).strip()

    else:
        value = os.getenv(
            name,
            "",
        ).strip()

    if not value:
        raise RuntimeError(
            f"缺少安全配置：{name}。"
        )

    return value


def get_bool_env(
    name: str,
    default: bool,
) -> bool:
    raw_value = os.getenv(
        name,
        "true" if default else "false",
    ).strip().lower()

    if raw_value in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return True

    if raw_value in {
        "0",
        "false",
        "no",
        "off",
    }:
        return False

    raise RuntimeError(
        f"{name} 必须是布尔值。"
    )


def require_database_url() -> str:
    """
    Require DATABASE_URL only when the PostgreSQL store is enabled.
    """
    if not DATABASE_URL:
        raise ValueError(
            "STATE_STORE_BACKEND=postgres 时，必须配置 DATABASE_URL。"
        )

    return DATABASE_URL


def require_redis_url() -> str:
    value = os.getenv(
        "REDIS_URL",
        "",
    ).strip()

    if not value:
        raise RuntimeError(
            "必须配置 REDIS_URL。"
        )

    return value


AUTH_RATE_LIMIT_ENABLED = get_bool_env(
    "AUTH_RATE_LIMIT_ENABLED",
    False,
)

AUTH_RATE_LIMIT_FAIL_OPEN = get_bool_env(
    "AUTH_RATE_LIMIT_FAIL_OPEN",
    False,
)


@dataclass(frozen=True)
class AuthSettings:
    """
    认证运行配置。

    Access Token 使用 JWT；Refresh Token 使用数据库会话与 HMAC 哈希。
    """

    jwt_secret_key: str
    jwt_algorithm: str
    jwt_issuer: str
    access_token_expire_minutes: int
    refresh_token_expire_days: int
    refresh_token_pepper: str

    @property
    def secret_key(self) -> str:
        return self.jwt_secret_key

    @property
    def algorithm(self) -> str:
        return self.jwt_algorithm

    @property
    def issuer(self) -> str:
        return self.jwt_issuer


JwtSettings = AuthSettings


def get_auth_settings() -> AuthSettings:
    """
    读取并校验认证配置。
    """
    secret_key = read_secret("JWT_SECRET_KEY")

    algorithm = os.getenv(
        "JWT_ALGORITHM",
        "HS256",
    ).strip()

    issuer = os.getenv(
        "JWT_ISSUER",
        "agent_learning_api",
    ).strip()

    raw_expire_minutes = os.getenv(
        "ACCESS_TOKEN_EXPIRE_MINUTES",
        "15",
    ).strip()

    raw_refresh_days = os.getenv(
        "REFRESH_TOKEN_EXPIRE_DAYS",
        "7",
    ).strip()

    refresh_token_pepper = read_secret(
        "REFRESH_TOKEN_PEPPER"
    )

    if len(secret_key) < 32:
        raise RuntimeError(
            "JWT_SECRET_KEY 必须至少包含 32 个字符。"
        )

    if algorithm != "HS256":
        raise RuntimeError(
            "当前学习项目只允许 JWT_ALGORITHM=HS256。"
        )

    try:
        access_token_expire_minutes = int(
            raw_expire_minutes
        )

    except ValueError as error:
        raise RuntimeError(
            "ACCESS_TOKEN_EXPIRE_MINUTES 必须是整数。"
        ) from error

    if not 1 <= access_token_expire_minutes <= 24 * 60:
        raise RuntimeError(
            "ACCESS_TOKEN_EXPIRE_MINUTES 必须在 1 到 1440 之间。"
        )

    try:
        refresh_token_expire_days = int(
            raw_refresh_days
        )

    except ValueError as error:
        raise RuntimeError(
            "REFRESH_TOKEN_EXPIRE_DAYS 必须是整数。"
        ) from error

    if not 1 <= refresh_token_expire_days <= 90:
        raise RuntimeError(
            "REFRESH_TOKEN_EXPIRE_DAYS 必须在 1 到 90 之间。"
        )

    if len(refresh_token_pepper) < 32:
        raise RuntimeError(
            "REFRESH_TOKEN_PEPPER 必须至少包含 32 个字符。"
        )

    return AuthSettings(
        jwt_secret_key=secret_key,
        jwt_algorithm=algorithm,
        jwt_issuer=issuer,
        access_token_expire_minutes=access_token_expire_minutes,
        refresh_token_expire_days=refresh_token_expire_days,
        refresh_token_pepper=refresh_token_pepper,
    )


def get_jwt_settings() -> AuthSettings:
    """
    兼容旧名称；第 45 课后实际返回 AuthSettings。
    """
    return get_auth_settings()
