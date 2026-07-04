from agent_learning.api.services import (
    AgentRunService,
)
from agent_learning.auth.service import (
    AuthService,
)
from agent_learning.auth.rate_limit import (
    AuthRateLimitService,
    RedisFixedWindowRateLimiter,
)
from agent_learning.cache.redis_client import (
    get_redis_client,
)
from agent_learning.config import (
    AUTH_RATE_LIMIT_ENABLED,
    AUTH_RATE_LIMIT_FAIL_OPEN,
    get_auth_settings,
)
from agent_learning.db.runtime import (
    get_database_session_factory,
)
from agent_learning.persistence.factory import (
    get_default_state_store,
)
from agent_learning.repositories.user_repository import (
    PostgresUserRepository,
)
from agent_learning.repositories.auth_session_repository import (
    PostgresAuthSessionRepository,
)


def get_agent_run_service() -> AgentRunService:
    return AgentRunService(
        state_store=get_default_state_store()
    )


def get_auth_service() -> AuthService:
    """
    获取认证服务。

    SessionFactory 进程内复用；Repository 每次访问数据库时创建独立 Session。
    """
    return AuthService(
        user_repository=PostgresUserRepository(
            get_database_session_factory()
        ),
        auth_session_repository=PostgresAuthSessionRepository(
            get_database_session_factory()
        ),
        auth_settings=get_auth_settings(),
    )


def get_auth_rate_limiter() -> AuthRateLimitService:
    """
    获取认证接口限流服务。
    """
    if not AUTH_RATE_LIMIT_ENABLED:
        return AuthRateLimitService(
            limiter=None,
            enabled=False,
            fail_open=True,
            pepper="rate-limit-disabled",
        )

    try:
        limiter = RedisFixedWindowRateLimiter(
            redis_client=get_redis_client(),
            key_prefix="auth:rate",
        )

    except Exception:
        limiter = None

    return AuthRateLimitService(
        limiter=limiter,
        enabled=True,
        fail_open=AUTH_RATE_LIMIT_FAIL_OPEN,
        pepper=get_auth_settings().refresh_token_pepper,
    )
