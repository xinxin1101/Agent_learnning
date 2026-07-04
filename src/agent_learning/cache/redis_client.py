from functools import lru_cache

import redis

from agent_learning.config import require_redis_url


@lru_cache
def get_redis_client() -> redis.Redis:
    """
    当前进程内复用 Redis 客户端和连接池。
    """
    return redis.Redis.from_url(
        require_redis_url(),
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )
