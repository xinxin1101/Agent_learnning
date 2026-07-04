from dataclasses import dataclass
import hashlib
import hmac
import time

import redis


class RateLimitExceededError(PermissionError):
    """
    当前请求超过认证接口允许的频率。
    """

    def __init__(
        self,
        *,
        retry_after_seconds: int,
    ) -> None:
        self.retry_after_seconds = max(
            retry_after_seconds,
            1,
        )

        super().__init__(
            "请求过于频繁，请稍后重试。"
        )


class RateLimitBackendUnavailableError(RuntimeError):
    """
    Redis 不可用且当前策略不允许绕过限流保护。
    """


@dataclass(frozen=True)
class RateLimitRule:
    """
    一个固定窗口限流规则。
    """

    scope: str
    max_requests: int
    window_seconds: int


def build_opaque_identifier(
    *,
    value: str,
    pepper: str,
) -> str:
    """
    将 user_id、IP 或 session_id 转成不直接暴露原值的标识。
    """
    return hmac.new(
        pepper.encode("utf-8"),
        value.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


class RedisFixedWindowRateLimiter:
    """
    Redis 固定窗口限流器。

    使用 INCR + EXPIRE + 当前窗口编号实现共享计数和自动过期。
    """

    def __init__(
        self,
        *,
        redis_client: redis.Redis,
        key_prefix: str,
    ) -> None:
        self.redis_client = redis_client
        self.key_prefix = key_prefix

    @staticmethod
    def build_window(
        *,
        now_seconds: int,
        window_seconds: int,
    ) -> tuple[int, int]:
        window_number = (
            now_seconds // window_seconds
        )

        next_window_start = (
            (window_number + 1)
            * window_seconds
        )

        ttl_seconds = max(
            next_window_start - now_seconds,
            1,
        )

        return window_number, ttl_seconds

    def build_key(
        self,
        *,
        rule: RateLimitRule,
        subject_key: str,
    ) -> str:
        now_seconds = int(time.time())

        window_number, _ = self.build_window(
            now_seconds=now_seconds,
            window_seconds=rule.window_seconds,
        )

        return (
            f"{self.key_prefix}:"
            f"{rule.scope}:"
            f"{subject_key}:"
            f"{window_number}"
        )

    def consume(
        self,
        *,
        rule: RateLimitRule,
        subject_key: str,
    ) -> None:
        now_seconds = int(time.time())

        window_number, ttl_seconds = self.build_window(
            now_seconds=now_seconds,
            window_seconds=rule.window_seconds,
        )

        redis_key = (
            f"{self.key_prefix}:"
            f"{rule.scope}:"
            f"{subject_key}:"
            f"{window_number}"
        )

        try:
            with self.redis_client.pipeline(
                transaction=True,
            ) as pipeline:
                pipeline.incr(redis_key)
                pipeline.expire(
                    redis_key,
                    ttl_seconds,
                    nx=True,
                )
                pipeline.ttl(redis_key)

                count, _, actual_ttl = pipeline.execute()

        except redis.RedisError as error:
            raise RateLimitBackendUnavailableError(
                "Redis 限流服务不可用。"
            ) from error

        if int(count) > rule.max_requests:
            retry_after = (
                int(actual_ttl)
                if int(actual_ttl) > 0
                else ttl_seconds
            )

            raise RateLimitExceededError(
                retry_after_seconds=retry_after,
            )

    def reset(
        self,
        *,
        rule: RateLimitRule,
        subject_key: str,
    ) -> None:
        redis_key = self.build_key(
            rule=rule,
            subject_key=subject_key,
        )

        try:
            self.redis_client.delete(redis_key)

        except redis.RedisError as error:
            raise RateLimitBackendUnavailableError(
                "Redis 限流服务不可用。"
            ) from error


class AuthRateLimitService:
    """
    认证接口使用的限流服务。

    统一处理限流开关、fail-open/fail-closed 和 Redis key 匿名化。
    """

    def __init__(
        self,
        *,
        limiter: RedisFixedWindowRateLimiter | None,
        enabled: bool,
        fail_open: bool,
        pepper: str,
    ) -> None:
        self.limiter = limiter
        self.enabled = enabled
        self.fail_open = fail_open
        self.pepper = pepper

    def opaque(
        self,
        value: str,
    ) -> str:
        return build_opaque_identifier(
            value=value,
            pepper=self.pepper,
        )

    def consume(
        self,
        *,
        rule: RateLimitRule,
        value: str,
    ) -> None:
        if not self.enabled:
            return

        if self.limiter is None:
            if self.fail_open:
                return

            raise RateLimitBackendUnavailableError(
                "认证限流服务未配置。"
            )

        try:
            self.limiter.consume(
                rule=rule,
                subject_key=self.opaque(value),
            )

        except RateLimitBackendUnavailableError:
            if self.fail_open:
                return

            raise

    def reset(
        self,
        *,
        rule: RateLimitRule,
        value: str,
    ) -> None:
        if not self.enabled or self.limiter is None:
            return

        try:
            self.limiter.reset(
                rule=rule,
                subject_key=self.opaque(value),
            )

        except RateLimitBackendUnavailableError:
            if self.fail_open:
                return

            raise
