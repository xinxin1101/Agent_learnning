from agent_learning.auth.rate_limit import (
    RateLimitRule,
)


LOGIN_IP_RULE = RateLimitRule(
    scope="login-ip",
    max_requests=20,
    window_seconds=10 * 60,
)

LOGIN_FAILURE_RULE = RateLimitRule(
    scope="login-failure",
    max_requests=5,
    window_seconds=15 * 60,
)

REGISTER_IP_RULE = RateLimitRule(
    scope="register-ip",
    max_requests=5,
    window_seconds=60 * 60,
)

REFRESH_SESSION_RULE = RateLimitRule(
    scope="refresh-session",
    max_requests=10,
    window_seconds=60,
)
