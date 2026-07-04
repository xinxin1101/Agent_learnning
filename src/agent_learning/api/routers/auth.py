from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    status,
)
from fastapi.security import OAuth2PasswordRequestForm

from agent_learning.api.auth import (
    get_current_actor,
)
from agent_learning.api.dependencies import (
    get_auth_rate_limiter,
    get_auth_service,
)
from agent_learning.api.schemas import (
    PublicUserResponse,
    RefreshTokenRequest,
    RegisterUserRequest,
    TokenPairResponse,
)
from agent_learning.auth.rate_limit import (
    AuthRateLimitService,
    RateLimitBackendUnavailableError,
    RateLimitExceededError,
    RateLimitRule,
)
from agent_learning.auth.rate_limit_policy import (
    LOGIN_FAILURE_RULE,
    LOGIN_IP_RULE,
    REFRESH_SESSION_RULE,
    REGISTER_IP_RULE,
)
from agent_learning.auth.security import (
    InvalidAccessTokenError,
    parse_refresh_token_session_id,
)
from agent_learning.auth.service import (
    AuthService,
    InvalidCredentialsError,
    TokenPair,
)
from agent_learning.repositories.user_repository import (
    UserAlreadyExistsError,
)
from agent_learning.schemas.auth_schema import (
    ActorContext,
)


router = APIRouter(
    prefix="/api/v1/auth",
    tags=["auth"],
)

GENERIC_LOGIN_FAILURE_DETAIL = "用户 ID 或密码错误。"
REFRESH_TOKEN_FAILURE_DETAIL = (
    "Refresh Token 无效、已过期或已被撤销。"
)


def get_client_ip(
    request: Request,
) -> str:
    """
    只信任当前直连客户端地址。

    X-Forwarded-For 需要可信反向代理统一清洗后才能使用，
    这里先不直接信任客户端传入的转发头。
    """
    if request.client is None:
        return "unknown"

    return request.client.host


def apply_rate_limit(
    *,
    rate_limiter: AuthRateLimitService,
    rule: RateLimitRule,
    value: str,
) -> None:
    try:
        rate_limiter.consume(
            rule=rule,
            value=value,
        )

    except RateLimitExceededError as error:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="请求过于频繁，请稍后重试。",
            headers={
                "Retry-After": str(error.retry_after_seconds),
            },
        ) from error

    except RateLimitBackendUnavailableError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="认证限流服务暂时不可用。",
        ) from error


def reset_rate_limit(
    *,
    rate_limiter: AuthRateLimitService,
    rule: RateLimitRule,
    value: str,
) -> None:
    try:
        rate_limiter.reset(
            rule=rule,
            value=value,
        )

    except RateLimitBackendUnavailableError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="认证限流服务暂时不可用。",
        ) from error


def build_login_failure_key(
    *,
    user_id: str,
    client_ip: str,
) -> str:
    return f"{user_id.casefold()}|{client_ip}"


def to_token_pair_response(
    token_pair: TokenPair,
) -> TokenPairResponse:
    return TokenPairResponse(
        access_token=token_pair.access_token,
        refresh_token=token_pair.refresh_token,
        token_type="bearer",
        access_expires_in_seconds=(
            token_pair.access_expires_in_seconds
        ),
        refresh_expires_in_seconds=(
            token_pair.refresh_expires_in_seconds
        ),
    )


@router.post(
    "/register",
    response_model=PublicUserResponse,
    status_code=status.HTTP_201_CREATED,
)
def register_user(
    http_request: Request,
    request: RegisterUserRequest,
    auth_service: Annotated[
        AuthService,
        Depends(get_auth_service),
    ],
    rate_limiter: Annotated[
        AuthRateLimitService,
        Depends(get_auth_rate_limiter),
    ],
) -> PublicUserResponse:
    """
    注册普通用户。
    """
    apply_rate_limit(
        rate_limiter=rate_limiter,
        rule=REGISTER_IP_RULE,
        value=get_client_ip(http_request),
    )

    try:
        actor = auth_service.register_user(
            user_id=request.user_id,
            password=request.password,
        )

    except UserAlreadyExistsError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="该用户 ID 已被注册。",
        ) from error

    return PublicUserResponse(
        user_id=actor.user_id,
        role=actor.role,
    )


@router.post(
    "/token",
    response_model=TokenPairResponse,
)
def login_for_access_token(
    http_request: Request,
    form_data: Annotated[
        OAuth2PasswordRequestForm,
        Depends(),
    ],
    auth_service: Annotated[
        AuthService,
        Depends(get_auth_service),
    ],
    rate_limiter: Annotated[
        AuthRateLimitService,
        Depends(get_auth_rate_limiter),
    ],
) -> TokenPairResponse:
    """
    OAuth2 Password Flow 登录接口。
    """
    client_ip = get_client_ip(http_request)
    failure_key = build_login_failure_key(
        user_id=form_data.username,
        client_ip=client_ip,
    )

    apply_rate_limit(
        rate_limiter=rate_limiter,
        rule=LOGIN_IP_RULE,
        value=client_ip,
    )

    try:
        token_pair = auth_service.login(
            user_id=form_data.username,
            password=form_data.password,
        )

    except InvalidCredentialsError as error:
        apply_rate_limit(
            rate_limiter=rate_limiter,
            rule=LOGIN_FAILURE_RULE,
            value=failure_key,
        )

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=GENERIC_LOGIN_FAILURE_DETAIL,
            headers={
                "WWW-Authenticate": "Bearer",
            },
        ) from error

    reset_rate_limit(
        rate_limiter=rate_limiter,
        rule=LOGIN_FAILURE_RULE,
        value=failure_key,
    )

    return to_token_pair_response(token_pair)


@router.post(
    "/refresh",
    response_model=TokenPairResponse,
)
def refresh_access_token(
    request: RefreshTokenRequest,
    auth_service: Annotated[
        AuthService,
        Depends(get_auth_service),
    ],
    rate_limiter: Annotated[
        AuthRateLimitService,
        Depends(get_auth_rate_limiter),
    ],
) -> TokenPairResponse:
    try:
        session_id = parse_refresh_token_session_id(
            request.refresh_token
        )

    except InvalidAccessTokenError:
        session_id = None

    if session_id is not None:
        apply_rate_limit(
            rate_limiter=rate_limiter,
            rule=REFRESH_SESSION_RULE,
            value=session_id,
        )

    try:
        token_pair = auth_service.refresh_tokens(
            refresh_token=request.refresh_token,
        )

    except InvalidCredentialsError as error:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=REFRESH_TOKEN_FAILURE_DETAIL,
            headers={
                "WWW-Authenticate": "Bearer",
            },
        ) from error

    return to_token_pair_response(token_pair)


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
)
def logout(
    request: RefreshTokenRequest,
    auth_service: Annotated[
        AuthService,
        Depends(get_auth_service),
    ],
) -> None:
    try:
        auth_service.logout(
            refresh_token=request.refresh_token,
        )

    except InvalidCredentialsError as error:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh Token 无效。",
            headers={
                "WWW-Authenticate": "Bearer",
            },
        ) from error


@router.post(
    "/logout-all",
    status_code=status.HTTP_204_NO_CONTENT,
)
def logout_all(
    actor: Annotated[
        ActorContext,
        Depends(get_current_actor),
    ],
    auth_service: Annotated[
        AuthService,
        Depends(get_auth_service),
    ],
) -> None:
    auth_service.logout_all(
        user_id=actor.user_id,
    )


@router.get(
    "/me",
    response_model=PublicUserResponse,
)
def get_current_user(
    actor: Annotated[
        ActorContext,
        Depends(get_current_actor),
    ],
) -> PublicUserResponse:
    """
    验证当前 Bearer Token 是否可用。
    """
    return PublicUserResponse(
        user_id=actor.user_id,
        role=actor.role,
    )
