from typing import Annotated

from fastapi import (
    Depends,
    HTTPException,
    status,
)
from fastapi.security import OAuth2PasswordBearer

from agent_learning.api.dependencies import (
    get_auth_service,
)
from agent_learning.auth.security import (
    InvalidAccessTokenError,
    decode_access_token_claims,
)
from agent_learning.auth.service import (
    AuthService,
    InvalidCredentialsError,
)
from agent_learning.schemas.auth_schema import (
    ActorContext,
)


oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/api/v1/auth/token",
)


def raise_not_authenticated() -> None:
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="无法验证当前身份。",
        headers={
            "WWW-Authenticate": "Bearer",
        },
    )


def get_current_actor(
    token: Annotated[
        str,
        Depends(oauth2_scheme),
    ],
    auth_service: Annotated[
        AuthService,
        Depends(get_auth_service),
    ],
) -> ActorContext:
    """
    从 Authorization: Bearer <token> 获取当前用户。
    """
    try:
        claims = decode_access_token_claims(
            token=token,
            settings=auth_service.jwt_settings,
        )

        return auth_service.get_actor_from_access_claims(
            subject=claims.subject,
            session_id=claims.session_id,
        )

    except (
        InvalidAccessTokenError,
        InvalidCredentialsError,
    ):
        raise_not_authenticated()
