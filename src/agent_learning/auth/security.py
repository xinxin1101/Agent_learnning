from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import secrets
from typing import Any
from uuid import uuid4

import jwt
from jwt import InvalidTokenError
from pwdlib import PasswordHash

from agent_learning.config import AuthSettings


password_hasher = PasswordHash.recommended()


class InvalidAccessTokenError(PermissionError):
    """
    Token 缺失、伪造、过期或结构不符合要求。
    """


@dataclass(frozen=True)
class AccessTokenClaims:
    subject: str
    session_id: str


@dataclass(frozen=True)
class RefreshTokenMaterial:
    token_id: str
    session_id: str
    raw_token: str
    token_hash: str


def hash_password(
    plain_password: str,
) -> str:
    """
    原始密码只在注册时进入这里，返回值才能写入数据库。
    """
    return password_hasher.hash(
        plain_password
    )


def verify_password(
    *,
    plain_password: str,
    password_hash: str,
) -> bool:
    """
    验证用户提交的密码与数据库哈希是否匹配。
    """
    try:
        return password_hasher.verify(
            plain_password,
            password_hash,
        )

    except Exception:
        return False


def create_access_token(
    *,
    subject: str,
    session_id: str,
    settings: AuthSettings,
) -> str:
    """
    创建短期 Access Token。

    Token 保存 user_id 和 session_id，不保存密码、角色或敏感业务内容。
    """
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(
        minutes=settings.access_token_expire_minutes
    )

    payload: dict[str, Any] = {
        "sub": subject,
        "sid": session_id,
        "iss": settings.jwt_issuer,
        "iat": now,
        "exp": expires_at,
    }

    return jwt.encode(
        payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )


def decode_access_token_claims(
    *,
    token: str,
    settings: AuthSettings,
) -> AccessTokenClaims:
    """
    验证 Access Token，并返回 subject 与 session_id。
    """
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            issuer=settings.jwt_issuer,
            options={
                "require": [
                    "sub",
                    "sid",
                    "iss",
                    "iat",
                    "exp",
                ],
            },
        )

    except InvalidTokenError as error:
        raise InvalidAccessTokenError(
            "Access Token 无效或已过期。"
        ) from error

    subject = payload.get("sub")
    session_id = payload.get("sid")

    if not isinstance(subject, str) or not subject.strip():
        raise InvalidAccessTokenError(
            "Access Token 缺少有效 subject。"
        )

    if not isinstance(session_id, str) or not session_id.strip():
        raise InvalidAccessTokenError(
            "Access Token 缺少有效 sid。"
        )

    return AccessTokenClaims(
        subject=subject.strip(),
        session_id=session_id.strip(),
    )


def decode_access_token_subject(
    *,
    token: str,
    settings: AuthSettings,
) -> str:
    """
    兼容旧测试的辅助函数；第 45 课后业务代码使用 claims。
    """
    return decode_access_token_claims(
        token=token,
        settings=settings,
    ).subject


def hash_refresh_token(
    *,
    raw_token: str,
    settings: AuthSettings,
) -> str:
    """
    数据库存储带服务端 pepper 的 HMAC 哈希，不存原始 Refresh Token。
    """
    return hmac.new(
        settings.refresh_token_pepper.encode("utf-8"),
        raw_token.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def create_refresh_token_material(
    *,
    settings: AuthSettings,
    session_id: str,
) -> RefreshTokenMaterial:
    """
    为指定 Session 创建一枚新的 Refresh Token。

    session_id 表示 Token Family，不随轮换变化；
    token_id 表示数据库中的单枚 Refresh Token 记录，每次都会变化。
    """
    token_id = uuid4().hex
    secret = secrets.token_urlsafe(48)
    raw_token = f"{session_id}.{secret}"

    return RefreshTokenMaterial(
        token_id=token_id,
        session_id=session_id,
        raw_token=raw_token,
        token_hash=hash_refresh_token(
            raw_token=raw_token,
            settings=settings,
        ),
    )


def parse_refresh_token_session_id(
    raw_token: str,
) -> str:
    """
    只提取 session_id；真正有效性由数据库哈希匹配决定。
    """
    parts = raw_token.split(".", maxsplit=1)

    if len(parts) != 2:
        raise InvalidAccessTokenError(
            "Refresh Token 格式无效。"
        )

    session_id, secret = parts

    if not session_id.strip() or not secret.strip():
        raise InvalidAccessTokenError(
            "Refresh Token 格式无效。"
        )

    return session_id.strip()
