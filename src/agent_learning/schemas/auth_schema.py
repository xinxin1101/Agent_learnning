from typing import Literal

from pydantic import BaseModel, Field


ActorRole = Literal[
    "user",
    "approver",
]


class ActorContext(BaseModel):
    """
    当前已认证请求的身份上下文。

    Runtime 和 Service 层只依赖该对象，不关心身份来自 Header、JWT、SSO
    还是测试替身。
    """

    user_id: str = Field(
        min_length=1,
        max_length=128,
    )

    role: ActorRole

    session_id: str | None = Field(
        default=None,
        max_length=128,
    )

    @property
    def is_approver(self) -> bool:
        return self.role == "approver"


class StoredUser(BaseModel):
    """
    数据库中的内部用户对象。

    password_hash 只允许认证服务使用，不能通过 API 返回给客户端。
    """

    user_id: str

    password_hash: str = Field(
        repr=False,
    )

    role: ActorRole

    is_active: bool
