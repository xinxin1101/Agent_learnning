from fastapi import APIRouter

from agent_learning.api.schemas import (
    HealthResponse,
)


router = APIRouter(
    tags=["System"],
)


@router.get(
    "/health",
    response_model=HealthResponse,
)
def get_health() -> HealthResponse:
    return HealthResponse(
        status="ok"
    )
