from datetime import datetime

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)

from agent_learning.api.auth import (
    get_current_actor,
)
from agent_learning.api.dependencies import (
    get_agent_run_service,
)
from agent_learning.api.presenters import (
    to_approval_queue_item_response,
)
from agent_learning.api.schemas import (
    ApprovalQueueCursorResponse,
    ApprovalQueueResponse,
)
from agent_learning.api.services import (
    AccessDeniedError,
    AgentRunService,
)
from agent_learning.schemas.agent_schema import (
    ApprovalStatus,
)
from agent_learning.schemas.auth_schema import (
    ActorContext,
)


router = APIRouter(
    prefix="/api/v1/approvals",
    tags=["Tool Approvals"],
)


@router.get(
    "",
    response_model=ApprovalQueueResponse,
)
def list_approval_queue(
    approval_status: ApprovalStatus = Query(
        default="pending",
        alias="status",
    ),
    after_requested_at: datetime | None = Query(
        default=None,
    ),
    after_approval_id: str | None = Query(
        default=None,
        min_length=1,
        max_length=128,
    ),
    limit: int = Query(
        default=50,
        ge=1,
        le=500,
    ),
    actor: ActorContext = Depends(
        get_current_actor
    ),
    service: AgentRunService = Depends(
        get_agent_run_service
    ),
) -> ApprovalQueueResponse:
    try:
        items = service.list_global_approval_queue(
            actor=actor,
            approval_status=approval_status,
            after_requested_at=after_requested_at,
            after_approval_id=after_approval_id,
            limit=limit,
        )

    except AccessDeniedError as error:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(error),
        ) from error

    except ValueError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_422_UNPROCESSABLE_ENTITY
            ),
            detail=str(error),
        ) from error

    next_cursor = None

    if len(items) == limit and items:
        last_approval = items[-1].approval

        next_cursor = ApprovalQueueCursorResponse(
            requested_at=last_approval.requested_at,
            approval_id=last_approval.approval_id,
        )

    return ApprovalQueueResponse(
        approvals=[
            to_approval_queue_item_response(item)
            for item in items
        ],
        next_cursor=next_cursor,
    )
