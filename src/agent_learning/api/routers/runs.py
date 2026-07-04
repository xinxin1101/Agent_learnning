from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)

from agent_learning.api.dependencies import (
    get_agent_run_service,
)
from agent_learning.api.auth import (
    get_current_actor,
)
from agent_learning.api.presenters import (
    to_agent_event_response,
    to_agent_run_response,
    to_tool_approval_response,
)
from agent_learning.api.schemas import (
    AgentRunApprovalsResponse,
    AgentRunEventsResponse,
    AgentRunResponse,
    ApprovalDecisionRequest,
    CreateAgentRunRequest,
)
from agent_learning.api.services import (
    AccessDeniedError,
    AgentRunService,
    ApprovalConflictError,
    ApprovalNotFoundError,
)
from agent_learning.schemas.agent_schema import (
    AgentState,
    ApprovalStatus,
    TaskRequest,
)
from agent_learning.schemas.auth_schema import (
    ActorContext,
)
from agent_learning.storage import (
    StateRevisionConflictError,
)


router = APIRouter(
    prefix="/api/v1/runs",
    tags=["Agent Runs"],
)


def load_run_or_raise_http_error(
    service: AgentRunService,
    run_id: str,
    actor: ActorContext,
) -> AgentState:
    try:
        return service.get_run_for_actor(
            run_id=run_id,
            actor=actor,
        )

    except (
        AccessDeniedError,
        FileNotFoundError,
    ) as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent Run not found.",
        ) from error

    except ValueError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_422_UNPROCESSABLE_ENTITY
            ),
            detail=str(error),
        ) from error


def resolve_approval_or_raise_http_error(
    operation,
) -> AgentState:
    try:
        return operation()

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent Run not found.",
        ) from error

    except ApprovalNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Approval request not found.",
        ) from error

    except AccessDeniedError as error:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(error),
        ) from error

    except StateRevisionConflictError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error

    except (
        ApprovalConflictError,
        ValueError,
    ) as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error


@router.post(
    "",
    response_model=AgentRunResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_agent_run(
    request: CreateAgentRunRequest,
    actor: ActorContext = Depends(
        get_current_actor
    ),
    service: AgentRunService = Depends(
        get_agent_run_service
    ),
) -> AgentRunResponse:
    task_request = TaskRequest(
        user_id=actor.user_id,
        task=request.task,
        priority=request.priority,
    )

    state = service.create_run(task_request)

    return to_agent_run_response(state)


@router.get(
    "/{run_id}",
    response_model=AgentRunResponse,
)
def get_agent_run(
    run_id: str,
    actor: ActorContext = Depends(
        get_current_actor
    ),
    service: AgentRunService = Depends(
        get_agent_run_service
    ),
) -> AgentRunResponse:
    state = load_run_or_raise_http_error(
        service=service,
        run_id=run_id,
        actor=actor,
    )

    return to_agent_run_response(state)


@router.get(
    "/{run_id}/events",
    response_model=AgentRunEventsResponse,
)
def get_agent_run_events(
    run_id: str,
    after_sequence: int | None = Query(
        default=None,
        ge=0,
    ),
    limit: int = Query(
        default=100,
        ge=1,
        le=500,
    ),
    actor: ActorContext = Depends(
        get_current_actor
    ),
    service: AgentRunService = Depends(
        get_agent_run_service
    ),
) -> AgentRunEventsResponse:
    try:
        events = service.list_run_events_for_actor(
            run_id=run_id,
            actor=actor,
            after_sequence=after_sequence,
            limit=limit,
        )

    except (
        AccessDeniedError,
        FileNotFoundError,
    ) as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent Run not found.",
        ) from error

    except ValueError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_422_UNPROCESSABLE_ENTITY
            ),
            detail=str(error),
        ) from error

    return AgentRunEventsResponse(
        run_id=run_id,
        events=[
            to_agent_event_response(event)
            for event in events
        ],
    )


@router.get(
    "/{run_id}/approvals",
    response_model=AgentRunApprovalsResponse,
)
def get_agent_run_approvals(
    run_id: str,
    approval_status: ApprovalStatus | None = Query(
        default=None,
        alias="status",
    ),
    limit: int = Query(
        default=100,
        ge=1,
        le=500,
    ),
    actor: ActorContext = Depends(
        get_current_actor
    ),
    service: AgentRunService = Depends(
        get_agent_run_service
    ),
) -> AgentRunApprovalsResponse:
    try:
        approvals = service.list_run_approvals_for_actor(
            run_id=run_id,
            actor=actor,
            approval_status=approval_status,
            limit=limit,
        )

    except (
        AccessDeniedError,
        FileNotFoundError,
    ) as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent Run not found.",
        ) from error

    except ValueError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_422_UNPROCESSABLE_ENTITY
            ),
            detail=str(error),
        ) from error

    return AgentRunApprovalsResponse(
        run_id=run_id,
        approvals=[
            to_tool_approval_response(approval)
            for approval in approvals
        ],
    )


@router.post(
    "/{run_id}/approvals/{approval_id}/approve",
    response_model=AgentRunResponse,
    status_code=status.HTTP_200_OK,
)
def approve_agent_run_tool(
    run_id: str,
    approval_id: str,
    request: ApprovalDecisionRequest,
    actor: ActorContext = Depends(
        get_current_actor
    ),
    service: AgentRunService = Depends(
        get_agent_run_service
    ),
) -> AgentRunResponse:
    state = resolve_approval_or_raise_http_error(
        lambda: service.approve_tool_approval(
            run_id=run_id,
            approval_id=approval_id,
            expected_revision=request.expected_revision,
            actor=actor,
            note=request.note,
        )
    )

    return to_agent_run_response(state)


@router.post(
    "/{run_id}/approvals/{approval_id}/reject",
    response_model=AgentRunResponse,
    status_code=status.HTTP_200_OK,
)
def reject_agent_run_tool(
    run_id: str,
    approval_id: str,
    request: ApprovalDecisionRequest,
    actor: ActorContext = Depends(
        get_current_actor
    ),
    service: AgentRunService = Depends(
        get_agent_run_service
    ),
) -> AgentRunResponse:
    state = resolve_approval_or_raise_http_error(
        lambda: service.reject_tool_approval(
            run_id=run_id,
            approval_id=approval_id,
            expected_revision=request.expected_revision,
            actor=actor,
            note=request.note,
        )
    )

    return to_agent_run_response(state)
