from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from agent_learning.api.routers import (
    approvals,
    auth,
    health,
    runs,
)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Agent Learning API",
        version="0.1.0",
        description=(
            "Local API for the Agent Learning runtime, "
            "state machine, event log, and approvals."
        ),
    )

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(runs.router)
    app.include_router(approvals.router)

    static_dir = Path(__file__).with_name("static")

    app.mount(
        "/ui",
        StaticFiles(
            directory=static_dir,
            html=True
        ),
        name="ui",
    )

    return app


app = create_app()
