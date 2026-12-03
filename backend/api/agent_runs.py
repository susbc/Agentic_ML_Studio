"""REST and replayable progress for CSV Agent runs."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.runtime_state import TaskQueueFullError
from backend.services import agent_runs
from core.automl.problem_spec import ProblemSpecError, normalize_problem_type


router = APIRouter(prefix="/api/agent-runs", tags=["Agent Runs"])


class AgentRunRequest(BaseModel):
    dataset_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    target_col: str = Field(min_length=1)
    problem_type: str = "auto"
    n_trials: int = Field(default=10, ge=10, le=100)
    cv_folds: int = Field(default=3, ge=3, le=10)


def _run_http_error(exc: ValueError | KeyError) -> HTTPException:
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail="未找到建模任务")
    return HTTPException(status_code=400, detail=str(exc))


@router.post("", status_code=202)
def create_agent_run(
    payload: AgentRunRequest,
    idempotency_key: Annotated[UUID | None, Header()] = None,
) -> dict[str, Any]:
    try:
        options = agent_runs.RunOptions(
            dataset_id=payload.dataset_id,
            target_col=payload.target_col,
            problem_type=normalize_problem_type(payload.problem_type).value,
            n_trials=payload.n_trials,
            cv_folds=payload.cv_folds,
        )
        return agent_runs.start_run(options, idempotency_key)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="未找到已上传的数据集") from exc
    except ProblemSpecError as exc:
        raise HTTPException(status_code=422, detail=exc.as_detail()) from exc
    except agent_runs.IdempotencyConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except TaskQueueFullError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/{run_id}")
def get_agent_run(run_id: str) -> dict[str, Any]:
    try:
        return agent_runs.get_run(run_id)
    except (KeyError, ValueError) as exc:
        raise _run_http_error(exc) from exc


@router.get("/{run_id}/events")
async def stream_agent_run(
    request: Request,
    run_id: str,
    cursor: Annotated[int, Query(ge=0)] = 0,
) -> StreamingResponse:
    try:
        initial_batch = await run_in_threadpool(
            agent_runs.get_run_events, run_id, cursor
        )
    except (KeyError, ValueError) as exc:
        raise _run_http_error(exc) from exc

    async def generate():
        events, status = initial_batch
        position = cursor
        heartbeat_at = time.monotonic() + 15
        while not await request.is_disconnected():
            for event in events:
                position = event["seq"]
                yield f"id: {position}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
            if status in agent_runs.TERMINAL_STATUSES:
                return
            if time.monotonic() >= heartbeat_at:
                yield ": heartbeat\n\n"
                heartbeat_at = time.monotonic() + 15
            await asyncio.sleep(0.5)
            events, status = await run_in_threadpool(
                agent_runs.get_run_events, run_id, position
            )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/{run_id}/cancel")
def cancel_agent_run(run_id: str) -> dict[str, Any]:
    try:
        return agent_runs.cancel_run(run_id)
    except (KeyError, ValueError) as exc:
        raise _run_http_error(exc) from exc
