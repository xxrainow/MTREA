"""Checkpoints pulled from the GPU host to this machine. Delegates to lab.core.checkpoint_sync.

Nothing here touches the host's files: a pull only reads them, and delete
archives the local copy.
"""

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from lab.core import checkpoint_sync
from lab.core.datasets import validate_dataset_name
from lab.core.models import JobKind, JobSpec
from lab.core.remote import RemoteError
from lab.core.runner import JobConflict
from lab.server.remote_api import get_catalog, get_remote

router = APIRouter(prefix="/api/checkpoints", tags=["checkpoints"])


class PullBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run: str
    step: int = Field(ge=0)
    part: Literal["model", "full"] = "model"


def _pull_jobs(request: Request) -> list[dict]:
    jobs = request.app.state.runner.refresh(kind=JobKind.CHECKPOINT_PULL)
    return [j.to_dict() for j in jobs if j.spec.kind == JobKind.CHECKPOINT_PULL]


@router.post("/pull", status_code=201)
def pull(body: PullBody, request: Request) -> dict:
    """Check the request against the host's catalog now, then start a local CHECKPOINT_PULL job.

    The job checks again on its own (run still not live, entry still complete)
    and decides "already pulled" from the host's fingerprint.
    """
    state = request.app.state
    remote, why = get_remote(request)
    if remote is None:
        raise HTTPException(status_code=409, detail=f"GPU host not configured: {why}")
    try:
        validate_dataset_name(body.run)
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid run name") from None
    with state.runner_lock:
        jobs = state.runner.refresh()
    try:
        checkpoint_sync.resolve_source(get_catalog(request), body.run, body.step, body.part, jobs)
    except checkpoint_sync.NotPullable as e:
        raise HTTPException(status_code=409, detail=str(e)) from None
    except RemoteError as e:
        raise HTTPException(status_code=503, detail=f"GPU host unreachable: {e}") from None
    spec = JobSpec(
        kind=JobKind.CHECKPOINT_PULL,
        cmd=checkpoint_sync.pull_command(body.run, body.step, body.part, state.data_base, state.remote_config,
                                         state.remote_transport),
        label=f"pull {body.run} step {body.step} ({body.part})",
        metadata={"run": body.run, "step": body.step, "part": body.part},
    )
    with state.runner_lock:
        try:
            job = state.runner.submit(spec)
        except JobConflict as e:
            raise HTTPException(status_code=409, detail=str(e)) from None
    return job.to_dict()


@router.get("/local")
def local(request: Request) -> dict:
    """{"checkpoints": [local_checkpoints() entries], "jobs": [checkpoint pull jobs, newest first]}. Local only."""
    with request.app.state.runner_lock:
        jobs = _pull_jobs(request)
    return {"checkpoints": checkpoint_sync.local_checkpoints(request.app.state.data_base), "jobs": jobs}


@router.delete("/local/{run}/{step}")
def delete_local(run: str, step: int, request: Request,
                 which: Literal["copy", "partial"] = Query(default="copy")) -> dict:
    """Archive this machine's copy (or staged pull) under data/trash/checkpoints/. The GPU host is untouched."""
    state = request.app.state
    with state.runner_lock:
        active = [j for j in state.runner.refresh(kind=JobKind.CHECKPOINT_PULL)
                  if j.spec.kind == JobKind.CHECKPOINT_PULL and j.is_active()]
        if active:
            raise HTTPException(status_code=409, detail=f"Checkpoint pull {active[0].id} is running; "
                                                        "stop it or wait for it to finish first")
        try:
            return checkpoint_sync.archive_local(run, step, state.data_base, which)
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e)) from None
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from None
        except OSError as e:
            raise HTTPException(status_code=503, detail=f"Cannot archive the checkpoint: {e}") from None
