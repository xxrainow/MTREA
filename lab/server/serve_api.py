"""HTTP endpoints for policy server preparation."""

from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from lab.core import serving
from lab.core.executors.ssh import SshExecutor
from lab.core.models import Executor, JobKind
from lab.core.remote import RemoteError, RemoteNotConfigured
from lab.core.runner import JobConflict
from lab.server.remote_api import clear_host_caches, get_catalog, get_remote


router = APIRouter(prefix="/api/serve", tags=["serve"])


class ServeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: Literal["ssh", "local"]
    mode: Literal["real", "hold"]
    # ssh: the run on the GPU host. source_job_id (a local TRAIN job) is still
    # accepted from older clients.
    run: str | None = None
    source_job_id: str | None = None
    dataset_name: str | None = None
    
    
@router.post("/start", status_code=201)
def start(body: ServeBody, request: Request) -> dict:
    remote, _ = get_remote(request)
    state = request.app.state
    # Which runs are still training (live jobs on the host); read before taking the lock.
    catalog = get_catalog(request) if body.target == "ssh" and remote is not None else None

    try:
        with state.runner_lock:
            if body.target == "ssh" and remote is not None:
                executor = state.runner.executors.get(Executor.SSH)

                if executor is None:
                    state.runner.executors[Executor.SSH] = SshExecutor(remote)

                elif executor.remote.config != remote.config:
                    raise ValueError(
                        "GPU host configuration changed; "
                        "restart the lab backend before starting a policy server"
                    )

            job = serving.start(
                **body.model_dump(),
                runner=state.runner,
                remote=remote,
                data_base=state.data_base,
                catalog=catalog,
            )
        clear_host_caches(request)
        return job.to_dict()

    except (ValueError, FileNotFoundError, RemoteNotConfigured) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    except JobConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None

    except (RemoteError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


@router.get("/checkpoints")
def checkpoints(request: Request) -> dict:
    # The local ledger only, no refresh: which runs this machine is still training.
    jobs = request.app.state.runner.store.list()
    return serving.checkpoint_options(get_catalog(request), jobs)

@router.get("/sessions")
def sessions(request: Request) -> list[dict]:
    remote, _ = get_remote(request)
    state = request.app.state

    with state.runner_lock:
        jobs = state.runner.refresh()

    return [
        serving.session_status(job, jobs, remote)
        for job in jobs
        if job.spec.kind == JobKind.SERVE_POLICY
    ]


@router.post("/sessions/{job_id}/tunnel", status_code=201)
def tunnel(job_id: str, request: Request) -> dict:
    remote, _ = get_remote(request)
    state = request.app.state

    try:
        with state.runner_lock:
            job = state.runner.get(job_id)

            if job is None or job.spec.kind != JobKind.SERVE_POLICY:
                raise HTTPException(
                    status_code=404,
                    detail="Policy session not found",
                )

            tunnel_job = serving.start_tunnel(
                job=job,
                runner=state.runner,
                remote=remote,
            )

        return tunnel_job.to_dict()

    except (ValueError, RemoteNotConfigured) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    except JobConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None

    except (RemoteError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
