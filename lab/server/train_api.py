"""Training from the Train page. Delegates to lab.core.training; stop stays POST /api/jobs/{id}/stop."""

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from lab.core import checkpoint_sync, training
from lab.core.executors.ssh import SshExecutor
from lab.core.models import Executor, Job
from lab.core.remote import RemoteError
from lab.core.runner import JobConflict
from lab.server.remote_api import TtlCache, clear_host_caches, get_catalog, get_remote, remote_status

router = APIRouter(prefix="/api/train", tags=["train"])

RUNS_CACHE_S = 3.0


class DatasetRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    backend: Literal["real", "fake"]
    name: str


class TrainBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: Literal["ssh", "local"]
    fake: bool = False
    dataset: DatasetRef
    run_name: str
    params: dict[str, Any] = Field(default_factory=dict)

    def to_request(self) -> training.TrainRequest:
        return training.TrainRequest(target=self.target, dataset_backend=self.dataset.backend,
                                     dataset_name=self.dataset.name, run_name=self.run_name,
                                     fake=self.fake, params=self.params)


def _spec(request: Request) -> dict:
    try:
        return training.describe(request.app.state.repo_root)
    except Exception as e:  # noqa: BLE001 - surfaced as-is: the form cannot render without it
        raise HTTPException(status_code=500, detail=f"Cannot describe training options: {e}") from None


def _context(request: Request) -> dict:
    remote, why = get_remote(request)
    return {"spec": _spec(request), "remote": remote, "data_base": request.app.state.data_base,
            "repo_root": request.app.state.repo_root, "not_configured": why}


def _train_job(request: Request, job_id: str, refresh: bool) -> Job:
    # Only status needs a fresh job state; each refresh of an ssh job is a round trip.
    runner = request.app.state.runner
    with request.app.state.runner_lock:
        job = runner.get(job_id) if refresh else runner.store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


def _run_dir(request: Request, job: Job) -> training.RunDir:
    remote, _ = get_remote(request)
    try:
        return training.run_dir_of(job, remote)
    except LookupError:
        raise HTTPException(status_code=404, detail="Not a training run") from None
    except RemoteError as e:
        raise HTTPException(status_code=503, detail=str(e)) from None


def _read(request: Request, job_id: str, read, refresh: bool = False):
    job = _train_job(request, job_id, refresh)
    run_dir = _run_dir(request, job)
    try:
        return read(job, run_dir)
    except RemoteError as e:
        raise HTTPException(status_code=503, detail=f"GPU host unreachable: {e}") from None


@router.get("/describe")
def describe(request: Request) -> dict:
    return _spec(request)


@router.get("/targets")
def targets(request: Request) -> dict:
    ssh = remote_status(request)
    return {"local": True, "ssh": {k: ssh[k] for k in ("configured", "reachable", "host", "message")}}


@router.post("/check")
def check(body: TrainBody, request: Request) -> dict:
    try:
        return training.check(body.to_request(), **_context(request))
    except training.TrainError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None


@router.post("/start", status_code=201)
def start(body: TrainBody, request: Request) -> dict:
    context = _context(request)
    state = request.app.state
    remote = context["remote"]
    if body.target == "ssh" and remote is not None and Executor.SSH not in state.runner.executors:
        # remote.yaml was added after the server started.
        state.runner.executors[Executor.SSH] = SshExecutor(remote)
    try:
        job = training.start(body.to_request(), runner=state.runner, lock=state.runner_lock, **context)
    except training.TrainError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    except training.CheckFailed as e:
        raise HTTPException(status_code=409, detail={"message": "Checks failed", **e.result}) from None
    except JobConflict as e:
        raise HTTPException(status_code=409, detail=str(e)) from None
    except RemoteError as e:
        raise HTTPException(status_code=503, detail=f"GPU host unreachable: {e}") from None
    clear_host_caches(request)
    return job.to_dict()


@router.get("/runs")
def runs(request: Request) -> dict:
    """Runs on the GPU host (by run name) merged with this machine's training jobs.

    {"runs": [...], "host": label, "unreachable": why the host's runs are missing, or null}.
    """
    def compute() -> dict:
        with request.app.state.runner_lock:
            jobs = request.app.state.runner.refresh()
        catalog = get_catalog(request)
        runs = training.list_runs(jobs, catalog)
        local = checkpoint_sync.local_index(request.app.state.data_base)
        for run in runs:
            # Checkpoints of this host run already copied to this machine (by fingerprint).
            steps = local.get(run["host_run"], {}) if run["host_run"] else {}
            run["local_checkpoints"] = sum(1 for e in steps.values() if e["state"] == "on_this_machine")
        return {"runs": runs, "host": catalog.host, "unreachable": catalog.error}

    return request.app.state.train_runs_cache.get("runs", compute)


@router.get("/runs/{job_id}/status")
def run_status(job_id: str, request: Request) -> dict:
    return _read(request, job_id, training.run_status, refresh=True)


@router.get("/runs/{job_id}/metrics")
def run_metrics(job_id: str, request: Request, offset: int = Query(default=0, ge=0)) -> dict:
    return _read(request, job_id, lambda job, run_dir: training.read_metrics(run_dir, offset))


@router.get("/runs/{job_id}/checkpoints")
def run_checkpoints(job_id: str, request: Request) -> dict:
    return _read(request, job_id, lambda job, run_dir: {
        "run_dir": job.spec.run_dir, "host": job.spec.host,
        "checkpoints": training.read_json(run_dir, "checkpoints.json")})


@router.get("/runs/{job_id}/config")
def run_config(job_id: str, request: Request) -> dict:
    return _read(request, job_id, lambda job, run_dir: {"config": training.read_json(run_dir, "config.json")})


@router.get("/runs/{job_id}/result")
def run_result(job_id: str, request: Request) -> dict:
    return _read(request, job_id, lambda job, run_dir: {"result": training.read_json(run_dir, "result.json")})


# --- runs on the GPU host, by run name (any machine's runs, read-only) ---

def _host_read(request: Request, name: str, read):
    remote, why = get_remote(request)
    try:
        run_dir = training.host_run_dir(remote, name)
        return read(run_dir)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e).capitalize()) from None
    except RemoteError as e:
        detail = f"GPU host not configured: {why}" if remote is None else f"GPU host unreachable: {e}"
        raise HTTPException(status_code=503, detail=detail) from None


@router.get("/host-runs/{name}/status")
def host_run_status(name: str, request: Request) -> dict:
    remote, _ = get_remote(request)
    jobs = request.app.state.runner.store.list()
    return _host_read(request, name,
                      lambda run_dir: training.host_run_status(remote, name, jobs, get_catalog(request)))


@router.get("/host-runs/{name}/metrics")
def host_run_metrics(name: str, request: Request, offset: int = Query(default=0, ge=0)) -> dict:
    return _host_read(request, name, lambda run_dir: training.read_metrics(run_dir, offset))


@router.get("/host-runs/{name}/checkpoints")
def host_run_checkpoints(name: str, request: Request) -> dict:
    """checkpoints.json as the host wrote it, plus "local": step -> this machine's copy
    (lab.core.checkpoint_sync.local_checkpoints entry), for steps pulled or partially pulled."""
    remote, _ = get_remote(request)
    local = checkpoint_sync.local_index(request.app.state.data_base).get(name, {})
    return _host_read(request, name, lambda run_dir: {
        "run_dir": run_dir.path, "host": remote.label if remote else None,
        "checkpoints": training.read_json(run_dir, "checkpoints.json"),
        "local": {str(step): entry for step, entry in local.items()}})


@router.get("/host-runs/{name}/config")
def host_run_config(name: str, request: Request) -> dict:
    return _host_read(request, name, lambda run_dir: {"config": training.read_json(run_dir, "config.json")})


@router.get("/host-runs/{name}/result")
def host_run_result(name: str, request: Request) -> dict:
    return _host_read(request, name, lambda run_dir: {"result": training.read_json(run_dir, "result.json")})


def runs_cache() -> TtlCache:
    return TtlCache(RUNS_CACHE_S)
