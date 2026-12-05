import posixpath
import uuid
import sys
import os
import shlex
import subprocess
import json

from lab.core.datasets import dataset_root
from robot.config import FPS, POLICY_SERVER_PORT

from pathlib import Path, PurePosixPath

from lab.core import training
from lab.core.catalog import Catalog
from lab.core.models import Executor, Job, JobKind, JobSpec, JobStatus
from lab.core.remote import Remote, RemoteError
from lab.core.runner import Runner


def command(argv: list[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)

def checkpoint_path(run_dir: str, entry: object) -> dict | None:
    """{"step", "path", "dir"} of one checkpoints.json entry, or None if its step or path is invalid.

    checkpoints.json comes from the host and is data: an absolute path, "..", a
    backslash, or anything that normalizes outside the run directory is refused.
    dir is the checkpoint's step directory on the host.
    """
    if not isinstance(entry, dict):
        return None
    path, step = entry.get("path"), entry.get("step")
    if not isinstance(path, str) or not path or "\\" in path or isinstance(step, bool) or not isinstance(step, int):
        return None
    if step < 0:
        return None
    relative = PurePosixPath(path)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    step_dir = posixpath.normpath(posixpath.join(run_dir, str(relative)))
    if not step_dir.startswith(run_dir.rstrip("/") + "/"):
        return None
    return {"step": step, "path": str(relative), "dir": step_dir}


def last_checkpoint(run_dir: str, checkpoints: object) -> dict | None:
    """The complete `last` entry of checkpoints.json with its path checked to stay inside run_dir."""
    entries = checkpoints.get("checkpoints") if isinstance(checkpoints, dict) else None
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or not entry.get("last") or not entry.get("complete"):
            continue
        checked = checkpoint_path(run_dir, entry)
        if checked is None:
            continue
        return {"step": checked["step"], "path": checked["path"],
                "checkpoint": posixpath.join(checked["dir"], "pretrained_model")}
    return None


def checkpoint_options(catalog: Catalog, jobs: list[Job] | None = None) -> dict:
    """Last complete checkpoint of every real run on the GPU host, from the catalog.

    Keyed by run name. A run still training (this machine's job is active, or
    a live job on the host trains it) is left out: its `last` is about to move.
    A run whose files say running but whose process is gone ("ended_unknown")
    is offered, marked, since its complete checkpoints will not change.
    """
    if catalog.error:
        return {"checkpoints": [], "errors": [catalog.error]}
    options, errors = [], []
    for run in catalog.runs.values():
        if run.fake:
            continue
        job = training.controlling_job(jobs or [], run.run_dir)
        state = training.live_state(job, run.status, run.result, run.run_dir, catalog)
        if (job is not None and job.is_active()) or state == "running":
            continue
        if "checkpoints.json" in run.errors and run.errors["checkpoints.json"] != "missing":
            errors.append(f"{run.name}: checkpoints.json {run.errors['checkpoints.json']}")
            continue
        last = last_checkpoint(run.run_dir, run.checkpoints)
        if last is None:
            continue
        options.append({"run": run.name, "run_dir": run.run_dir, "job_id": job.id if job else None,
                        "label": run.name + (" (ended without result)" if state == "ended_unknown" else ""),
                        "state": state, "step": last["step"], "path": last["path"],
                        "checkpoint": last["checkpoint"]})
    return {"checkpoints": options, "errors": list(dict.fromkeys(errors))}


def _run_from_job(source_job_id: str, jobs: list[Job], remote: Remote) -> str:
    """Run name of an older request that named a local TRAIN job instead of a run."""
    job = next((j for j in jobs if j.id == source_job_id), None)
    if job is None or job.spec.kind != JobKind.TRAIN or job.spec.executor != Executor.SSH or not job.spec.run_dir:
        raise ValueError("Select a complete last checkpoint from a real GPU training run")
    run_dir = job.spec.run_dir.rstrip("/")
    if posixpath.dirname(run_dir) != remote.remote_runs_dir().rstrip("/"):
        raise ValueError("That training job's run directory is not under the GPU host's runs directory")
    return posixpath.basename(run_dir)


def chosen_checkpoint(run: str, remote: Remote, jobs: list[Job], catalog: Catalog | None = None) -> dict:
    """Re-read the run's files on the host now and pick its last complete checkpoint, or refuse.

    Liveness comes from the catalog's GPU jobs; without them, files saying
    running are taken at their word. The GPU lock refuses the start anyway
    while a training process is alive.
    """
    try:
        reader = training.host_run_dir(remote, run)
    except LookupError:
        raise ValueError(f"Invalid run name {run!r}") from None
    names = ("status.json", "config.json", "result.json", "checkpoints.json")
    wanted = [posixpath.join(reader.path, name) for name in names]
    texts = remote.transport.read_texts(wanted)
    files = {}
    for name, path in zip(names, wanted):
        try:
            files[name] = json.loads(texts[path]) if texts.get(path) is not None else None
        except ValueError:
            raise ValueError(f"{run}: {name} on the GPU host is unreadable") from None
    if files["status.json"] is None and files["config.json"] is None:
        raise ValueError(f"No training run named {run} on the GPU host")
    if any(isinstance(f, dict) and f.get("fake") is True for f in files.values()):
        raise ValueError(f"{run} is a fake run; it has no real checkpoint to serve")
    job = training.controlling_job(jobs, reader.path)
    status = files["status.json"] if isinstance(files["status.json"], dict) else None
    result = files["result.json"] if isinstance(files["result.json"], dict) else None
    state = training.live_state(job, status, result, reader.path, catalog)
    if (job is not None and job.is_active()) or state == "running":
        raise ValueError(f"{run} is still training; serve it after it ends")
    last = last_checkpoint(reader.path, files["checkpoints.json"])
    if last is None:
        raise ValueError(f"{run} has no complete last checkpoint with a valid path in checkpoints.json")
    return {"run": run, "run_dir": reader.path, "job_id": job.id if job else None, **last}


def start(
    *,
    target: str,
    mode: str,
    source_job_id: str | None,
    dataset_name: str | None,
    runner: Runner,
    remote: Remote | None,
    data_base: Path,
    run: str | None = None,
    catalog: Catalog | None = None,
) -> Job:
    """Start a policy server. ssh: `run` names a run on the GPU host (source_job_id,
    a local TRAIN job id, is still accepted from older clients)."""
    if target not in ("ssh", "local"):
        raise ValueError("target must be ssh or local")

    if mode not in ("real", "hold"):
        raise ValueError("mode must be real or hold")

    if target == "local" and mode != "hold":
        raise ValueError(
            "This machine supports fake hold only; "
            "real serving needs the GPU host"
        )

    session = f"serve_{uuid.uuid4().hex}"
    chosen: dict = {}

    if target == "ssh":
        if remote is None:
            raise ValueError("GPU host is not configured")

        remote.config.policy_tunnel_argv()

        jobs = runner.store.list()
        if not run:
            if not source_job_id:
                raise ValueError("Select a complete last checkpoint from a real GPU training run")
            run = _run_from_job(source_job_id, jobs, remote)
        chosen = chosen_checkpoint(run, remote, jobs, catalog)

        checkpoint = chosen["checkpoint"]
        base = remote.config.data_dir
        port = remote.config.policy_port
        session_dir = posixpath.join(base, "rollouts", "serve", session)
        argv = ["bash", "scripts/serve_policy.sh"]

    else:
        if not dataset_name:
            raise ValueError("Select a recorded dataset for fake hold")

        dataset = dataset_root("real", dataset_name, data_base)

        if not (dataset / "meta" / "info.json").is_file():
            raise ValueError("The recorded dataset has no meta/info.json")

        base = str(data_base / "fake")
        checkpoint = str(Path(base) / "serving-feature-only")
        port = POLICY_SERVER_PORT
        session_dir = str(
            Path(base) / "rollouts" / "serve" / session
        )

        argv = [
            sys.executable,
            "-m",
            "research.serve_policy",
            f"--dataset-root={dataset}",
        ]
        
    argv += [
        f"--checkpoint={checkpoint}",
        "--host=127.0.0.1",
        f"--port={port}",
        f"--fps={FPS}",
        f"--session={session}",
        f"--data-dir={base}",
    ]

    if mode == "hold":
        argv.append("--fake=hold")
        
    return runner.submit(
        JobSpec(
            kind=JobKind.SERVE_POLICY,
            cmd=(
                shlex.join(argv)
                if target == "ssh"
                else command(argv)
            ),
            executor=(
                Executor.SSH
                if target == "ssh"
                else Executor.LOCAL
            ),
            label=session,
            run_dir=session_dir,
            host=remote.label if target == "ssh" else None,
            metadata={
                "checkpoint": checkpoint,
                "mode": mode,
                "source_job_id": chosen.get("job_id") or source_job_id,
                "run_name": chosen.get("run"),
                "run_dir": chosen.get("run_dir"),
                "checkpoint_step": chosen.get("step"),
                "server_port": port,
            },
        )
    )

def start_tunnel(
    job: Job,
    runner: Runner,
    remote: Remote | None,
) -> Job:
    if (
        job.spec.kind != JobKind.SERVE_POLICY
        or job.spec.executor != Executor.SSH
        or not job.is_active()
    ):
        raise ValueError("A running GPU policy server is required")

    if remote is None or remote.label != job.spec.host:
        raise ValueError(
            "The GPU host configuration does not match this session"
        )

    if remote.config.policy_port != job.spec.metadata.get("server_port"):
        raise ValueError(
            "The policy port changed; stop this session and start a new one"
        )

    argv = remote.config.policy_tunnel_argv()

    return runner.submit(
        JobSpec(
            kind=JobKind.POLICY_TUNNEL,
            cmd=command(argv),
            executor=Executor.LOCAL,
            label=f"Tunnel · {job.spec.label}",
            metadata={
                "server_job_id": job.id,
            },
        )
    )

def read_session_files(job: Job, remote: Remote | None) -> dict:
    if job.spec.kind != JobKind.SERVE_POLICY or not job.spec.run_dir:
        raise ValueError("A policy server job with a session directory is required")

    names = ("status.json", "session.json")

    if job.spec.executor == Executor.SSH:
        if remote is None or remote.label != job.spec.host:
            raise RemoteError("GPU host configuration is missing or changed")

        paths = [
            posixpath.join(job.spec.run_dir, name)
            for name in names
        ]
        files = remote.transport.read_texts(paths)
        texts = [files.get(path) for path in paths]

    else:
        texts = []
        for name in names:
            path = Path(job.spec.run_dir) / name
            text = (
                path.read_text(encoding="utf-8")
                if path.is_file()
                else None
            )
            texts.append(text)

    return {
        name: json.loads(text) if text is not None else None
        for name, text in zip(names, texts)
    }


def session_state(job: Job, status: dict | None) -> str:
    recorded = status.get("status") if status else None

    if job.is_active():
        return recorded or "starting"

    if job.status == JobStatus.STOPPED:
        return "stopped"

    if job.status == JobStatus.FAILED:
        return "failed"

    if recorded in ("stopped", "failed"):
        return recorded

    return "ended_unknown"

def session_status(
    job: Job,
    jobs: list[Job],
    remote: Remote | None,
) -> dict:
    status = None
    session = None
    unreachable = job.unreachable
    read_error = None

    try:
        files = read_session_files(job, remote)
        status = files["status.json"]
        session = files["session.json"]
    except RemoteError as exc:
        unreachable = str(exc)
    except (OSError, ValueError) as exc:
        read_error = str(exc)

    tunnel = next(
        (
            item
            for item in jobs
            if item.spec.kind == JobKind.POLICY_TUNNEL
            and item.spec.metadata.get("server_job_id") == job.id
        ),
        None,
    )

    return {
        "job": job.to_dict(),
        "state": session_state(job, status),
        "status": status,
        "session": session,
        "unreachable": unreachable,
        "read_error": read_error,
        "tunnel": tunnel.to_dict() if tunnel else None,
    }
