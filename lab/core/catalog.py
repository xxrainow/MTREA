"""What the GPU host holds: training runs and synced datasets, read in one round trip.

The host's filesystem is the source of truth for durable things on it
(<data_dir>/runs/<name>/ and <data_dir>/datasets/<name>.manifest.json). The
local job ledger only controls processes this machine started. So every
machine pointed at the same host sees the same runs and datasets.

Everything the host returns is data: names are validated here and every path
is rebuilt from remote_runs_dir()/remote_datasets_dir() and a validated name,
never taken from the answer. A RemoteError means "unreachable", which callers
show as such, never as "nothing there".

The catalog also lists who holds the GPU (lab/core/host_jobs.py): live job
records and unrecorded GPU processes. A run is "running" only while one of them
is training it; see training.live_state.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from lab.core.datasets import validate_dataset_name
from lab.core.remote import Remote, RemoteError

RUN_FILES = ("status.json", "config.json", "checkpoints.json", "result.json")
GPU_JOB_KINDS = ("train", "norm_stats", "serve_policy", "unrecorded")
MAX_TEXT = 200


@dataclass
class HostRun:
    name: str
    run_dir: str
    files: dict[str, Optional[Any]]  # RUN_FILES -> parsed JSON object or None
    errors: dict[str, str]  # RUN_FILES -> "missing" | "unreadable: ..."

    @property
    def status(self) -> Optional[dict]:
        return self.files.get("status.json")

    @property
    def config(self) -> Optional[dict]:
        return self.files.get("config.json")

    @property
    def checkpoints(self) -> Optional[dict]:
        return self.files.get("checkpoints.json")

    @property
    def result(self) -> Optional[dict]:
        return self.files.get("result.json")

    @property
    def fake(self) -> bool:
        return any(isinstance(f, dict) and f.get("fake") is True for f in (self.status, self.config, self.result))


@dataclass
class HostDataset:
    name: str
    remote_path: str
    fingerprint: Optional[str]
    synced_at: Optional[str]
    episodes: Optional[int]
    frames: Optional[int]
    fps: Optional[float]
    robot_type: Optional[str]
    cameras: list[str]
    tasks: Optional[list[str]]
    error: Optional[str]

    @property
    def valid(self) -> bool:
        return self.error is None and isinstance(self.fingerprint, str) and bool(self.fingerprint)

    def to_dict(self) -> dict:
        return {"name": self.name, "remote_path": self.remote_path, "fingerprint": self.fingerprint,
                "synced_at": self.synced_at, "episodes": self.episodes, "frames": self.frames, "fps": self.fps,
                "robot_type": self.robot_type, "cameras": self.cameras, "tasks": self.tasks, "error": self.error}


@dataclass
class Catalog:
    host: Optional[str]
    # None when the catalog was read; otherwise why not (not configured, unreachable).
    error: Optional[str] = None
    runs: dict[str, HostRun] = field(default_factory=dict)
    datasets: dict[str, HostDataset] = field(default_factory=dict)
    # Who holds the GPU now; None when the host could not tell (or an older catalog).
    gpu_jobs: Optional[list[dict]] = None

    @property
    def reachable(self) -> bool:
        return self.error is None

    @property
    def gpu_known(self) -> bool:
        return self.error is None and self.gpu_jobs is not None

    def training_live(self, run_dir: str) -> bool:
        """A live job record trains run_dir, or a training process the lab did not record
        exists (it might be training this run: it cannot be told apart, so it counts)."""
        for job in self.gpu_jobs or []:
            if job["kind"] == "unrecorded" and _TRAIN_COMMAND.search(job.get("cmd") or ""):
                return True
            if job["kind"] in ("train", "norm_stats") and job.get("run_dir") == run_dir.rstrip("/"):
                return True
        return False

    def run_by_dir(self, run_dir: str) -> Optional[HostRun]:
        name = posixpath.basename(run_dir.rstrip("/"))
        run = self.runs.get(name)
        return run if run is not None and run.run_dir == run_dir.rstrip("/") else None


_TRAIN_COMMAND = re.compile(r"research[./]train(\.py)?(\s|$)|scripts/train\.sh(\s|$)")


def _name(value: Any) -> Optional[str]:
    try:
        return validate_dataset_name(value)
    except ValueError:
        return None


def _int(value: Any) -> Optional[int]:
    return value if type(value) is int and value >= 0 else None


def _str(value: Any) -> Optional[str]:
    return value if isinstance(value, str) else None


def _runs(remote: Remote, raw: Any) -> dict[str, HostRun]:
    out: dict[str, HostRun] = {}
    for entry in raw if isinstance(raw, list) else []:
        name = _name(entry.get("name")) if isinstance(entry, dict) else None
        if name is None or name in out:
            continue
        files_raw = entry.get("files") if isinstance(entry.get("files"), dict) else {}
        errors_raw = entry.get("errors") if isinstance(entry.get("errors"), dict) else {}
        files, errors = {}, {}
        for f in RUN_FILES:
            value = files_raw.get(f)
            files[f] = value if isinstance(value, dict) else None
            if isinstance(errors_raw.get(f), str):
                errors[f] = errors_raw[f]
            elif value is not None and files[f] is None:
                errors[f] = "unreadable: expected a JSON object"
        out[name] = HostRun(name, posixpath.join(remote.remote_runs_dir(), name), files, errors)
    return out


def _datasets(remote: Remote, raw: Any) -> dict[str, HostDataset]:
    out: dict[str, HostDataset] = {}
    for entry in raw if isinstance(raw, list) else []:
        name = _name(entry.get("name")) if isinstance(entry, dict) else None
        if name is None or name in out:
            continue
        manifest = entry.get("manifest") if isinstance(entry.get("manifest"), dict) else {}
        info = entry.get("info") if isinstance(entry.get("info"), dict) else {}
        tasks = manifest.get("tasks") if isinstance(manifest.get("tasks"), list) else entry.get("tasks")
        cameras = info.get("cameras")
        fps = info.get("fps")
        error = _str(entry.get("error"))
        fingerprint = _str(manifest.get("fingerprint"))
        if error is None and not fingerprint:
            error = "the manifest has no fingerprint"
        out[name] = HostDataset(
            name=name, remote_path=remote.remote_dataset_root(name), fingerprint=fingerprint,
            synced_at=_str(manifest.get("synced_at")),
            episodes=_int(manifest.get("episodes")) if _int(manifest.get("episodes")) is not None
            else _int(info.get("total_episodes")),
            frames=_int(manifest.get("frames")) if _int(manifest.get("frames")) is not None
            else _int(info.get("total_frames")),
            fps=float(fps) if type(fps) in (int, float) and fps > 0 else None,
            robot_type=_str(info.get("robot_type")),
            cameras=[c for c in cameras if isinstance(c, str)] if isinstance(cameras, list) else [],
            tasks=[t for t in tasks if isinstance(t, str)] if isinstance(tasks, list) else None,
            error=error,
        )
    return out


def _gpu_jobs(remote: Remote, raw: Any) -> Optional[list[dict]]:
    """Holders of the GPU as the host reported them, validated. Paths only when inside runs/."""
    if not isinstance(raw, list):
        return None
    out = []
    for entry in raw[:100]:
        if not isinstance(entry, dict) or entry.get("kind") not in GPU_JOB_KINDS:
            continue
        pid = entry.get("pid")
        job = {"kind": entry["kind"], "pid": pid if type(pid) is int and pid > 0 else None}
        for key in ("job_id", "label", "run_name", "origin", "started_at", "cmd"):
            value = entry.get(key)
            job[key] = value[:MAX_TEXT] if isinstance(value, str) else None
        run_dir, name = entry.get("run_dir"), None
        if isinstance(run_dir, str) and posixpath.dirname(run_dir.rstrip("/")) == remote.remote_runs_dir().rstrip("/"):
            name = _name(posixpath.basename(run_dir.rstrip("/")))
        job["run_dir"] = posixpath.join(remote.remote_runs_dir(), name) if name else None
        job["run"] = name
        out.append(job)
    return out


def read_catalog(remote: Optional[Remote], not_configured: str = "") -> Catalog:
    """One round trip to the host. Never raises for an unreachable host: Catalog.error says why."""
    if remote is None:
        return Catalog(host=None, error=f"GPU host not configured{': ' + not_configured if not_configured else ''}")
    try:
        raw = remote.transport.catalog(remote.remote_runs_dir(), remote.remote_datasets_dir(),
                                       remote.remote_logs_dir())
    except RemoteError as e:
        return Catalog(host=remote.label, error=str(e))
    return Catalog(host=remote.label, runs=_runs(remote, raw.get("runs")),
                   datasets=_datasets(remote, raw.get("datasets")), gpu_jobs=_gpu_jobs(remote, raw.get("gpu_jobs")))
