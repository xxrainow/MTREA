"""What the GPU host holds: training runs and synced datasets, read in one round trip.

The host's filesystem is the source of truth for durable things on it
(<data_dir>/runs/<name>/ and <data_dir>/datasets/<name>.manifest.json). The
local job ledger only controls processes this machine started. So every
machine pointed at the same host sees the same runs and datasets.

Everything the host returns is data: names are validated here and every path
is rebuilt from remote_runs_dir()/remote_datasets_dir() and a validated name,
never taken from the answer. A RemoteError means "unreachable", which callers
show as such, never as "nothing there".
"""

from __future__ import annotations

import posixpath
from dataclasses import dataclass, field
from typing import Any, Optional

from lab.core.datasets import validate_dataset_name
from lab.core.remote import Remote, RemoteError

RUN_FILES = ("status.json", "config.json", "checkpoints.json", "result.json")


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

    @property
    def reachable(self) -> bool:
        return self.error is None

    def run_by_dir(self, run_dir: str) -> Optional[HostRun]:
        name = posixpath.basename(run_dir.rstrip("/"))
        run = self.runs.get(name)
        return run if run is not None and run.run_dir == run_dir.rstrip("/") else None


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


def read_catalog(remote: Optional[Remote], not_configured: str = "") -> Catalog:
    """One round trip to the host. Never raises for an unreachable host: Catalog.error says why."""
    if remote is None:
        return Catalog(host=None, error=f"GPU host not configured{': ' + not_configured if not_configured else ''}")
    try:
        raw = remote.transport.catalog(remote.remote_runs_dir(), remote.remote_datasets_dir())
    except RemoteError as e:
        return Catalog(host=remote.label, error=str(e))
    return Catalog(host=remote.label, runs=_runs(remote, raw.get("runs")),
                   datasets=_datasets(remote, raw.get("datasets")))
