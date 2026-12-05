"""Plain data shapes shared by core, server and (as JSON) web.

Dataclasses only — no behaviour, no I/O, no framework types. server/ turns
these into JSON; core/ passes them around. Keeping them here means a field
added for the UI is the same field the runner writes to data/jobs/.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any


# --- Jobs (anything long-running: train, norm_stats, serve_policy, ...) ---


class JobKind(str, Enum):
    TRAIN = "train"
    NORM_STATS = "norm_stats"
    SERVE_POLICY = "serve_policy"
    POLICY_TUNNEL = "policy_tunnel"
    ROLLOUT = "rollout"
    CONVERT = "convert"
    SYNC = "sync"
    # A checkpoint copied from the GPU host to this machine (lab.core.checkpoint_sync).
    CHECKPOINT_PULL = "checkpoint_pull"
    MERGE = "merge"
    EDIT = "edit"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    STOPPED = "stopped"
    UNKNOWN = "unknown"


class Executor(str, Enum):
    LOCAL = "local"
    SSH = "ssh"


@dataclass(frozen=True)
class JobSpec:
    """What to run. Immutable: the same spec re-submitted must reproduce the run."""

    kind: JobKind
    # The exact shell command line. Reproducibility rule: a person must be able
    # to paste this into a terminal and get the same run (AGENTS.md).
    cmd: str
    executor: Executor = Executor.LOCAL
    # Free-form label for the UI list, e.g. "h0_seed0".
    label: str = ""
    # Working directory on the executing machine. None = repo root there.
    cwd: str | None = None
    # Training: the run directory on the executing machine, where its files live.
    run_dir: str | None = None
    # Remote label (user@host) of an ssh job, for provenance.
    host: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Job:
    """One submitted JobSpec and everything the runner learned about it."""

    id: str
    spec: JobSpec
    status: JobStatus = JobStatus.QUEUED
    # PID on the executing machine (remote PID for ssh jobs).
    pid: int | None = None
    exit_code: int | None = None
    submitted_at: datetime = field(default_factory=datetime.now)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    # Path of the captured stdout/stderr, under data/logs/.
    log_path: str | None = None
    # Git commit the job was submitted from (AGENTS.md: every run is traceable).
    git_commit: str | None = None
    # Set by Runner.refresh when the executor could not be reached; never loaded
    # back from the ledger. A network blip is not a job state.
    unreachable: str | None = None

    def is_active(self) -> bool:
        return self.status in (JobStatus.QUEUED, JobStatus.RUNNING)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("submitted_at", "started_at", "finished_at"):
            if d[k] is not None:
                d[k] = d[k].isoformat()
        d["spec"]["kind"] = self.spec.kind.value
        d["spec"]["executor"] = self.spec.executor.value
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Job":
        spec = JobSpec(
            kind=JobKind(d["spec"]["kind"]),
            cmd=d["spec"]["cmd"],
            executor=Executor(d["spec"].get("executor", "local")),
            label=d["spec"].get("label", ""),
            cwd=d["spec"].get("cwd"),
            run_dir=d["spec"].get("run_dir"),
            host=d["spec"].get("host"),
            metadata=d["spec"].get("metadata", {}),
        )

        def _dt(v: str | None) -> datetime | None:
            return datetime.fromisoformat(v) if v else None

        return cls(
            id=d["id"],
            spec=spec,
            status=JobStatus(d["status"]),
            pid=d.get("pid"),
            exit_code=d.get("exit_code"),
            submitted_at=_dt(d.get("submitted_at")) or datetime.now(),
            started_at=_dt(d.get("started_at")),
            finished_at=_dt(d.get("finished_at")),
            log_path=d.get("log_path"),
            git_commit=d.get("git_commit"),
        )


# --- Status lights (top bar, every page) ---


@dataclass
class RobotStatus:
    connected: bool = False
    follower_port: str | None = None
    leader_port: str | None = None
    cameras_ok: bool = False
    detail: str = ""


@dataclass
class GpuHostStatus:
    reachable: bool = False     # SSH available
    host: str | None = None
    # Whether a training job currently holds the (single) GPU.
    busy: bool = False
    detail: str = ""


@dataclass
class PolicyServerStatus:
    # Probe result on the robot-side tunnel end (127.0.0.1:8765), not the GPU
    # host: if the tunnel is down the arm cannot be driven, whatever the
    # server is doing.
    ready: bool = False     # 8765 respond?
    loading: bool = False   # uploading models?
    checkpoint: str | None = None   # Which checkpoint is up
    detail: str = ""      # "tunnel down" / "server not started" / "loading checkpoint h0_seed0"


@dataclass
class SystemStatus:
    robot: RobotStatus = field(default_factory=RobotStatus)
    gpu: GpuHostStatus = field(default_factory=GpuHostStatus)
    policy_server: PolicyServerStatus = field(default_factory=PolicyServerStatus)


# --- Artifacts the UI lists ---


@dataclass
class DatasetInfo:
    name: str
    path: str
    num_episodes: int = 0
    tasks: list[str] = field(default_factory=list)
    has_norm_stats: bool = False
    validated: bool | None = None  # None = validate.py not run yet


@dataclass
class CheckpointInfo:
    run_id: str
    step: int
    # Path on the GPU host; checkpoints stay remote, only the listing comes over.
    remote_path: str
    recipe: str | None = None


# --- Rollouts (the raw material of eval; append-only, never rewritten) ---


@dataclass
class RolloutRecord:
    id: str
    checkpoint: str  # run_id/step of the evaluated checkpoint
    task: str  # task name from research/collect/tasks/*.yaml
    instruction: str
    success: bool | None  # None until a human marks it
    started_at: datetime
    duration_s: float = 0.0
    video_path: str | None = None
    trajectory_path: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["started_at"] = self.started_at.isoformat()
        return d

@dataclass(frozen=True)
class RolloutConfig:
    server_job_id: str
    instruction: str
    max_relative_target: float
    time_limit_s: float

class RolloutPhase(str, Enum):
    IDLE = "idle"
    CONNECTING = "connecting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ABORTED = "aborted"
    FAILED = "failed"
    
@dataclass(frozen=True)
class RolloutStatus:
    phase: RolloutPhase = RolloutPhase.IDLE
    rollout_id: str | None = None
    server_job_id: str | None = None
    elapsed_s: float = 0.0
    stop_requested: bool = False
    end_reason: str | None = None
    error: str | None = None

# --- Data Collect Feature ---
class CollectionPhase(str, Enum):
    IDLE = "idle"
    STARTING = "starting"
    RECORDING = "recording"
    STOPPING = "stopping"
    VERIFYING = "verifying"
    FINISHED = "finished"
    FAILED = "failed"


@dataclass(frozen=True)
class CollectionStatus:
    phase: CollectionPhase = CollectionPhase.IDLE
    session_index: int | None = None
    error: str | None = None
    stop_requested: bool = False
    backend: str = "real"
    dataset: str | None = None
    instruction: str | None = None
    current_episode: int | None = None
    total_episodes: int = 0
    saved_episodes: int = 0
    episode_phase: str | None = None
    phase_id: str | None = None
    phase_elapsed_s: float = 0.0
    phase_duration_s: float | None = None
    session_elapsed_s: float = 0.0
    camera_names: tuple[str, ...] = ()
    recording_id: str | None = None
    preview_error: str | None = None
