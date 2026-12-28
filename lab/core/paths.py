"""The data/ layout, as code.

This is the only place that spells out where things live under data/. lab
calls these functions; research scripts receive the resulting paths as
arguments (they never import lab). Same layout on both machines.

    data/
      raw/         LeRobot recordings straight from lerobot-record
      datasets/    converted, validated training sets
      norm_stats/  per-dataset normalisation statistics
      runs/        one dir per training run: config, metrics.jsonl, checkpoints
      checkpoints/ checkpoints pulled from the GPU host: <run>/<step>/ (immutable),
                   .incoming/<run>/<step>/ while a pull is staged
      rollouts/    policy executions on the real robot (append-only)
      jobs/        runner ledger (jobs.jsonl)
      logs/        captured stdout/stderr, one file per job
      locks/       hardware.lock: which process holds the SO-101 arms
      cache/       derived, rebuildable data, e.g. manifests/ (dataset fingerprints)
"""

from __future__ import annotations

from pathlib import Path

from robot.config import data_root

SUBDIRS = (
    "raw",
    "datasets",
    "norm_stats",
    "runs",
    "checkpoints",
    "rollouts",
    "jobs",
    "logs",
    "locks",
)


def root(base: Path | None = None) -> Path:
    """data/ root. `base` overrides the configured root (tests, one-off scripts)."""
    return base if base is not None else data_root()


def raw_dir(base: Path | None = None) -> Path:
    return root(base) / "raw"


def datasets_dir(base: Path | None = None) -> Path:
    return root(base) / "datasets"


def norm_stats_dir(base: Path | None = None) -> Path:
    return root(base) / "norm_stats"


def runs_dir(base: Path | None = None) -> Path:
    return root(base) / "runs"


def rollouts_dir(base: Path | None = None) -> Path:
    return root(base) / "rollouts"


def jobs_dir(base: Path | None = None) -> Path:
    return root(base) / "jobs"


def logs_dir(base: Path | None = None) -> Path:
    return root(base) / "logs"


def locks_dir(base: Path | None = None) -> Path:
    return root(base) / "locks"


def hardware_lock(base: Path | None = None) -> Path:
    return locks_dir(base) / "hardware.lock"


def jobs_ledger(base: Path | None = None) -> Path:
    return jobs_dir(base) / "jobs.jsonl"


def job_log(job_id: str, base: Path | None = None) -> Path:
    return logs_dir(base) / f"{job_id}.log"


def run_dir(run_id: str, base: Path | None = None) -> Path:
    return runs_dir(base) / run_id


def fake_runs_dir(base: Path | None = None) -> Path:
    """Fake training runs on this machine; real runs live on the GPU host."""
    return root(base) / "fake" / "runs"


def dataset_dir(name: str, base: Path | None = None) -> Path:
    return datasets_dir(base) / name


# examples
def ensure_dirs(base: Path | None = None) -> Path:
    """Create the whole layout. Called once at server start; idempotent."""
    r = root(base)
    for sub in SUBDIRS:
        (r / sub).mkdir(parents=True, exist_ok=True)
    return r


def manifest_cache(backend: str, name: str, base: Path | None = None) -> Path:
    """Cached dataset manifest; see lab/core/dataset_manifest.py."""
    return root(base) / "cache" / "manifests" / f"{backend}_{name}.json"


def dataset_trash_dir(base: Path | None = None) -> Path:
    return root(base) / "trash" / "datasets"


def checkpoints_dir(base: Path | None = None) -> Path:
    """Checkpoints pulled from the GPU host; see lab/core/checkpoint_sync.py."""
    return root(base) / "checkpoints"


def checkpoint_dir(run: str, step: int, base: Path | None = None) -> Path:
    """A pulled checkpoint: pretrained_model/ [, training_state/] and checkpoint.manifest.json."""
    return checkpoints_dir(base) / run / str(step)


def checkpoint_incoming_dir(run: str, step: int, base: Path | None = None) -> Path:
    """Staging for a pull of <run>/<step>; kept across interruptions so a retry resumes."""
    return checkpoints_dir(base) / ".incoming" / run / str(step)


def checkpoint_trash_dir(base: Path | None = None) -> Path:
    return root(base) / "trash" / "checkpoints"
