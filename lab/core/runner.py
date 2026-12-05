"""Submit, watch and stop long-running jobs (train, norm_stats, serve_policy, ...).

The runner never imports research/. It only builds a command line, hands it to
an executor, and records what happened. A person can paste the same command
into a terminal and get the same run — that is the reproducibility contract.
"""

from __future__ import annotations

import subprocess
import uuid
from datetime import datetime
from pathlib import Path

from lab.core import paths
from lab.core.executors.base import BaseExecutor, GpuBusy, read_local_log
from lab.core.models import Executor, Job, JobKind, JobSpec, JobStatus
from lab.core.remote import RemoteError
from lab.core.store import JobStore
from robot.rollout_commands import submit_command


class JobConflict(RuntimeError):
    """A job of this kind is already active (one GPU, one policy server)."""


# Kinds that must not overlap with themselves. Train and norm_stats also
# compete for the single GPU, so they exclude each other. For GPU jobs on the
# GPU host this is only a fast first check against this machine's ledger: the
# host's GPU lock (lab/core/host_jobs.py) is the authority across machines. One dataset sync at
# a time keeps the GPU host's .incoming/ free of concurrent writers. A checkpoint pull is
# the reverse transfer: one big transfer on this machine at a time, sync or pull. It is not
# a GPU job and never takes the host's GPU lock.
_EXCLUSIVE: dict[JobKind, set[JobKind]] = {
    JobKind.TRAIN: {
        JobKind.TRAIN, JobKind.NORM_STATS, JobKind.SERVE_POLICY,
    },
    JobKind.NORM_STATS: {
        JobKind.TRAIN, JobKind.NORM_STATS, JobKind.SERVE_POLICY,
    },
    JobKind.SERVE_POLICY: {
        JobKind.TRAIN, JobKind.NORM_STATS, JobKind.SERVE_POLICY,
    },
    JobKind.POLICY_TUNNEL: {JobKind.POLICY_TUNNEL},
    JobKind.SYNC: {JobKind.SYNC, JobKind.CHECKPOINT_PULL},
    JobKind.CHECKPOINT_PULL: {JobKind.CHECKPOINT_PULL, JobKind.SYNC},
    JobKind.MERGE: {JobKind.MERGE, JobKind.EDIT},
    JobKind.EDIT: {JobKind.EDIT, JobKind.MERGE},
    JobKind.ROLLOUT: {JobKind.ROLLOUT},
}



class Runner:
    def __init__(
        self,
        store: JobStore,
        executors: dict[Executor, BaseExecutor],
        data_base: Path | None = None,
        repo_root: Path | None = None,
    ):
        self.store = store
        self.executors = executors
        self.data_base = data_base
        self.repo_root = repo_root or Path(__file__).resolve().parents[2]

    # --- submit ---

    def submit(self, spec: JobSpec) -> Job:
        self.refresh()
        blocked_by = _EXCLUSIVE.get(spec.kind, set())
        for other in self.active():
            if other.spec.kind in blocked_by:
                raise JobConflict(f"{other.spec.kind.value} job {other.id} is still {other.status.value}")

        job = Job(id=self._new_id(spec), spec=spec, git_commit=self._git_commit())
        job.log_path = str(paths.job_log(job.id, self.data_base))
        executor = self.executors[spec.executor]
        # Executors that write a job record on the host also record the commit.
        extra = {"git_commit": job.git_commit} if getattr(executor, "records_jobs", False) else {}
        try:
            job.pid = executor.start(spec, Path(job.log_path), **extra)
        except GpuBusy as e:
            raise JobConflict(str(e)) from None
        job.status = JobStatus.RUNNING
        job.started_at = datetime.now()
        self.store.save(job)
        return job

    # --- watch ---

    def refresh(self, *, kind: JobKind | None = None) -> list[Job]:
        """Poll every active job; persist any state change. Returns all jobs."""
        jobs = self.store.list()
        for job in jobs:
            if kind is not None and job.spec.kind != kind:
                continue
            # Do not change the ledger if the termination result is unknown
            if job.status not in (JobStatus.RUNNING, JobStatus.UNKNOWN):
                continue
            if job.pid is None:               
                continue
            
            # If it is running and has a PID, check whether it is actually running
            executor = self.executors.get(job.spec.executor)
            if executor is None:
                continue
            try:
                if executor.is_running(job.pid, job_id=job.id):
                    continue
                job.exit_code = executor.exit_code(job.pid, job_id=job.id)
            except RemoteError as e:
                # The GPU host did not answer: no evidence either way, so the
                # status stays as recorded. Shown to the UI, never persisted.
                job.unreachable = str(e)
                continue
            
            if job.exit_code is None:
                # Confirmed is_running = False; but don't know the exit_code
                if job.status == JobStatus.UNKNOWN:
                    continue

                job.status = JobStatus.UNKNOWN
            elif job.exit_code == 0:
                job.status = JobStatus.DONE
            else:
                job.status = JobStatus.FAILED

            job.finished_at = datetime.now()
            self.store.save(job)

        by_id = {job.id: job for job in jobs}

        for index, tunnel in enumerate(jobs):
            if kind is not None and kind != JobKind.POLICY_TUNNEL:
                continue
            if (
                tunnel.spec.kind != JobKind.POLICY_TUNNEL
                or not tunnel.is_active()
            ):
                continue

            server_id = tunnel.spec.metadata.get("server_job_id")
            server = by_id.get(server_id)

            if (
                server is not None
                and not server.is_active()
                and not server.unreachable
            ):
                jobs[index] = self.stop(tunnel.id)
        return jobs

    def active(self) -> list[Job]:
        return [j for j in self.store.list() if j.is_active()]

    def get(self, job_id: str) -> Job | None:
        # The refreshed object, not a reload: it carries `unreachable`.
        return next((job for job in self.refresh() if job.id == job_id), None)

    # --- stop ---

    def stop(self, job_id: str) -> Job:
        job = self.store.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if (job.spec.kind == JobKind.ROLLOUT
                and job.status in {JobStatus.QUEUED, JobStatus.RUNNING, JobStatus.UNKNOWN}):
            if not job.spec.run_dir:
                raise JobConflict("Rollout Stop requires a trial command channel")
            try:
                submit_command(Path(job.spec.run_dir), "stop")
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                raise JobConflict(f"Rollout Stop is unavailable: {exc}") from exc
            return job
        if job.spec.kind == JobKind.SERVE_POLICY:
            for tunnel in self.store.list():
                if (
                    tunnel.spec.kind == JobKind.POLICY_TUNNEL
                    and tunnel.is_active()
                    and tunnel.spec.metadata.get("server_job_id") == job.id
                ):
                    self.stop(tunnel.id)      
        if job.status == JobStatus.RUNNING and job.pid is not None:
            self.executors[job.spec.executor].stop(job.pid, job_id=job.id) # stop process by executor
            job.status = JobStatus.STOPPED
            job.finished_at = datetime.now()
            self.store.save(job) # Record the changed job status in the jobs.jsonl file
        return job

    # --- helpers ---

    def read_log(self, job_id: str, tail_lines: int | None = None) -> str:
        job = self.store.get(job_id)
        if job is None or not job.log_path:
            return ""
        executor = self.executors.get(job.spec.executor)
        if executor is None:
            # No executor (e.g. ssh without remote.yaml): whatever copy is here.
            return read_local_log(Path(job.log_path), tail_lines)
        return executor.read_log(job_id, Path(job.log_path), tail_lines)

    @staticmethod
    def _new_id(spec: JobSpec) -> str:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return f"{stamp}-{spec.kind.value}-{uuid.uuid4().hex[:6]}"

    def _git_commit(self) -> str | None:
        try:
            out = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=self.repo_root, capture_output=True, text=True, timeout=5,
            )
            return out.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None
