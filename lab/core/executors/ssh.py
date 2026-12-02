"""Run a job on the GPU host, detached from the ssh session that started it.

    setsid nohup bash -c '<remote_prefix> <cmd>; echo $? > <job>.exit' > <job>.log

The remote shell writes the log and the exit file itself, so the job survives
the lab server, the ssh connection and a laptop going to sleep. setsid makes
the job's PID its process-group id, so stop() signals python and lerobot
together. Every command is built through lab.core.remote and runs through its
transport; tests swap in LocalTransport, which runs the same shell locally.

Unreachable is not failed: a RemoteError propagates to the runner, which
leaves the job's status as it was.

GPU jobs (TRAIN, NORM_STATS, SERVE_POLICY) start under the host's GPU lock: one
remote command runs lab/core/host_jobs.py, which takes <data_dir>/locks/gpu.lock,
refuses if a live recorded job or an unrecorded GPU process holds the GPU, and
otherwise runs the same command as above and writes <logs>/<job>.job.json. The
lock is on the host, so it holds across every lab machine pointed at it.
"""

from __future__ import annotations

import json
import posixpath
import re
import shlex
import socket
from pathlib import Path
from typing import Optional

from lab.core.executors.base import BaseExecutor, GpuBusy, read_local_log
from lab.core.host_jobs import BUSY_EXIT, GPU_KINDS
from lab.core.models import JobKind, JobSpec
from lab.core.remote import HOST_JOBS_SCRIPT, Remote, RemoteError

JOB_ID = re.compile(r"[A-Za-z0-9_.-]+")
STOP_GRACE_S = 20.0  # train.py forwards SIGTERM to lerobot, then writes its files and prunes


class SshExecutor(BaseExecutor):
    # The runner passes git_commit to start(), for the host's job record.
    records_jobs = True

    def __init__(self, remote: Remote):
        self.remote = remote

    def _files(self, job_id: str | None) -> tuple[str, str]:
        if job_id is None or not JOB_ID.fullmatch(job_id):
            raise ValueError(f"invalid job id {job_id!r}")
        logs = self.remote.remote_logs_dir()
        return posixpath.join(logs, f"{job_id}.log"), posixpath.join(logs, f"{job_id}.exit")

    def _run(self, command: str, what: str, timeout: float = 60) -> str:
        cp = self.remote.transport.run(command, timeout=timeout)
        if cp.returncode != 0:
            err = cp.stderr.decode("utf-8", "replace").strip().splitlines()
            tail = err[-1] if err else "no message"
            if cp.returncode == 255:
                raise RemoteError(f"cannot reach {self.remote.label}: {tail}")
            raise RemoteError(f"{what} failed on {self.remote.label} (exit {cp.returncode}): {tail}")
        return cp.stdout.decode("utf-8", "replace")

    def _spawn(self, spec: JobSpec, job_id: str) -> str:
        log, exit_file = self._files(job_id)
        q = shlex.quote
        # The subshell keeps a command that calls `exit` from skipping the
        # exit file. Written then renamed, so a reader never sees it empty.
        inner = (f"( {self.remote.remote_prefix()} {spec.cmd} ); "
                 f"echo $? > {q(exit_file)}.tmp && mv -f {q(exit_file)}.tmp {q(exit_file)}")
        # `;`, not `&&`, before the background job: `a && b &` would background
        # a subshell and $! would be its PID instead of the job's.
        return (f"mkdir -p {q(self.remote.remote_logs_dir())} || exit 1; "
                f"setsid nohup bash -c {q(inner)} > {q(log)} 2>&1 < /dev/null & echo $!")

    def start(self, spec: JobSpec, log_path: Path, *, git_commit: Optional[str] = None) -> int:
        job_id = log_path.stem
        command = self._spawn(spec, job_id)
        if spec.kind.value in GPU_KINDS:
            pid = self._start_locked(spec, job_id, command, git_commit)
        else:
            out = self._run(command, "start job", timeout=30)
            try:
                pid = int(out.strip().splitlines()[-1])
            except (IndexError, ValueError):
                raise RemoteError(f"start job: no PID from {self.remote.label}: {out.strip()!r}") from None
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.touch()
        return pid

    def _start_locked(self, spec: JobSpec, job_id: str, command: str, git_commit: Optional[str]) -> int:
        """Check the GPU and start under <data_dir>/locks/gpu.lock, in one round trip. Raises GpuBusy."""
        payload = {
            "job_id": job_id, "kind": spec.kind.value, "shell": command, "label": spec.label,
            "logs_dir": self.remote.remote_logs_dir(), "locks_dir": self.remote.remote_locks_dir(),
            # The lab machine's name and nothing else about it.
            "origin": socket.gethostname(), "git_commit": git_commit,
        }
        if spec.kind == JobKind.SERVE_POLICY:
            payload["session_dir"] = spec.run_dir
            payload["run_name"] = spec.metadata.get("run_name")
        else:
            payload["run_dir"] = spec.run_dir
        # In the script, not argv: a start waiting for the lock must not look like a GPU process.
        call = f"raise SystemExit(start(json.loads({json.dumps(payload)!r})))"
        script = HOST_JOBS_SCRIPT + b"\n" + call.encode() + b"\n"
        cp = self.remote.transport.run(f"{shlex.quote(self.remote.config.python)} -", input=script, timeout=60)
        out = cp.stdout.decode("utf-8", "replace").strip().splitlines()
        try:
            answer = json.loads(out[-1]) if out else {}
        except ValueError:
            answer = {}
        if not isinstance(answer, dict):
            answer = {}
        if cp.returncode == BUSY_EXIT and answer.get("status") == "busy":
            holders = answer.get("holders")
            raise GpuBusy([h for h in holders if isinstance(h, dict)] if isinstance(holders, list) else [])
        if cp.returncode != 0 or answer.get("status") != "started" or type(answer.get("pid")) is not int:
            err = cp.stderr.decode("utf-8", "replace").strip().splitlines()
            tail = err[-1] if err else answer.get("message") or "no message"
            if cp.returncode == 255:
                raise RemoteError(f"cannot reach {self.remote.label}: {tail}")
            raise RemoteError(f"start job failed on {self.remote.label} (exit {cp.returncode}): {tail}")
        return answer["pid"]

    def _state(self, pid: int, job_id: str | None) -> tuple[str, int | None]:
        """("running" | "exited" | "gone", exit code if exited)."""
        _, exit_file = self._files(job_id)
        q = shlex.quote(exit_file)
        # Not `kill -0`: a container's PID 1 may never reap orphans, and a
        # zombie still answers kill -0.
        out = self._run(f"if [ -f {q} ]; then echo exited; cat {q}; "
                        f"elif ps -o stat= -p {int(pid)} | grep -qv '^Z'; then echo running; else echo gone; fi",
                        "job status").split()
        if out and out[0] == "exited":
            try:
                return "exited", int(out[1])
            except (IndexError, ValueError):
                return "exited", None
        return (out[0] if out else "gone"), None

    def is_running(self, pid: int, job_id: str | None = None) -> bool:
        return self._state(pid, job_id)[0] == "running"

    def exit_code(self, pid: int, job_id: str | None = None) -> int | None:
        # Gone without an exit file (container restart, SIGKILL): None, and the
        # runner records UNKNOWN.
        return self._state(pid, job_id)[1]

    def stop(self, pid: int, grace_s: float = STOP_GRACE_S, job_id: str | None = None) -> None:
        group = f"-{int(pid)}"
        ticks = max(1, int(grace_s / 0.5))
        # Zombies do not count as alive. `ps -g` selects by session; setsid
        # made the session id equal to the group id.
        alive = f"ps -o stat= -g {int(pid)} | grep -qv '^Z'"
        # `kill -s SIG --`: dash (sh on Debian/Ubuntu) rejects `kill -TERM -- -pgid`.
        self._run(f"kill -s TERM -- {group} 2>/dev/null || exit 0; "
                  f"for i in $(seq {ticks}); do {alive} || exit 0; sleep 0.5; done; "
                  f"kill -s KILL -- {group} 2>/dev/null; exit 0",
                  "stop job", timeout=grace_s + 30)

    def read_log(self, job_id: str, log_path: Path, tail_lines: int | None = None) -> str:
        """The remote log's tail, also kept at log_path; the local copy if unreachable."""
        log, _ = self._files(job_id)
        q = shlex.quote(log)
        read = f"cat {q}" if tail_lines is None else f"tail -n {int(tail_lines)} {q}"
        try:
            text = self._run(f"if [ -f {q} ]; then {read}; fi", "read log")
        except RemoteError:
            return read_local_log(log_path, tail_lines)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(text, encoding="utf-8")
        return text.rstrip("\n")
