from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from lab.core.models import JobSpec


class BaseExecutor(ABC):
    """Start a shell command detached from the lab server, then watch it by PID.

    Detached matters: the lab server restarting must not kill a training run.
    stdout+stderr go to `log_path` so the UI can tail the same file whether the
    server was up the whole time or not.

    `job_id` names per-job files on the executing machine (the ssh executor's
    remote log and exit file). The runner always passes it; executors that
    need only the PID ignore it.
    """

    @abstractmethod
    def start(self, spec: JobSpec, log_path: Path) -> int:
        """Launch and return the PID on the executing machine. log_path.stem is the job id."""

    @abstractmethod
    def is_running(self, pid: int, job_id: str | None = None) -> bool: ...

    @abstractmethod
    def exit_code(self, pid: int, job_id: str | None = None) -> int | None:
        """Exit code once finished, if this executor can still know it."""

    @abstractmethod
    def stop(self, pid: int, grace_s: float = 5.0, job_id: str | None = None) -> None:
        """SIGTERM, then SIGKILL after `grace_s` if still alive."""

    def read_log(self, job_id: str, log_path: Path, tail_lines: int | None = None) -> str:
        """The job's captured output; the last `tail_lines` lines if given."""
        return read_local_log(log_path, tail_lines)


def read_local_log(log_path: Path, tail_lines: int | None = None) -> str:
    if not log_path.exists():
        return ""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if tail_lines is None:
        return text
    return "\n".join(text.splitlines()[-tail_lines:])


class GpuBusy(RuntimeError):
    """The GPU host refused a GPU job: another one holds the GPU. `holders` is what the host reported."""

    def __init__(self, holders: list[dict]):
        self.holders = holders
        super().__init__(describe_holders(holders))


def describe_holders(holders: list[dict]) -> str:
    """e.g. "GPU busy: TRAIN h0_pick_s1 started from lab-a at 2026-12-02T01:00:00+00:00"."""
    parts = []
    for h in holders:
        if h.get("kind") == "unrecorded":
            parts.append(f"a GPU process the lab did not start (pid {h.get('pid')}: {h.get('cmd') or '?'})")
            continue
        name = h.get("run_name") or h.get("label") or h.get("job_id") or "?"
        text = f"{str(h.get('kind') or 'job').upper()} {name}"
        if h.get("origin"):
            text += f" started from {h['origin']}"
        if h.get("started_at"):
            text += f" at {h['started_at']}"
        parts.append(text)
    return "GPU busy: " + ("; ".join(parts) if parts else "another job holds the GPU")
