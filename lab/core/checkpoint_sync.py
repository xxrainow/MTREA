"""Copy a training checkpoint from the GPU host to this machine, verified by content fingerprint.

    python -m lab.core.checkpoint_sync --run=<name> --step=<n> [--part=model|full] [--data-base=<data dir>]

The reverse of lab/core/dataset_sync.py, with the same design: stage in
.incoming, verify against a manifest hashed at the source, then move into place;
immutable afterwards. Submitted by lab as a LOCAL JobKind.CHECKPOINT_PULL job,
so the job log, Stop and the Jobs page apply. It is not a GPU job.

Parts: "model" is pretrained_model/ (what serving loads); "full" adds
training_state/, which only the last checkpoint keeps after pruning.

Steps, stopping at the first failure:
1. Read the host's catalog. The run must exist, be real and not be training
   (pruning may delete or slim checkpoints during a copy). Its checkpoints.json
   entry for the step must be complete, with a path inside the run directory.
2. Hash each requested part on the host.
3. A part already here with the same fingerprint is done ("already pulled");
   a different one is refused: pulled checkpoints are immutable, delete the
   local copy first.
4. Check free space for the missing parts (+5%), counting what is staged.
5. Pull each missing part into checkpoints/.incoming/<run>/<step>/<part>
   (rsync, resumable; tar over ssh when either side lacks rsync, or on Windows).
6. Hash the staged copy here; it must equal the host's manifest.
7. Rename it into checkpoints/<run>/<step>/<part>, then write
   checkpoint.manifest.json beside the parts.

stdout carries only parseable lines; everything else goes to stderr:
    STATUS started
    PROGRESS phase=hash|check|transfer|verify percent=<n>
    PULLED fingerprint=<sha256> path=<local dir> already=true|false
    STATUS done|failed|stopped exit=<code>
Exit codes: 0 pulled or already pulled, 1 failed (unreachable, verify
mismatch), 2 refused (live run, bad entry, different local copy, no space),
143 stopped. A stopped pull resumes from .incoming on the next run.

The fingerprint of a checkpoint is that of its parts' files listed together
as "<part>/<relpath>": what dataset_manifest would compute for the step
directory without checkpoint.manifest.json.
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import shlex
import shutil
import signal
import subprocess
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from lab.core import dataset_manifest, paths, training
from lab.core.catalog import Catalog, read_catalog
from lab.core.dataset_sync import _differences, _err, _git_commit, _Progress, _say
from lab.core.datasets import validate_dataset_name
from lab.core.models import Job
from lab.core.remote import Remote, RemoteError, RemoteNotConfigured, TransferStopped, load_remote
from lab.core.serving import checkpoint_path
from lab.core.store import JobStore

PARTS: dict[str, tuple[str, ...]] = {"model": ("pretrained_model",), "full": ("pretrained_model", "training_state")}
PART_DIRS = ("pretrained_model", "training_state")
MANIFEST_NAME = "checkpoint.manifest.json"
# In the staging step directory: what the host said each part holds, for the UI's size.
PULL_STATE = "pull.json"
SPACE_MARGIN = 0.05
MANIFEST_SCHEMA_VERSION = 1
# config.json values copied into the local manifest (research/train.py's args, by name).
CONFIG_KEYS = ("method", "seed", "dataset", "dataset_root", "base", "steps", "batch_size")


class NotPullable(RuntimeError):
    """The checkpoint cannot be pulled now; the message is for the user."""


@dataclass(frozen=True)
class Source:
    run: str
    step: int
    part: str
    parts: tuple[str, ...]
    run_dir: str  # on the host
    step_dir: str  # on the host, checked to be inside run_dir
    path: str  # relative to run_dir, as in checkpoints.json
    state: str
    config: Optional[dict]


def validate_step(step: Any) -> int:
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"invalid step {step!r}")
    return step


def validate_part(part: Any) -> str:
    if part not in PARTS:
        raise ValueError(f"part must be one of {sorted(PARTS)}")
    return part


def find_entry(run_dir: str, checkpoints: Any, step: int) -> dict:
    """The checkpoints.json entry for `step`, path-checked like serving.last_checkpoint. Raises NotPullable."""
    entries = checkpoints.get("checkpoints") if isinstance(checkpoints, dict) else None
    if not isinstance(entries, list):
        raise NotPullable("the run has no readable checkpoints.json")
    entry = next((e for e in entries if isinstance(e, dict) and type(e.get("step")) is int and e["step"] == step),
                 None)
    if entry is None:
        raise NotPullable(f"step {step} is not in checkpoints.json (pruned or never saved)")
    checked = checkpoint_path(run_dir, entry)
    if checked is None:
        raise NotPullable(f"checkpoints.json gives step {step} an invalid path; it must be relative and stay "
                          "inside the run directory")
    if entry.get("complete") is not True:
        raise NotPullable(f"step {step} is not complete (still being written, or cut off)")
    return {**checked, "has_training_state": entry.get("has_training_state") is True}


def resolve_source(catalog: Catalog, run: str, step: int, part: str, jobs: list[Job]) -> Source:
    """Check a pull request against the host's catalog. Raises NotPullable, ValueError, or RemoteError if unread."""
    validate_dataset_name(run)
    validate_step(step)
    validate_part(part)
    if catalog.error:
        raise RemoteError(catalog.error)
    host_run = catalog.runs.get(run)
    if host_run is None:
        raise NotPullable(f"no training run named {run} on the GPU host")
    if host_run.fake:
        raise NotPullable(f"{run} is a fake run; its checkpoint files are placeholders")
    error = host_run.errors.get("checkpoints.json")
    if error and error != "missing":
        raise NotPullable(f"{run}: checkpoints.json {error}")
    job = training.controlling_job(jobs, host_run.run_dir)
    state = training.live_state(job, host_run.status, host_run.result, host_run.run_dir, catalog)
    if (job is not None and job.is_active()) or state == "running":
        raise NotPullable(f"{run} is still training: pruning may delete or slim its checkpoints during a copy. "
                          "Pull after it ends.")
    entry = find_entry(host_run.run_dir, host_run.checkpoints, step)
    if part == "full" and not entry["has_training_state"]:
        raise NotPullable(f"step {step} has weights only (its training state was pruned); pull the model part")
    return Source(run=run, step=step, part=part, parts=PARTS[part], run_dir=host_run.run_dir,
                  step_dir=entry["dir"], path=entry["path"], state=state, config=host_run.config)


# --- local copies ---

def _read_json(path: Path) -> Optional[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, value: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _tree_bytes(root: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
            except OSError:
                pass
    return total


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _step_dirs(parent: Path):
    """(name, step, dir) of valid <run>/<step> directories under parent; symlinks skipped."""
    if not parent.is_dir():
        return
    for run_dir in sorted(parent.iterdir()):
        try:
            validate_dataset_name(run_dir.name)
        except ValueError:
            continue
        if run_dir.is_symlink() or not run_dir.is_dir():
            continue
        for step_dir in run_dir.iterdir():
            if step_dir.name.isdigit() and str(int(step_dir.name)) == step_dir.name \
                    and not step_dir.is_symlink() and step_dir.is_dir():
                yield run_dir.name, int(step_dir.name), step_dir


def local_checkpoints(data_base: Optional[Path] = None) -> list[dict]:
    """Pulled checkpoints read from their manifests, plus staged (partial, resumable) pulls. Never hashes.

    state: "on_this_machine" (a manifest records a fingerprint) or "partial"
    (only staged, or moved into place without a manifest; a retry resumes or
    adopts it). A complete copy with a staged extra part carries "staging".
    """
    root = paths.checkpoints_dir(data_base)
    out: dict[tuple[str, int], dict] = {}
    for run, step, step_dir in _step_dirs(root):
        record = _read_json(step_dir / MANIFEST_NAME)
        valid = record is not None and isinstance(record.get("fingerprint"), str)
        out[(run, step)] = {
            "run": run, "step": step, "path": str(step_dir),
            "state": "on_this_machine" if valid else "partial",
            "parts": (record.get("parts") if valid else [p for p in PART_DIRS if (step_dir / p).is_dir()]),
            "fingerprint": record.get("fingerprint") if valid else None,
            "total_bytes": record.get("total_bytes") if valid else None,
            "file_count": record.get("file_count") if valid else None,
            "pulled_at": record.get("pulled_at") if valid else None,
            "host": record.get("host") if valid else None,
            "source_path": record.get("source_path") if valid else None,
            "run_config": record.get("run_config") if valid else None,
            "message": None if valid else "moved into place without a manifest; pull again to check and record it",
            "staging": None,
        }
    for run, step, staging in _step_dirs(root / ".incoming"):
        state = _read_json(staging / PULL_STATE) or {}
        expected = state.get("parts") if isinstance(state.get("parts"), dict) else {}
        total = sum(v.get("total_bytes") or 0 for v in expected.values() if isinstance(v, dict)) or None
        staged = {"path": str(staging), "staged_bytes": _tree_bytes(staging) - _size(staging / PULL_STATE),
                  "expected_bytes": total, "part": state.get("part"), "started_at": state.get("started_at")}
        if (run, step) in out:
            out[(run, step)]["staging"] = staged
            continue
        out[(run, step)] = {
            "run": run, "step": step, "path": str(paths.checkpoint_dir(run, step, data_base)), "state": "partial",
            "parts": [], "fingerprint": None, "total_bytes": total, "file_count": None, "pulled_at": None,
            "host": state.get("host"), "source_path": state.get("source_path"), "run_config": None,
            "message": "partial, resumable: pull again to continue", "staging": staged,
        }
    return sorted(out.values(), key=lambda e: (e["run"], -e["step"]))


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def local_index(data_base: Optional[Path] = None) -> dict[str, dict[int, dict]]:
    """run -> step -> local_checkpoints() entry."""
    out: dict[str, dict[int, dict]] = {}
    for entry in local_checkpoints(data_base):
        out.setdefault(entry["run"], {})[entry["step"]] = entry
    return out


def archive_local(run: str, step: int, data_base: Optional[Path] = None, which: str = "copy") -> dict:
    """Move a local copy ("copy") or a staged pull ("partial") to trash/checkpoints/<id>/. Nothing on the host.

    Raises FileNotFoundError or ValueError. The caller makes sure no pull is running.
    """
    validate_dataset_name(run)
    validate_step(step)
    if which not in ("copy", "partial"):
        raise ValueError("which must be copy or partial")
    base = paths.root(data_base).resolve()
    target = (paths.checkpoint_dir if which == "copy" else paths.checkpoint_incoming_dir)(run, step, base)
    if target.is_symlink() or target.parent.is_symlink():
        raise ValueError("Cannot archive a symbolic link")
    if not target.is_dir():
        raise FileNotFoundError(f"No {'local copy' if which == 'copy' else 'staged pull'} of {run} step {step}")
    if not target.resolve().is_relative_to(paths.checkpoints_dir(base).resolve()):
        raise ValueError("Checkpoint path is outside data storage")
    archive_id = uuid.uuid4().hex
    destination = paths.checkpoint_trash_dir(base) / archive_id
    destination.mkdir(parents=True, exist_ok=False)
    _write_json(destination / "manifest.json", {
        "archive_id": archive_id, "run": run, "step": step, "which": which,
        "archived_at": datetime.now(timezone.utc).isoformat(),
        "original_path": str(target.relative_to(base)),
    })
    target.rename(destination / str(step))
    try:
        target.parent.rmdir()  # the run directory, if this was its last step
    except OSError:
        pass
    return {"run": run, "step": step, "which": which, "archive_id": archive_id,
            "archive_location": str(destination.relative_to(base))}


# --- the job ---

def _gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def _part_record(host: dict, source: str, method: str) -> dict:
    return {"fingerprint": host["fingerprint"], "file_count": len(host["files"]), "total_bytes": host["total_bytes"],
            "source_path": source, "method": method, "pulled_at": _now(), "files": host["files"]}


def combined_fingerprint(part_records: dict[str, dict]) -> tuple[str, int, int]:
    """(fingerprint, file count, bytes) of the parts listed together as "<part>/<relpath>"."""
    entries = sorted([f"{part}/{rel}", size, digest]
                     for part, record in part_records.items() for rel, size, digest in record["files"])
    return dataset_manifest.fingerprint(entries), len(entries), sum(e[1] for e in entries)


def _run_config(config: Optional[dict]) -> dict:
    config = config if isinstance(config, dict) else {}
    args = config.get("args") if isinstance(config.get("args"), dict) else {}
    out = {}
    for key in CONFIG_KEYS:
        value = args.get(key, config.get(key))
        if value is None or isinstance(value, (str, int, float, bool)):
            out[key] = value
    for key, name in (("git_commit", "training_git_commit"), ("git_dirty", "training_git_dirty")):
        value = config.get(key)
        out[name] = value if value is None or isinstance(value, (str, bool)) else None
    return out


def _write_record(final: Path, src: Source, remote: Remote, previous: Optional[dict], new: dict[str, dict]) -> dict:
    parts = {**(previous or {}).get("part_manifests", {}), **new}
    parts = {p: parts[p] for p in PART_DIRS if p in parts}
    fingerprint, file_count, total = combined_fingerprint(parts)
    record = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run": src.run,
        "step": src.step,
        "part": "full" if set(PARTS["full"]) <= parts.keys() else "model",
        "parts": list(parts),
        "fingerprint": fingerprint,
        "file_count": file_count,
        "total_bytes": total,
        "host": remote.label,
        "source_path": src.step_dir,
        "checkpoint_path": src.path,
        "pulled_at": (previous or {}).get("pulled_at") or _now(),
        "updated_at": _now(),
        "run_config": _run_config(src.config),
        "git_commit": _git_commit(),
        "part_manifests": parts,
    }
    _write_json(final / MANIFEST_NAME, record)
    return record


def _remove_staging(staging: Path) -> None:
    for path in (staging / PULL_STATE,):
        try:
            path.unlink()
        except OSError:
            pass
    for path in (staging, staging.parent):
        try:
            path.rmdir()
        except OSError:
            return


def pull(run: str, step: int, part: str, remote: Remote, data_base: Optional[Path] = None,
         stopped: Callable[[], bool] = lambda: False, jobs: Optional[list[Job]] = None) -> int:
    """Steps 1-7 of the module docstring. Returns the exit code; prints the protocol lines."""
    base = paths.root(data_base)
    catalog = read_catalog(remote)
    if catalog.error:
        _err(f"error: cannot read the GPU host: {catalog.error}")
        return 1
    if jobs is None:
        jobs = JobStore(paths.jobs_ledger(base)).list()
    try:
        src = resolve_source(catalog, run, step, part, jobs)
    except NotPullable as e:
        _err(f"error: {run} step {step} cannot be pulled: {e}")
        return 2
    final, staging = paths.checkpoint_dir(run, step, base), paths.checkpoint_incoming_dir(run, step, base)
    _err(f"source: {remote.label}:{src.step_dir} ({', '.join(src.parts)})")
    _err(f"destination: {final}")

    hashing = _Progress("hash", stopped)
    hashing.percent(0)
    host: dict[str, dict] = {}
    for i, p in enumerate(src.parts):
        _err(f"hashing on the GPU host: {posixpath.join(src.step_dir, p)}")
        host[p] = remote.transport.manifest(posixpath.join(src.step_dir, p))
        _err(f"  {p}: fingerprint {host[p]['fingerprint']} ({len(host[p]['files'])} files, "
             f"{host[p]['total_bytes']} bytes)")
        hashing.percent((i + 1) * 100 // len(src.parts))

    previous = None
    if (final / MANIFEST_NAME).exists():
        previous = _read_json(final / MANIFEST_NAME)
        if previous is None or not isinstance(previous.get("part_manifests"), dict):
            _err(f"error: {final / MANIFEST_NAME} is unreadable; inspect it, or delete the local copy first")
            return 2
    recorded = (previous or {}).get("part_manifests", {})
    adopted: dict[str, dict] = {}
    needed: list[str] = []
    for p in src.parts:
        theirs = host[p]["fingerprint"]
        if p in recorded:
            mine = recorded[p].get("fingerprint") if isinstance(recorded[p], dict) else None
            if mine == theirs:
                continue
            _err(f"error: {final / p} already holds a different copy (fingerprint {mine}, the GPU host's is "
                 f"{theirs}). Pulled checkpoints are immutable: delete the local copy first.")
            return 2
        if os.path.lexists(final / p):
            # A previous run moved it into place but did not write the manifest.
            _err(f"{final / p} exists without a record; checking it")
            found = dataset_manifest.describe(str(final / p), dataset_manifest.manifest(
                str(final / p), _Progress("verify", stopped).bytes))
            if found["files"] != host[p]["files"] or found["fingerprint"] != theirs:
                _err(f"error: {final / p} exists without a record and differs from the GPU host's copy; "
                     "delete the local copy first")
                return 2
            adopted[p] = _part_record(host[p], posixpath.join(src.step_dir, p), "existing")
            continue
        needed.append(p)

    if not needed:
        record = _write_record(final, src, remote, previous, adopted) if adopted else previous
        assert record is not None
        if not adopted:
            _err(f"already pulled: {final}")
        _say(f"PULLED fingerprint={record['fingerprint']} path={final} already={'false' if adopted else 'true'}")
        return 0

    check = _Progress("check", stopped)
    check.percent(0)
    staging.mkdir(parents=True, exist_ok=True)
    _write_json(staging / PULL_STATE, {
        "run": run, "step": step, "part": part, "host": remote.label, "source_path": src.step_dir,
        "started_at": _now(),
        "parts": {p: {k: host[p][k] for k in ("fingerprint", "total_bytes")} for p in needed}})
    want = sum(host[p]["total_bytes"] for p in needed)
    staged = sum(min(_tree_bytes(staging / p), host[p]["total_bytes"]) for p in needed if (staging / p).is_dir())
    required = int(want * (1 + SPACE_MARGIN)) - staged
    free = shutil.disk_usage(paths.checkpoints_dir(base)).free
    if free < required:
        _err(f"error: not enough free space on this machine: the pull needs {_gb(required)} more "
             f"({_gb(want)} + 5% margin, {_gb(staged)} already staged); {_gb(free)} free for "
             f"{paths.checkpoints_dir(base)}. Nothing was transferred.")
        return 2
    check.percent(100)

    transfer = _Progress("transfer", stopped)
    transfer.percent(0)
    methods: dict[str, str] = {}
    done = 0
    for p in needed:
        size = host[p]["total_bytes"]
        if (staging / p).is_dir():
            _err(f"resuming from {staging / p}")

        def progress(n: int, done=done, size=size) -> None:
            transfer.bytes(done + size * min(100, n) // 100, want)

        methods[p] = remote.transport.pull(posixpath.join(src.step_dir, p), staging / p, size, progress, _err)
        _err(f"{p}: transferred with {methods[p]}")
        done += size
    transfer.percent(100)

    verify = _Progress("verify", stopped)
    verify.percent(0)
    verified = 0
    for p in needed:
        found = dataset_manifest.describe(str(staging / p), dataset_manifest.manifest(
            str(staging / p), lambda d, _t, v=verified: verify.bytes(v + d, want)))
        if found["files"] != host[p]["files"] or found["fingerprint"] != host[p]["fingerprint"]:
            _err(f"error: the copy in {staging / p} does not match the GPU host's "
                 f"{posixpath.join(src.step_dir, p)}; nothing was moved")
            for line in _differences(host[p]["files"], found["files"], where="in the local copy"):
                _err(f"  {line}")
            return 1
        verified += host[p]["total_bytes"]
    verify.percent(100)

    final.mkdir(parents=True, exist_ok=True)
    for p in needed:
        if os.path.lexists(final / p):
            _err(f"error: {final / p} appeared during the pull; nothing more was moved")
            return 1
        os.rename(staging / p, final / p)  # same filesystem: both under checkpoints/
    new = {**adopted, **{p: _part_record(host[p], posixpath.join(src.step_dir, p), methods[p]) for p in needed}}
    record = _write_record(final, src, remote, previous, new)
    _remove_staging(staging)
    _err(f"pulled: {final}")
    _say(f"PULLED fingerprint={record['fingerprint']} path={final} already=false")
    return 0


def pull_command(run: str, step: int, part: str, data_base: Path, remote_config: Optional[Path] = None,
                 transport: str = "ssh") -> str:
    """The JobSpec.cmd for one pull, runnable as-is in this machine's shell."""
    argv = [sys.executable, "-m", "lab.core.checkpoint_sync", f"--run={validate_dataset_name(run)}",
            f"--step={validate_step(step)}", f"--part={validate_part(part)}", f"--data-base={data_base}"]
    if remote_config is not None:
        argv.append(f"--remote-config={remote_config}")
    if transport != "ssh":
        argv.append(f"--transport={transport}")
    # LocalExecutor runs the command through the platform shell.
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)


def _run_name(value: str) -> str:
    try:
        return validate_dataset_name(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid run name {value!r}") from None


def _step(value: str) -> int:
    if not value.isdigit():
        raise argparse.ArgumentTypeError(f"invalid step {value!r}")
    return int(value)


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m lab.core.checkpoint_sync", description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True, type=_run_name, help="run name under <data_dir>/runs on the GPU host")
    p.add_argument("--step", required=True, type=_step, help="checkpoint step, as in checkpoints.json")
    p.add_argument("--part", choices=sorted(PARTS), default="model",
                   help="model: pretrained_model only; full: also training_state")
    p.add_argument("--data-base", type=Path, default=None, help="local data/ root (default: the configured one)")
    p.add_argument("--remote-config", type=Path, default=None, help="default robot/configs/remote.yaml")
    p.add_argument("--transport", choices=["ssh", "local"], default="ssh",
                   help="local: data_dir is a local directory (tests)")
    args = p.parse_args(argv)

    _say("STATUS started")
    try:
        remote = load_remote(args.remote_config, args.transport)
    except RemoteNotConfigured as e:
        _err(f"error: {e}")
        _say("STATUS failed exit=2")
        return 2

    stop = {"requested": False}

    def on_signal(signum, _frame):
        stop["requested"] = True
        remote.transport.terminate()

    previous = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        code = pull(args.run, args.step, args.part, remote, args.data_base, lambda: stop["requested"])
    except TransferStopped:
        code = 143
    except (RemoteError, dataset_manifest.ManifestError, OSError) as e:
        code = 143 if stop["requested"] else 1
        if code == 1:
            _err(f"error: {e}")
    finally:
        for s, h in previous.items():
            signal.signal(s, h)
    if stop["requested"] and code != 0:
        code = 143
    status = {0: "done", 143: "stopped"}.get(code, "failed")
    if status == "stopped":
        _err("stopped; a later pull resumes from .incoming")
    _say(f"STATUS {status} exit={code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
