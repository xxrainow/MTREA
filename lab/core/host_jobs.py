"""GPU jobs on the GPU host: who holds the GPU, and starting a job under the host's GPU lock.

Runs on the host, fed on stdin to the configured interpreter like
dataset_manifest.py, so it is stdlib only and imports nothing from lab/.
lab.core.remote prepends it to the catalog script and to the locked start.

A job record is <logs_dir>/<job_id>.job.json, written when the lab starts a
GPU job. A record is never proof of life: it is live only while there is no
<job_id>.exit file and its pid is a non-zombie process whose command line still
names the job (a pid reused after a container restart does not). Processes
running research/train.py or research.serve_policy that no live record
accounts for are reported as "unrecorded" holders, so a job started by hand
(or by an older lab) blocks the GPU too.
"""

import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

JOB_ID = re.compile(r"[A-Za-z0-9_.-]+$")
RECORD_SUFFIX = ".job.json"
MAX_RECORD = 64 << 10
MAX_RECORDS = 500
MAX_CMD = 200
BUSY_EXIT = 75
GPU_KINDS = ("train", "norm_stats", "serve_policy")
# Command lines that put a model on the GPU. --describe/--check only inspect.
GPU_COMMAND = re.compile(r"research[./]train(\.py)?(\s|$)|research[./]serve_policy(\.py)?(\s|$)"
                         r"|scripts/train\.sh(\s|$)|scripts/serve_policy\.sh(\s|$)")
INSPECT_ONLY = re.compile(r"\s--(describe|check)(\s|=|$)")


def _ps(args):
    """ps output; None on a Windows test host. Raises without ps on POSIX: the GPU
    cannot be shown free, so a start fails and the catalog reports GPU jobs unknown."""
    if os.name == "nt":
        return None
    try:
        out = subprocess.run(["ps"] + args, capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError("cannot run ps: %s" % e)
    return out.stdout.decode("utf-8", "replace")


def _alive_windows(pid):
    import ctypes
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    try:
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)
    return bool(ok) and code.value == 259  # STILL_ACTIVE


def alive(pid, job_id):
    """pid is a live, non-zombie process still running job_id's command.

    Like the ssh executor's `ps -o stat= -p` check (a container's PID 1 may
    never reap, and a zombie answers kill -0), plus the job id in its command
    line, since PIDs restart from 1 after a container restart.
    """
    if os.name == "nt":  # tests only: there is no ps and no command line to compare
        return _alive_windows(pid)
    out = _ps(["-ww", "-o", "stat=,args=", "-p", str(int(pid))])
    line = (out or "").strip()
    if not line or line.startswith("Z"):
        return False
    return job_id in line


def _regular(path):
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return st if stat.S_ISREG(st.st_mode) else None


def _text(value, cap=MAX_CMD):
    return value[:cap] if isinstance(value, str) else None


def read_records(logs_dir):
    """The newest MAX_RECORDS well-formed job records in logs_dir (live or not).

    Records are never deleted; job ids start with their timestamp, so the newest sort last.
    """
    out = []
    try:
        with os.scandir(logs_dir) as it:
            names = sorted(e.name for e in it if e.name.endswith(RECORD_SUFFIX))
    except OSError:
        return out
    for name in names[-MAX_RECORDS:]:
        job_id = name[:-len(RECORD_SUFFIX)]
        path = os.path.join(logs_dir, name)
        st = _regular(path)
        if not JOB_ID.match(job_id) or st is None or st.st_size > MAX_RECORD:
            continue
        try:
            with open(path, "rb") as f:
                data = json.loads(f.read(MAX_RECORD + 1).decode("utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or data.get("job_id") != job_id:
            continue
        pid = data.get("pid")
        if type(pid) is not int or pid <= 1:
            continue
        out.append(data)
    return out


def live_records(logs_dir):
    live = []
    for record in read_records(logs_dir):
        job_id = record["job_id"]
        if os.path.lexists(os.path.join(logs_dir, job_id + ".exit")):
            continue
        if alive(record["pid"], job_id):
            live.append(record)
    return live


def process_table():
    """[(pid, ppid, sid, stat, args)] of every process on the host; [] without ps."""
    out = _ps(["-ww", "-eo", "pid=,ppid=,sid=,stat=,args="])
    rows = []
    for line in (out or "").splitlines():
        parts = line.split(None, 4)
        if len(parts) < 4:
            continue
        try:
            pid, ppid, sid = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        rows.append((pid, ppid, sid, parts[3], parts[4] if len(parts) > 4 else ""))
    return rows


def unrecorded(live, table=None):
    """GPU processes no live record accounts for: their session is not a recorded job's."""
    table = process_table() if table is None else table
    parents = {pid: ppid for pid, ppid, _, _, _ in table}
    mine, pid = set(), os.getpid()
    while pid and pid not in mine:  # this script and the shells that started it
        mine.add(pid)
        pid = parents.get(pid)
    recorded = {r["pid"] for r in live}
    out = []
    for pid, _, sid, state, args in table:
        if pid in mine or sid in recorded or state.startswith("Z"):
            continue
        if GPU_COMMAND.search(args) and not INSPECT_ONLY.search(args):
            out.append({"kind": "unrecorded", "pid": pid, "cmd": args[:MAX_CMD]})
    return out


def holder(record):
    """What the catalog and a busy start report about a live record. Strings only, capped."""
    out = {"kind": _text(record.get("kind"), 40), "job_id": record.get("job_id"), "pid": record.get("pid")}
    for key in ("label", "run_name", "run_dir", "session_dir", "origin", "started_at", "git_commit"):
        out[key] = _text(record.get(key))
    return out


def gpu_holders(logs_dir):
    live = live_records(logs_dir)
    return [holder(r) for r in live] + unrecorded(live)


def _write_json(path, data):
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class _Lock:
    """An exclusive lock on a file, held until close. fcntl.flock on the host, not the flock binary."""

    def __init__(self, path):
        self.f = open(path, "a+b")
        try:
            import fcntl
            fcntl.flock(self.f.fileno(), fcntl.LOCK_EX)
        except ImportError:  # a Windows test host
            import msvcrt
            import time
            while True:
                try:
                    self.f.seek(0)
                    msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)

    def close(self):
        self.f.close()  # releases the lock


def start(payload):
    """Check the GPU and start the job in one critical section. Returns the process exit code.

    payload: job_id, kind, shell (the ssh executor's `setsid nohup ... & echo $!`
    command), logs_dir, locks_dir and the record fields. It travels on stdin,
    not argv, so a start waiting for the lock is not itself taken for a GPU process.
    """
    job_id, kind = payload.get("job_id"), payload.get("kind")
    if not isinstance(job_id, str) or not JOB_ID.match(job_id) or kind not in GPU_KINDS:
        print(json.dumps({"status": "error", "message": "invalid job"}))
        return 2
    logs_dir, locks_dir = payload["logs_dir"], payload["locks_dir"]
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(locks_dir, exist_ok=True)
    lock = _Lock(os.path.join(locks_dir, "gpu.lock"))
    try:
        holders = gpu_holders(logs_dir)
        if holders:
            print(json.dumps({"status": "busy", "holders": holders}))
            return BUSY_EXIT
        # close_fds (the default) keeps the job from inheriting the lock.
        cp = subprocess.run(payload["shell"], shell=True, capture_output=True, stdin=subprocess.DEVNULL,
                            close_fds=True, timeout=30)
        out = cp.stdout.decode("utf-8", "replace").strip().splitlines()
        try:
            pid = int(out[-1])
        except (IndexError, ValueError):
            sys.stderr.write(cp.stderr.decode("utf-8", "replace"))
            print(json.dumps({"status": "error", "message": "no PID from the job shell"}))
            return cp.returncode or 1
        record = {"job_id": job_id, "kind": kind, "pid": pid,
                  "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        for key in ("run_dir", "session_dir", "run_name", "label", "origin", "git_commit"):
            if isinstance(payload.get(key), str):
                record[key] = payload[key]
        _write_json(os.path.join(logs_dir, job_id + RECORD_SUFFIX), record)
        print(json.dumps({"status": "started", "pid": pid}))
        return 0
    finally:
        lock.close()
