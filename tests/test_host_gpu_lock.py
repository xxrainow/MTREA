"""The GPU lock on the GPU host, liveness of host runs, and v3 dataset tasks in the catalog.

The host is LocalTransport over a temp data dir shared by two runners with
separate, empty ledgers: two lab machines pointed at one GPU host. Jobs are
tests/host_job_sleeper.py, which behaves like the ssh executor's detached
command on any OS. Tests that need ps, setsid and process sessions run the
real command and are POSIX-only, like tests/test_ssh_executor.py.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from lab.core import catalog as host_catalog
from lab.core import host_jobs, paths, serving, training
from lab.core.executors.ssh import SshExecutor
from lab.core.models import Executor, JobKind, JobSpec, JobStatus
from lab.core.remote import LocalTransport, Remote, RemoteConfig, RemoteError
from lab.core.runner import JobConflict, Runner
from lab.core.store import JobStore

SLEEPER = Path(__file__).with_name("host_job_sleeper.py")
posix_only = pytest.mark.skipif(
    os.name == "nt",
    reason="Requires POSIX process inspection",
)

linux_only = pytest.mark.skipif(
    sys.platform != "linux",
    reason="Requires Linux process tools",
)


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) if not isinstance(value, str) else value, encoding="utf-8")


def write_run(gpu: Path, name: str, *, status="running", result=False) -> Path:
    run = gpu / "runs" / name
    write(run / "config.json", {"fake": False, "method": "h0", "seed": 1})
    write(run / "status.json", {"status": status, "fake": False, "step": 300, "total_steps": 1000})
    write(run / "checkpoints.json", {"checkpoints": [
        {"step": 300, "path": "checkpoints/last", "complete": True, "last": True}]})
    if result:
        write(run / "result.json", {"status": status, "exit_code": 0})
    return run


@pytest.fixture
def gpu(tmp_path) -> Path:
    (tmp_path / "repo").mkdir()
    return tmp_path / "gpu"


@pytest.fixture
def remote(tmp_path, gpu) -> Remote:
    config = RemoteConfig(host="gpu", user="lab", repo_dir=(tmp_path / "repo").as_posix(), data_dir=gpu.as_posix(),
                          python=Path(sys.executable).as_posix(), policy_port=8000)
    return Remote(config, LocalTransport())


class SleeperExecutor(SshExecutor):
    """The real locked start, with the job command replaced by host_job_sleeper.py."""

    def __init__(self, remote: Remote, release: Path):
        super().__init__(remote)
        self.release = release

    def _spawn(self, spec, job_id):
        return (f'"{Path(sys.executable).as_posix()}" "{SLEEPER.as_posix()}" launch {job_id} '
                f'"{self.remote.remote_logs_dir()}" "{self.release.as_posix()}"')


def machine(tmp_path: Path, name: str, executor) -> Runner:
    base = tmp_path / name
    paths.ensure_dirs(base)
    return Runner(JobStore(paths.jobs_ledger(base)), {Executor.SSH: executor}, base, repo_root=tmp_path)


def train(name: str) -> JobSpec:
    return JobSpec(kind=JobKind.TRAIN, cmd="bash scripts/train.sh --fake", executor=Executor.SSH, label=name,
                   run_dir=f"/runs/{name}", host="lab@gpu")


def serve() -> JobSpec:
    return JobSpec(kind=JobKind.SERVE_POLICY, cmd="bash scripts/serve_policy.sh", executor=Executor.SSH,
                   label="serve_x", run_dir="/rollouts/serve/serve_x", host="lab@gpu", metadata={"run_name": "h0"})


def wait_until(condition, timeout=20.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def launch_holder(remote: Remote, release: Path, job_id: str, **record) -> int:
    """A live GPU job with a record on the host, as a locked start would leave it."""
    logs = Path(remote.remote_logs_dir())
    logs.mkdir(parents=True, exist_ok=True)
    out = subprocess.run([sys.executable, str(SLEEPER), "launch", job_id, str(logs), str(release)],
                         capture_output=True, text=True, check=True)
    pid = int(out.stdout.strip())
    write(logs / f"{job_id}.job.json", {"job_id": job_id, "kind": "train", "pid": pid, "origin": "lab-a",
                                        "started_at": "2026-12-02T01:00:00+00:00", **record})
    return pid


# --- the lock: two machines, one GPU ---

def test_second_machine_is_refused_while_the_first_holds_the_gpu(tmp_path, remote):
    release = tmp_path / "release"
    a = machine(tmp_path, "a", SleeperExecutor(remote, release))
    b = machine(tmp_path, "b", SleeperExecutor(remote, release))
    job = a.submit(train("h0_pick_s1"))
    record = json.loads((Path(remote.remote_logs_dir()) / f"{job.id}.job.json").read_text())
    assert record["job_id"] == job.id and record["kind"] == "train" and record["pid"] == job.pid
    assert record["run_dir"] == "/runs/h0_pick_s1" and record["label"] == "h0_pick_s1"
    assert record["origin"] == socket.gethostname() and record["started_at"].endswith("+00:00")
    assert "git_commit" in record or job.git_commit is None

    for spec in (train("other"), serve()):
        with pytest.raises(JobConflict) as refused:
            b.submit(spec)
        message = str(refused.value)
        assert message.startswith("GPU busy: TRAIN h0_pick_s1 started from ")
        assert socket.gethostname() in message and record["started_at"] in message
    assert b.store.list() == []  # nothing recorded for a refused start

    release.touch()
    wait_until(lambda: (Path(remote.remote_logs_dir()) / f"{job.id}.exit").exists())
    started = b.submit(serve())
    record = json.loads((Path(remote.remote_logs_dir()) / f"{started.id}.job.json").read_text())
    assert record["kind"] == "serve_policy" and record["session_dir"] == "/rollouts/serve/serve_x"
    assert record["run_name"] == "h0" and "run_dir" not in record


def test_concurrent_starts_let_exactly_one_through(tmp_path, remote):
    release = tmp_path / "release"
    runners = [machine(tmp_path, f"m{i}", SleeperExecutor(remote, release)) for i in range(4)]
    results: list = [None] * len(runners)
    barrier = threading.Barrier(len(runners))

    def go(i):
        barrier.wait()
        try:
            results[i] = runners[i].submit(train(f"run{i}"))
        except JobConflict as e:
            results[i] = e

    threads = [threading.Thread(target=go, args=(i,)) for i in range(len(runners))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    started = [r for r in results if not isinstance(r, Exception)]
    assert len(started) == 1, results
    assert all(isinstance(r, JobConflict) and str(r).startswith("GPU busy:") for r in results if r not in started)
    release.touch()


def test_dead_records_do_not_block(tmp_path, remote):
    release = tmp_path / "release"
    logs = Path(remote.remote_logs_dir())
    # Exit file present: the job ended, whatever its pid is doing.
    pid = launch_holder(remote, tmp_path / "never", "20261202-010000-train-aaaaaa")
    (logs / "20261202-010000-train-aaaaaa.exit").write_text("0\n")
    # The pid is gone (killed, container restarted): no exit file, no process.
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    write(logs / "20261202-010001-train-bbbbbb.job.json",
          {"job_id": "20261202-010001-train-bbbbbb", "kind": "train", "pid": gone.pid})
    # Malformed records are ignored, never trusted.
    write(logs / "20261202-010002-train-cccccc.job.json", {"job_id": "other", "kind": "train", "pid": pid})
    write(logs / "bad name.job.json", {"job_id": "bad name", "kind": "train", "pid": pid})
    (logs / "20261202-010003-train-dddddd.job.json").write_text("{not json")
    assert host_jobs.live_records(str(logs)) == []
    assert host_catalog.read_catalog(remote).gpu_jobs == []
    job = machine(tmp_path, "b", SleeperExecutor(remote, release)).submit(train("next"))
    assert job.status == JobStatus.RUNNING
    release.touch()
    (tmp_path / "never").touch()


def test_non_gpu_jobs_ignore_the_lock(tmp_path, remote):
    launch_holder(remote, tmp_path / "release", "20261202-010000-train-aaaaaa")
    calls = []

    class Recording(LocalTransport):
        def run(self, command, *, input=None, timeout=60):
            calls.append((command, input))
            return subprocess.CompletedProcess(command, 0, b"4242\n", b"")

    executor = SshExecutor(Remote(remote.config, Recording()))
    runner = machine(tmp_path, "b", executor)
    job = runner.submit(JobSpec(kind=JobKind.SYNC, cmd="python -m lab.core.dataset_sync", executor=Executor.SSH))
    assert job.pid == 4242 and calls[0][1] is None and "setsid nohup" in calls[0][0]
    (tmp_path / "release").touch()


def test_unreachable_host_refuses_to_start(tmp_path, remote):
    class Down(LocalTransport):
        def run(self, command, *, input=None, timeout=60):
            return subprocess.CompletedProcess(command, 255, b"", b"ssh: connect to host gpu port 22: refused")

    runner = machine(tmp_path, "b", SshExecutor(Remote(remote.config, Down())))
    with pytest.raises(RemoteError, match="cannot reach"):
        runner.submit(train("x"))
    assert runner.store.list() == []


def test_the_job_command_travels_on_stdin_not_argv(tmp_path, remote):
    calls = []

    class Recording(LocalTransport):
        def run(self, command, *, input=None, timeout=60):
            calls.append((command, input))
            return subprocess.CompletedProcess(command, 0, b'{"status": "started", "pid": 77}\n', b"")

    SshExecutor(Remote(remote.config, Recording())).start(train("h0"), tmp_path / "logs" / "20261202-train-a.log",
                                                         git_commit="abc1234")
    (command, script), = calls
    # A start waiting for the lock must not look like a training process to another start's scan.
    assert command == f"{remote.config.python} -" and "train.sh" not in command
    assert b"scripts/train.sh" in script and b"abc1234" in script and b"setsid nohup bash -c" in script


# --- who holds the GPU, as other code sees it ---

def test_holders_are_described_for_the_ui():
    from lab.core.executors.base import describe_holders
    assert describe_holders([{"kind": "serve_policy", "label": "serve_1", "run_name": "h0_s1", "origin": "lab-b",
                              "started_at": "2026-12-02T01:00:00+00:00"}]) == (
        "GPU busy: SERVE_POLICY h0_s1 started from lab-b at 2026-12-02T01:00:00+00:00")
    assert describe_holders([{"kind": "unrecorded", "pid": 9, "cmd": "python research/train.py"}]) == (
        "GPU busy: a GPU process the lab did not start (pid 9: python research/train.py)")


def test_unrecorded_scan_skips_itself_recorded_sessions_zombies_and_inspection(monkeypatch):
    me = os.getpid()
    table = [
        (1, 0, 1, "Ss", "/sbin/init"),
        (50, 1, 50, "Ss", "sshd: lab"),
        (60, 50, 60, "Ss", "bash -c python - # scripts/train.sh in the parent's command"),
        (me, 60, 60, "S", "python - research/train.py"),
        (100, 1, 100, "Ss", "bash -c ( cd repo && bash scripts/train.sh --seed=1 ); echo $? > logs/j.exit"),
        (101, 100, 100, "Sl", "python -m research.train --seed=1"),
        (200, 1, 200, "S", "python research/train.py --seed=2"),
        (201, 1, 201, "Z", "python -m research.serve_policy"),
        (202, 1, 202, "S", "bash scripts/train.sh --check --seed=3"),
        (203, 1, 203, "S", "bash scripts/train.sh --describe"),
        (204, 1, 204, "S", "python -m research.serve_policy --checkpoint=x"),
        (205, 1, 205, "S", "python -m research.trainer_notes"),
    ]
    found = host_jobs.unrecorded([{"pid": 100}], table)
    assert [(h["kind"], h["pid"]) for h in found] == [("unrecorded", 200), ("unrecorded", 204)]


def test_live_record_keeps_a_run_running_and_out_of_checkpoint_choices(tmp_path, gpu, remote):
    run = write_run(gpu, "h0_pick_s1")
    release = tmp_path / "release"
    launch_holder(remote, release, "20261202-010000-train-aaaaaa", run_dir=run.as_posix(), label="h0_pick_s1")
    catalog = host_catalog.read_catalog(remote)
    (holder,) = catalog.gpu_jobs
    assert holder["kind"] == "train" and holder["run"] == "h0_pick_s1" and holder["origin"] == "lab-a"
    (listed,) = training.list_runs([], catalog)
    assert listed["state"] == "running"
    assert serving.checkpoint_options(catalog, [])["checkpoints"] == []
    with pytest.raises(ValueError, match="still training"):
        serving.chosen_checkpoint("h0_pick_s1", remote, [], catalog)
    assert training.host_run_status(remote, "h0_pick_s1", [], catalog)["state"] == "running"

    release.touch()
    wait_until(lambda: (Path(remote.remote_logs_dir()) / "20261202-010000-train-aaaaaa.exit").exists())
    catalog = host_catalog.read_catalog(remote)
    assert catalog.gpu_jobs == []
    (listed,) = training.list_runs([], catalog)
    assert listed["state"] == "ended_unknown"
    (option,) = serving.checkpoint_options(catalog, [])["checkpoints"]
    assert option["run"] == "h0_pick_s1" and option["step"] == 300 and option["state"] == "ended_unknown"
    assert option["label"] == "h0_pick_s1 (ended without result)"
    assert serving.chosen_checkpoint("h0_pick_s1", remote, [], catalog)["step"] == 300
    assert training.host_run_status(remote, "h0_pick_s1", [], catalog)["state"] == "ended_unknown"


def test_holder_paths_from_the_host_are_validated(remote):
    raw = [{"kind": "train", "pid": 5, "run_dir": "/etc/passwd"},
           {"kind": "train", "pid": 6, "run_dir": remote.remote_runs_dir() + "/../x"},
           {"kind": "train", "pid": 7, "run_dir": remote.remote_runs_dir() + "/ok_run/"},
           {"kind": "rm -rf", "pid": 8}, "junk", {"kind": "unrecorded", "pid": "9", "cmd": "x" * 999}]
    jobs = host_catalog._gpu_jobs(remote, raw)
    assert [(j["kind"], j["pid"], j["run"]) for j in jobs] == [
        ("train", 5, None), ("train", 6, None), ("train", 7, "ok_run"), ("unrecorded", None, None)]
    assert jobs[2]["run_dir"] == remote.remote_runs_dir() + "/ok_run" and len(jobs[3]["cmd"]) == 200


def test_gpu_endpoint_reports_holders_and_unknown(tmp_path, gpu, monkeypatch):
    from fastapi.testclient import TestClient
    from lab.server.main import create_app
    config = tmp_path / "remote.yaml"
    config.write_text(json.dumps({"host": "gpu", "user": "lab", "repo_dir": (tmp_path / "repo").as_posix(),
                                  "data_dir": gpu.as_posix(), "python": Path(sys.executable).as_posix(),
                                  "policy_port": 8000}), encoding="utf-8")
    base = tmp_path / "b"
    paths.ensure_dirs(base)
    with TestClient(create_app(base, remote_config=config, remote_transport="local")) as client:
        body = client.get("/api/remote/gpu").json()
    assert body["known"] is True and body["holders"] == [] and body["error"] is None

    def down(*args, **kwargs):
        raise RemoteError("down")

    monkeypatch.setattr(LocalTransport, "catalog", down)
    with TestClient(create_app(base, remote_config=config, remote_transport="local")) as client:
        body = client.get("/api/remote/gpu").json()
    assert body["known"] is False and body["error"] == "down" and body["holders"] == []


# --- POSIX: the real detached command, ps and sessions ---

@linux_only
def test_real_jobs_hold_the_gpu_until_stopped(tmp_path, remote):
    a = machine(tmp_path, "a", SshExecutor(remote))
    b = machine(tmp_path, "b", SshExecutor(remote))
    job = a.submit(JobSpec(kind=JobKind.TRAIN, cmd="sleep 60", executor=Executor.SSH, label="long_fake"))
    with pytest.raises(JobConflict, match="GPU busy: TRAIN long_fake started from "):
        b.submit(serve())
    a.stop(job.id)
    wait_until(lambda: host_catalog.read_catalog(remote).gpu_jobs == [])
    assert b.submit(JobSpec(kind=JobKind.SERVE_POLICY, cmd="sleep 1", executor=Executor.SSH)).pid


@linux_only
def test_unrecorded_training_process_blocks_and_keeps_runs_running(tmp_path, gpu, remote):
    write_run(gpu, "manual")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "research/train.py"])
    try:
        wait_until(lambda: any(h["pid"] == proc.pid for h in host_catalog.read_catalog(remote).gpu_jobs or []))
        catalog = host_catalog.read_catalog(remote)
        assert training.list_runs([], catalog)[0]["state"] == "running"
        with pytest.raises(JobConflict, match=f"did not start \\(pid {proc.pid}: "):
            machine(tmp_path, "b", SshExecutor(remote)).submit(train("x"))
    finally:
        proc.kill()
        proc.wait()


@posix_only
def test_zombie_holder_does_not_block(tmp_path, remote):
    # A parent that never reaps: its child stays a zombie, which `kill -0` would call alive.
    code = ("import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', 'pass', sys.argv[1]]); "
            "print(p.pid, flush=True); time.sleep(30)")
    parent = subprocess.Popen([sys.executable, "-c", code, "20261202-010000-train-zzzzzz"], stdout=subprocess.PIPE,
                              text=True)
    try:
        child = int(parent.stdout.readline())
        logs = Path(remote.remote_logs_dir())
        write(logs / "20261202-010000-train-zzzzzz.job.json",
              {"job_id": "20261202-010000-train-zzzzzz", "kind": "train", "pid": child})
        wait_until(lambda: not host_jobs.alive(child, "20261202-010000-train-zzzzzz"))
        assert host_jobs.live_records(str(logs)) == []
    finally:
        parent.kill()
        parent.wait()


# --- v3 dataset tasks ---

def host_dataset(gpu: Path, name: str) -> Path:
    write(gpu / "datasets" / f"{name}.manifest.json", {"fingerprint": "f" * 64, "episodes": 2, "frames": 20})
    root = gpu / "datasets" / name
    write(root / "meta" / "info.json", {"total_episodes": 2, "total_frames": 20, "fps": 30,
                                         "codebase_version": "v3.0"})
    return root


def test_catalog_reads_v3_tasks_parquet_and_v2_jsonl(gpu, remote):
    import pandas as pd
    v3 = host_dataset(gpu, "pick_v3")
    pd.DataFrame({"task_index": [0, 1]}, index=pd.Index(["put the block in the box", "open the drawer"],
                                                        name="task")).to_parquet(v3 / "meta" / "tasks.parquet")
    column = host_dataset(gpu, "pick_col")
    pd.DataFrame({"task_index": [0], "task": ["stack cups"]}).to_parquet(column / "meta" / "tasks.parquet")
    v2 = host_dataset(gpu, "pick_v2")
    write(v2 / "meta" / "tasks.jsonl", '{"task_index": 0, "task": "wipe"}\n')
    corrupt = host_dataset(gpu, "pick_bad")
    (corrupt / "meta" / "tasks.parquet").write_bytes(b"PAR1 not really parquet")
    datasets = host_catalog.read_catalog(remote).datasets
    assert datasets["pick_v3"].tasks == ["open the drawer", "put the block in the box"]
    assert datasets["pick_col"].tasks == ["stack cups"]
    assert datasets["pick_v2"].tasks == ["wipe"]
    assert datasets["pick_bad"].tasks is None and datasets["pick_bad"].valid
