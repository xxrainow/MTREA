"""The GPU host's catalog as the source of truth for runs, checkpoints and datasets.

A second machine with an empty job ledger must see what is on the host. The
host is LocalTransport over a temp directory; no SSH, GPU or robot.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from lab.core import catalog as host_catalog
from lab.core import dataset_manifest, dataset_sync, paths, serving, training
from lab.core.models import Executor, Job, JobKind, JobSpec, JobStatus
from lab.core.remote import LocalTransport, Remote, RemoteConfig, RemoteError
from lab.core.runner import Runner
from lab.core.store import JobStore
from lab.server.main import create_app

QUANTILES = {f: {"mean": [0.0], "q01": [-1.0], "q99": [1.0]} for f in ("observation.state", "action")}


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) if not isinstance(value, str) else value, encoding="utf-8")


def write_dataset(root: Path, frames: int = 10, fake: bool = False) -> Path:
    write(root / "meta" / "info.json", {"total_episodes": 1, "total_frames": frames, "fps": 30,
                                        **({"fake": True} if fake else {})})
    write(root / "meta" / "stats.json", QUANTILES)
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "data" / "episode_000000.parquet").write_bytes(b"x" * frames)
    return root


def write_run(gpu: Path, name: str, *, fake=False, status="done", path="checkpoints/last", result=True) -> Path:
    run = gpu / "runs" / name
    write(run / "config.json", {"fake": fake, "method": "h0", "seed": 0, "git_commit": "abc"})
    write(run / "status.json", {"status": status, "fake": fake, "method": "h0", "seed": 0, "step": 100,
                                "total_steps": 100, "started_at": "2026-11-20T10:00:00+09:00"})
    write(run / "checkpoints.json", {"checkpoints": [
        {"step": 50, "path": "checkpoints/000050", "complete": True, "last": False},
        {"step": 100, "path": path, "complete": True, "last": True}], "updated_at": "x"})
    write(run / "metrics.jsonl", "".join(json.dumps({"step": s, "loss": 1 / s, "lr": 1e-5}) + "\n"
                                         for s in (10, 20)))
    if result:
        write(run / "result.json", {"status": status, "exit_code": 0, "fake": fake})
    return run


@pytest.fixture
def gpu(tmp_path) -> Path:
    return tmp_path / "gpu"


@pytest.fixture
def remote(tmp_path, gpu) -> Remote:
    config = RemoteConfig(host="gpu", user="lab", repo_dir=str(tmp_path / "repo"), data_dir=gpu.as_posix(),
                          python=Path(sys.executable).as_posix(), policy_port=8000)
    return Remote(config, LocalTransport())


@pytest.fixture
def second_machine(tmp_path) -> Path:
    """A machine with an empty job ledger and no datasets."""
    base = tmp_path / "second"
    paths.ensure_dirs(base)
    return base


class StartRecorder:
    """An ssh executor that records what would run on the host."""

    def __init__(self):
        self.specs: list[JobSpec] = []

    def start(self, spec, log_path):
        self.specs.append(spec)
        return 4242

    def is_running(self, pid, job_id=None):
        return True

    def exit_code(self, pid, job_id=None):
        return None

    def stop(self, pid, grace_s=5.0, job_id=None):
        pass

    def read_log(self, job_id, log_path, tail_lines=None):
        return ""


def ssh_job(job_id: str, run_dir: str, status=JobStatus.DONE) -> Job:
    return Job(id=job_id, spec=JobSpec(kind=JobKind.TRAIN, cmd="bash scripts/train.sh", executor=Executor.SSH,
                                       label=run_dir.rsplit("/", 1)[-1], run_dir=run_dir, host="lab@gpu"),
               status=status)


# --- runs and checkpoints ---

def test_empty_ledger_sees_host_runs_and_serves_by_run_name(gpu, remote, second_machine):
    real = write_run(gpu, "h0_pick_s0")
    write_run(gpu, "h0_fake_s0", fake=True)
    (gpu / "runs" / "not_a_run").mkdir()  # neither status.json nor config.json
    catalog = host_catalog.read_catalog(remote)

    runs = training.list_runs([], catalog)
    assert {(r["name"], r["origin"], r["job"], r["state"], r["fake"], r["checkpoint_count"]) for r in runs} == {
        ("h0_pick_s0", "GPU host", None, "done", False, 2), ("h0_fake_s0", "GPU host", None, "done", True, 2)}
    assert {r["run_dir"] for r in runs} == {real.as_posix(), (gpu / "runs" / "h0_fake_s0").as_posix()}

    options = serving.checkpoint_options(catalog, [])
    assert options["errors"] == []
    assert [(o["run"], o["step"], o["label"], o["job_id"]) for o in options["checkpoints"]] == [
        ("h0_pick_s0", 100, "h0_pick_s0", None)]
    assert options["checkpoints"][0]["checkpoint"] == f"{real.as_posix()}/checkpoints/last/pretrained_model"

    executor = StartRecorder()
    runner = Runner(JobStore(paths.jobs_ledger(second_machine)), {Executor.SSH: executor}, second_machine)
    job = serving.start(target="ssh", mode="real", run="h0_pick_s0", source_job_id=None, dataset_name=None,
                        runner=runner, remote=remote, data_base=second_machine)
    meta = job.spec.metadata
    assert meta["run_name"] == "h0_pick_s0" and meta["run_dir"] == real.as_posix()
    assert meta["checkpoint"] == options["checkpoints"][0]["checkpoint"] and meta["checkpoint_step"] == 100
    assert meta["source_job_id"] is None
    assert f"--checkpoint={meta['checkpoint']}" in executor.specs[0].cmd

    with pytest.raises(ValueError, match="fake run"):
        serving.chosen_checkpoint("h0_fake_s0", remote, [])
    with pytest.raises(ValueError, match="Invalid run name"):
        serving.chosen_checkpoint("../h0_pick_s0", remote, [])
    with pytest.raises(ValueError, match="No training run"):
        serving.chosen_checkpoint("missing", remote, [])


@pytest.mark.parametrize("path", ["../x", "/etc", "checkpoints/../../x", "checkpoints\\..\\x"])
def test_tampered_checkpoint_paths_are_rejected(gpu, remote, path):
    write_run(gpu, "tampered", path=path)
    assert serving.checkpoint_options(host_catalog.read_catalog(remote), [])["checkpoints"] == []
    with pytest.raises(ValueError, match="no complete last checkpoint"):
        serving.chosen_checkpoint("tampered", remote, [])


def test_start_rereads_the_host_at_start_time(gpu, remote, second_machine):
    run = write_run(gpu, "h0_pick_s0")
    catalog = host_catalog.read_catalog(remote)
    assert serving.checkpoint_options(catalog, [])["checkpoints"]
    write(run / "checkpoints.json", {"checkpoints": [{"step": 100, "path": "/abs", "complete": True, "last": True}]})
    runner = Runner(JobStore(paths.jobs_ledger(second_machine)), {Executor.SSH: StartRecorder()}, second_machine)
    with pytest.raises(ValueError, match="no complete last checkpoint"):
        serving.start(target="ssh", mode="real", run="h0_pick_s0", source_job_id=None, dataset_name=None,
                      runner=runner, remote=remote, data_base=second_machine)


def test_running_files_without_a_live_job_are_not_running(gpu, remote):
    # Live and dead jobs are covered in test_host_gpu_lock.py; here nothing holds the GPU.
    write_run(gpu, "killed", status="running", result=False)
    catalog = host_catalog.read_catalog(remote)
    assert catalog.gpu_jobs == []
    (run,) = training.list_runs([], catalog)
    assert run["state"] == "ended_unknown" and run["origin"] == "GPU host"
    # Without GPU job information (an older catalog), the files' word stands.
    catalog.gpu_jobs = None
    assert training.list_runs([], catalog)[0]["state"] == "running"
    assert serving.checkpoint_options(catalog, [])["checkpoints"] == []


def test_local_job_is_merged_with_its_host_run(gpu, remote, second_machine):
    run = write_run(gpu, "h0_pick_s0")
    older = ssh_job("older", run.as_posix(), JobStatus.FAILED)
    mine = ssh_job("mine", run.as_posix())
    elsewhere = ssh_job("gone", (gpu / "runs" / "deleted_run").as_posix())
    local_dir = second_machine / "fake" / "runs" / "local_fake"
    write(local_dir / "status.json", {"status": "done", "fake": True})
    local = Job(id="local", spec=JobSpec(kind=JobKind.TRAIN, cmd="python -m research.train --fake",
                                         label="local_fake", run_dir=str(local_dir)), status=JobStatus.DONE)
    catalog = host_catalog.read_catalog(remote)

    runs = training.list_runs([mine, older, elsewhere, local], catalog)
    by_key = {r["key"]: r for r in runs}
    assert set(by_key) == {"host:h0_pick_s0", "job:gone", "job:local"}  # no duplicate for "older"
    merged = by_key["host:h0_pick_s0"]
    assert merged["origin"] == "this machine" and merged["job"]["id"] == "mine" and merged["state"] == "done"
    assert by_key["job:gone"]["errors"] == {"run_dir": "not found on the GPU host"}  # still visible
    assert by_key["job:local"]["location"] == "local" and by_key["job:local"]["fake"] is True

    options = serving.checkpoint_options(catalog, [mine])
    assert options["checkpoints"][0]["job_id"] == "mine"

    # An older client still names the local TRAIN job; it resolves to the same run.
    executor = StartRecorder()
    store = JobStore(paths.jobs_ledger(second_machine))
    store.save(mine)
    runner = Runner(store, {Executor.SSH: executor}, second_machine)
    job = serving.start(target="ssh", mode="real", run=None, source_job_id="mine", dataset_name=None,
                        runner=runner, remote=remote, data_base=second_machine)
    assert job.spec.metadata["run_name"] == "h0_pick_s0" and job.spec.metadata["source_job_id"] == "mine"


class Unreachable(LocalTransport):
    def catalog(self, runs_dir, datasets_dir, logs_dir=None):
        raise RemoteError("cannot reach lab@gpu: Connection timed out")


def test_unreachable_host_is_reported_not_empty(gpu, remote, tmp_path):
    write_run(gpu, "h0_pick_s0")
    down = Remote(remote.config, Unreachable())
    catalog = host_catalog.read_catalog(down)
    assert not catalog.reachable and "Connection timed out" in catalog.error

    job = ssh_job("mine", (gpu / "runs" / "h0_pick_s0").as_posix())
    (run,) = training.list_runs([job], catalog)
    assert run["unreachable"] == catalog.error and run["state"] == "done"
    assert serving.checkpoint_options(catalog, [job]) == {"checkpoints": [], "errors": [catalog.error]}

    base = tmp_path / "data"
    write_dataset(paths.raw_dir(base) / "pick_v1")
    assert dataset_sync.remote_markers(down, base, catalog) == {"real/pick_v1": "unknown"}  # not "not_synced"

    assert "not configured" in host_catalog.read_catalog(None).error


# --- datasets ---

def test_catalog_lists_host_datasets_without_hashing(tmp_path, remote):
    first = tmp_path / "first"
    write_dataset(paths.raw_dir(first) / "pick_v1")
    assert dataset_sync.sync("pick_v1", remote, first) == 0
    (tmp_path / "gpu" / "datasets" / "bad name.manifest.json").write_text("{}")
    catalog = host_catalog.read_catalog(remote)
    (entry,) = catalog.datasets.values()
    assert entry.name == "pick_v1" and entry.valid and entry.episodes == 1 and entry.frames == 10
    assert entry.remote_path == remote.remote_dataset_root("pick_v1")


@pytest.fixture
def spec() -> dict:
    return training.describe()


def train_request(name="pick_v1", backend="real") -> training.TrainRequest:
    return training.TrainRequest(target="ssh", dataset_backend=backend, dataset_name=name, run_name="r0",
                                 params={"method": "h0", "seed": 0})


def checks_by_id(res) -> dict:
    return {c["id"]: c for c in res.checks}


def test_dataset_on_host_only_passes_the_dataset_check(spec, tmp_path, remote, second_machine):
    first = tmp_path / "first"
    write_dataset(paths.raw_dir(first) / "pick_v1")
    assert dataset_sync.sync("pick_v1", remote, first) == 0

    res = training.resolve(train_request(), spec, remote, second_machine)
    checks = checks_by_id(res)
    assert checks["dataset_sync"]["status"] == "ok"
    assert "on GPU host (no local copy)" in checks["dataset_sync"]["message"]
    assert "dataset_local_copy" not in checks
    assert f"--dataset-root={remote.remote_dataset_root('pick_v1')}" in res.args

    state = dataset_sync.remote_state(remote, "real", "pick_v1", second_machine)
    assert state["state"] == "on_host" and state["message"] == "on GPU host (no local copy)"
    assert dataset_sync.remote_markers(remote, second_machine) == {"real/pick_v1": "on_host"}


def test_different_local_copy_warns_and_fake_fails(spec, tmp_path, remote, second_machine):
    first = tmp_path / "first"
    write_dataset(paths.raw_dir(first) / "pick_v1")
    assert dataset_sync.sync("pick_v1", remote, first) == 0
    other = write_dataset(paths.raw_dir(second_machine) / "pick_v1", frames=20)
    dataset_manifest.cached_manifest(str(other), str(paths.manifest_cache("real", "pick_v1", second_machine)))

    res = training.resolve(train_request(), spec, remote, second_machine)
    checks = checks_by_id(res)
    assert checks["dataset_sync"]["status"] == "ok"
    assert checks["dataset_local_copy"]["status"] == "warn" and "differs" in checks["dataset_local_copy"]["message"]
    assert not [c for c in res.checks if c["status"] == "fail"]

    write_dataset(second_machine / "fake" / "collection" / "raw" / "demo", fake=True)
    fake = training.resolve(train_request("demo", "fake"), spec, remote, second_machine)
    assert checks_by_id(fake)["dataset_sync"]["status"] == "fail"
    marked = write_dataset(paths.raw_dir(second_machine) / "marked_fake", fake=True)
    assert marked.is_dir()
    res = training.resolve(train_request("marked_fake"), spec, remote, second_machine)
    assert checks_by_id(res)["dataset_sync"]["status"] == "fail"

    absent = training.resolve(train_request("never_synced"), spec, remote, second_machine)
    assert checks_by_id(absent)["dataset_sync"]["status"] == "fail"


# --- API on a second machine ---

@pytest.fixture
def api(tmp_path, gpu, second_machine):
    config = tmp_path / "remote.yaml"
    config.write_text(json.dumps({"host": "gpu", "user": "lab", "repo_dir": str(tmp_path / "repo"),
                                  "data_dir": gpu.as_posix(), "python": Path(sys.executable).as_posix(),
                                  "policy_port": 8000}), encoding="utf-8")
    with TestClient(create_app(second_machine, remote_config=config, remote_transport="local")) as client:
        yield client


def test_api_lists_and_reads_host_runs_and_datasets(api, gpu, tmp_path, remote):
    write_run(gpu, "h0_pick_s0")
    first = tmp_path / "first"
    write_dataset(paths.raw_dir(first) / "pick_v1")
    assert dataset_sync.sync("pick_v1", remote, first) == 0

    listing = api.get("/api/train/runs").json()
    assert listing["unreachable"] is None
    (run,) = listing["runs"]
    assert run["key"] == "host:h0_pick_s0" and run["origin"] == "GPU host" and run["job"] is None

    base = "/api/train/host-runs/h0_pick_s0"
    status = api.get(f"{base}/status").json()
    assert status["state"] == "done" and status["job"] is None and status["status"]["step"] == 100
    assert [m["step"] for m in api.get(f"{base}/metrics").json()["metrics"]] == [10, 20]
    assert api.get(f"{base}/checkpoints").json()["checkpoints"]["checkpoints"][1]["last"] is True
    assert api.get(f"{base}/config").json()["config"]["method"] == "h0"
    assert api.get(f"{base}/result").json()["result"]["status"] == "done"
    for bad in ("..", "..%2Fetc", "%2Fetc", "nope"):
        assert api.get(f"/api/train/host-runs/{bad}/status").status_code == 404

    options = api.get("/api/serve/checkpoints").json()
    assert [o["run"] for o in options["checkpoints"]] == ["h0_pick_s0"]

    datasets = api.get("/api/datasets/gpu-host").json()
    assert datasets["reachable"] is True and datasets["markers"] == {"real/pick_v1": "on_host"}
    assert [d["name"] for d in datasets["host_only"]] == ["pick_v1"]
    assert api.get("/api/datasets").json() == []  # browsing stays local


def test_api_reports_an_unreachable_host(api, gpu, monkeypatch):
    write_run(gpu, "h0_pick_s0")

    def down(self, runs_dir, datasets_dir, logs_dir=None):
        raise RemoteError("cannot reach lab@gpu: Connection timed out")

    monkeypatch.setattr(LocalTransport, "catalog", down)
    listing = api.get("/api/train/runs").json()
    assert listing["runs"] == [] and "Connection timed out" in listing["unreachable"]
    datasets = api.get("/api/datasets/gpu-host").json()
    assert datasets["reachable"] is False and "Connection timed out" in datasets["error"]
    assert "Connection timed out" in api.get("/api/serve/checkpoints").json()["errors"][0]


# --- old records ---

def test_old_server_records_with_only_source_job_id_still_load(tmp_path):
    app = create_app(data_base=tmp_path / "data", remote_config=tmp_path / "missing.yaml")
    with TestClient(app) as client:
        executor = Mock()
        executor.start.return_value = 12345
        executor.is_running.return_value = True
        app.state.runner.executors[Executor.LOCAL] = executor
        app.state.cameras.stop = Mock()
        root = tmp_path / "server"
        write(root / "status.json", {"status": "ready", "port": 19234})
        write(root / "session.json", {"checkpoint": "/gpu/runs/h0/checkpoints/last/pretrained_model"})
        # As recorded before runs were keyed by name: no run_name or run_dir.
        app.state.runner.store.save(Job(id="server", spec=JobSpec(
            kind=JobKind.SERVE_POLICY, cmd="never run", run_dir=str(root),
            metadata={"checkpoint": "/gpu/runs/h0/checkpoints/last/pretrained_model", "mode": "real",
                      "source_job_id": "import-f24f2dd5", "server_port": 19234}),
            pid=45678, status=JobStatus.RUNNING))

        (session,) = client.get("/api/serve/sessions").json()
        assert session["state"] == "ready"
        assert session["job"]["spec"]["metadata"]["source_job_id"] == "import-f24f2dd5"

        body = {"server_job_id": "server", "instruction": "pick", "max_relative_target": 5.0,
                "time_limit_s": 30.0, "target_count": 1, "request_id": uuid4().hex}
        started = client.post("/api/rollout-validations/start", json=body)
        assert started.status_code == 201, started.text
        value = started.json()
        assert value["session"]["checkpoint"] == "/gpu/runs/h0/checkpoints/last/pretrained_model"
        listed = client.get("/api/rollout-validations").json()
        assert value["id"] in json.dumps(listed)
