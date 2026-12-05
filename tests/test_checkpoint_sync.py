"""Checkpoint pull from the GPU host to this machine: the job, its refusals, the
transport's pull direction, the runner's exclusivity and the API. No network:
LocalTransport stands in for the host, with data_dir a tmp directory."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import namedtuple
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lab.core import checkpoint_sync, dataset_manifest, paths
from lab.core.executors.local import LocalExecutor
from lab.core.models import Executor, Job, JobKind, JobSpec, JobStatus
from lab.core.remote import LocalTransport, Remote, RemoteConfig, SshTransport, TransferStopped
from lab.core.runner import JobConflict, Runner
from lab.core.store import JobStore
from lab.server.main import create_app

RUN = "h0_pick_s0"


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) if not isinstance(value, str) else value, encoding="utf-8")


def write_checkpoint(step_dir: Path, training_state: bool) -> None:
    model = step_dir / "pretrained_model"
    write(model / "config.json", {"type": "pi05"})
    (model / "model.safetensors").write_bytes(os.urandom(120_000))
    write(model / "policy_preprocessor.json", {"steps": []})
    if training_state:
        state = step_dir / "training_state"
        (state / "optimizer_state.safetensors").parent.mkdir(parents=True, exist_ok=True)
        (state / "optimizer_state.safetensors").write_bytes(os.urandom(80_000))
        write(state / "training_step.json", {"step": 1})


def write_run(gpu: Path, name: str = RUN, *, status="done", result=True, fake=False,
              last_path="lerobot/checkpoints/010000", kept_path="lerobot/checkpoints/005000") -> Path:
    run = gpu / "runs" / name
    write(run / "config.json", {"args": {"method": "h0", "seed": 0, "dataset": "local/pick_v1",
                                         "base": "lerobot/pi05_base", "steps": 10000},
                                "fake": fake, "git_commit": "abc123", "git_dirty": False})
    write(run / "status.json", {"status": status, "fake": fake, "method": "h0", "seed": 0, "step": 10000})
    if result:
        write(run / "result.json", {"status": status, "exit_code": 0, "fake": fake})
    write_checkpoint(run / "lerobot" / "checkpoints" / "005000", training_state=False)  # kept: pruned
    write_checkpoint(run / "lerobot" / "checkpoints" / "010000", training_state=True)  # last
    write(run / "checkpoints.json", {"checkpoints": [
        {"step": 5000, "path": kept_path, "complete": True, "has_training_state": False, "last": False,
         "saved_at": "2026-12-01T10:00:00+09:00"},
        {"step": 10000, "path": last_path, "complete": True, "has_training_state": True, "last": True,
         "saved_at": "2026-12-01T11:00:00+09:00"}], "updated_at": "x"})
    return run


@pytest.fixture
def gpu(tmp_path) -> Path:
    return tmp_path / "gpu"


@pytest.fixture
def base(tmp_path) -> Path:
    b = tmp_path / "data"
    paths.ensure_dirs(b)
    return b


@pytest.fixture
def remote(tmp_path, gpu) -> Remote:
    config = RemoteConfig(host="gpu", user="lab", repo_dir=str(tmp_path / "repo"), data_dir=gpu.as_posix(),
                          python=Path(sys.executable).as_posix())
    return Remote(config, LocalTransport())


def pull(remote, base, step=10000, part="model", **kwargs) -> int:
    return checkpoint_sync.pull(RUN, step, part, remote, base, **kwargs)


def lines(capsys) -> tuple[list[str], str]:
    out = capsys.readouterr()
    return out.out.splitlines(), out.err


def record(base: Path, step=10000) -> dict:
    return json.loads((paths.checkpoint_dir(RUN, step, base) / checkpoint_sync.MANIFEST_NAME).read_text("utf-8"))


# --- the job ---

def test_pull_model_part(gpu, base, remote, capsys):
    run = write_run(gpu)
    assert pull(remote, base) == 0
    out, err = lines(capsys)
    final = paths.checkpoint_dir(RUN, 10000, base)
    assert sorted(p.name for p in final.iterdir()) == [checkpoint_sync.MANIFEST_NAME, "pretrained_model"]
    host = dataset_manifest.describe(str(run / "lerobot/checkpoints/010000/pretrained_model"), dataset_manifest.manifest(
        str(run / "lerobot/checkpoints/010000/pretrained_model")))
    local = dataset_manifest.describe(str(final / "pretrained_model"),
                                      dataset_manifest.manifest(str(final / "pretrained_model")))
    assert local["fingerprint"] == host["fingerprint"]

    rec = record(base)
    assert rec["run"] == RUN and rec["step"] == 10000 and rec["part"] == "model" and rec["parts"] == ["pretrained_model"]
    assert rec["part_manifests"]["pretrained_model"]["fingerprint"] == host["fingerprint"]
    assert rec["host"] == "lab@gpu" and rec["source_path"].endswith("/runs/h0_pick_s0/lerobot/checkpoints/010000")
    assert rec["run_config"] == {"method": "h0", "seed": 0, "dataset": "local/pick_v1", "dataset_root": None,
                                 "base": "lerobot/pi05_base", "steps": 10000, "batch_size": None,
                                 "training_git_commit": "abc123", "training_git_dirty": False}
    assert rec["file_count"] == 3 and rec["total_bytes"] == host["total_bytes"] and rec["pulled_at"]
    # The checkpoint fingerprint is the step directory's, without the manifest file.
    (final / checkpoint_sync.MANIFEST_NAME).rename(base / "moved.json")
    assert dataset_manifest.describe(str(final), dataset_manifest.manifest(str(final)))["fingerprint"] == rec["fingerprint"]
    (base / "moved.json").rename(final / checkpoint_sync.MANIFEST_NAME)

    phases = [l.split()[1] for l in out if l.startswith("PROGRESS")]
    assert {"phase=hash", "phase=check", "phase=transfer", "phase=verify"} <= set(phases)
    assert out[-1] == f"PULLED fingerprint={rec['fingerprint']} path={final} already=false"
    assert not paths.checkpoint_incoming_dir(RUN, 10000, base).exists()
    assert not (paths.checkpoints_dir(base) / ".incoming" / RUN).exists()

    (entry,) = checkpoint_sync.local_checkpoints(base)
    assert entry["state"] == "on_this_machine" and entry["fingerprint"] == rec["fingerprint"]


def test_pull_full_then_already_pulled(gpu, base, remote, capsys):
    write_run(gpu)
    assert pull(remote, base, part="full") == 0
    rec = record(base)
    assert rec["part"] == "full" and rec["parts"] == ["pretrained_model", "training_state"]
    capsys.readouterr()

    remote.transport.transferred = ["sentinel"]
    calls = []
    original = remote.transport.pull
    remote.transport.pull = lambda *a, **k: calls.append(a) or original(*a, **k)
    assert pull(remote, base, part="full") == 0
    out, err = lines(capsys)
    assert calls == [] and "already pulled" in err
    assert out[-1].endswith("already=true") and f"fingerprint={rec['fingerprint']}" in out[-1]
    # The model part alone is also already here.
    assert pull(remote, base, part="model") == 0 and calls == []


def test_model_then_full_adds_only_the_training_state(gpu, base, remote, capsys):
    write_run(gpu)
    assert pull(remote, base) == 0
    model_fp = record(base)["part_manifests"]["pretrained_model"]["fingerprint"]
    remote.transport.transferred = []
    assert pull(remote, base, part="full") == 0
    assert all(rel.startswith(("optimizer", "training_step")) for rel in remote.transport.transferred)
    rec = record(base)
    assert rec["part"] == "full" and rec["part_manifests"]["pretrained_model"]["fingerprint"] == model_fp


def test_different_local_copy_is_refused(gpu, base, remote, capsys):
    run = write_run(gpu)
    assert pull(remote, base) == 0
    # The host's copy changed (it never should): the local one is immutable.
    (run / "lerobot/checkpoints/010000/pretrained_model/config.json").write_text("{}", encoding="utf-8")
    before = record(base)
    capsys.readouterr()
    assert pull(remote, base) == 2
    _, err = lines(capsys)
    assert "immutable" in err and "delete the local copy" in err
    assert record(base) == before


def test_live_run_is_refused(gpu, base, remote, capsys):
    write_run(gpu, status="running", result=False)
    # A live job on this machine trains it.
    job = Job(id="j1", spec=JobSpec(kind=JobKind.TRAIN, cmd="bash scripts/train.sh", executor=Executor.SSH,
                                    run_dir=f"{gpu.as_posix()}/runs/{RUN}", host="lab@gpu"), status=JobStatus.RUNNING)
    assert pull(remote, base, jobs=[job]) == 2
    assert "still training" in lines(capsys)[1]
    assert not paths.checkpoint_dir(RUN, 10000, base).exists()


def test_live_host_record_is_refused(gpu, base, remote, monkeypatch):
    write_run(gpu, status="running", result=False)
    from lab.core import catalog as host_catalog
    real = host_catalog.read_catalog

    def with_live_job(r, *a, **k):
        cat = real(r, *a, **k)
        cat.gpu_jobs = [{"kind": "train", "run_dir": f"{gpu.as_posix()}/runs/{RUN}", "cmd": None}]
        return cat

    monkeypatch.setattr(checkpoint_sync, "read_catalog", with_live_job)
    assert pull(remote, base, jobs=[]) == 2


def test_ended_unknown_run_is_allowed(gpu, base, remote):
    # Files say running, but nothing on the host trains it: ended without a result.
    write_run(gpu, status="running", result=False)
    assert pull(remote, base, jobs=[]) == 0
    assert record(base)["fingerprint"]


@pytest.mark.parametrize("bad", ["../x", "/etc", "lerobot/../../other", "lerobot\\checkpoints\\010000", "."])
def test_bad_checkpoint_paths_are_refused(gpu, base, remote, capsys, bad):
    write_run(gpu, last_path=bad)
    assert pull(remote, base) == 2
    assert "invalid path" in lines(capsys)[1]
    assert not paths.checkpoint_incoming_dir(RUN, 10000, base).exists()


def test_full_on_a_pruned_step_is_refused(gpu, base, remote, capsys):
    write_run(gpu)
    assert pull(remote, base, step=5000, part="full") == 2
    assert "weights only" in lines(capsys)[1]
    assert pull(remote, base, step=5000, part="model") == 0


def test_unknown_step_fake_and_missing_runs_are_refused(gpu, base, remote, capsys):
    write_run(gpu)
    assert pull(remote, base, step=123) == 2
    assert "not in checkpoints.json" in lines(capsys)[1]
    assert checkpoint_sync.pull("nope", 10000, "model", remote, base) == 2
    write_run(gpu, "fake_run", fake=True)
    assert checkpoint_sync.pull("fake_run", 10000, "model", remote, base) == 2
    assert "fake" in lines(capsys)[1]


def test_corrupted_transfer_fails_verify_and_moves_nothing(gpu, base, remote, capsys):
    write_run(gpu)
    original = remote.transport.pull

    def corrupting(src, dest, *a, **k):
        method = original(src, dest, *a, **k)
        (dest / "config.json").write_text('{"type": "tampered"}', encoding="utf-8")
        return method

    remote.transport.pull = corrupting
    assert pull(remote, base) == 1
    _, err = lines(capsys)
    assert "does not match" in err and "content differs: config.json" in err
    assert not paths.checkpoint_dir(RUN, 10000, base).exists()
    assert (paths.checkpoint_incoming_dir(RUN, 10000, base) / "pretrained_model").is_dir()


def test_interrupted_transfer_resumes_from_incoming(gpu, base, remote, capsys):
    write_run(gpu)
    seen = {"transfer": 0}

    def stop_after_first_file() -> bool:
        return seen["transfer"] >= 2

    original = remote.transport.pull

    def counting(src, dest, total, progress, log):
        def wrapped(n):
            seen["transfer"] += 1
            progress(n)
        return original(src, dest, total, wrapped, log)

    remote.transport.pull = counting
    with pytest.raises(TransferStopped):
        pull(remote, base, stopped=stop_after_first_file)
    staging = paths.checkpoint_incoming_dir(RUN, 10000, base)
    staged = sorted(p.name for p in (staging / "pretrained_model").iterdir())
    assert 0 < len(staged) < 3
    assert any(e["state"] == "partial" and e["staging"] for e in checkpoint_sync.local_checkpoints(base))

    remote.transport.pull = original
    remote.transport.transferred = []
    capsys.readouterr()
    assert pull(remote, base) == 0
    assert "resuming from" in lines(capsys)[1]
    assert set(remote.transport.transferred).isdisjoint(staged)
    assert record(base)["fingerprint"]


def test_copy_moved_without_manifest_is_adopted(gpu, base, remote, capsys):
    write_run(gpu)
    assert pull(remote, base) == 0
    final = paths.checkpoint_dir(RUN, 10000, base)
    (final / checkpoint_sync.MANIFEST_NAME).unlink()
    assert checkpoint_sync.local_checkpoints(base)[0]["state"] == "partial"
    remote.transport.transferred = ["sentinel"]
    assert pull(remote, base) == 0
    assert remote.transport.transferred == ["sentinel"] and record(base)["fingerprint"]


def test_not_enough_space_is_refused_before_transfer(gpu, base, remote, capsys, monkeypatch):
    write_run(gpu)
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(checkpoint_sync.shutil, "disk_usage", lambda path: Usage(10**6, 10**6 - 1000, 1000))
    calls = []
    remote.transport.pull = lambda *a, **k: calls.append(a)
    assert pull(remote, base) == 2
    _, err = lines(capsys)
    assert "not enough free space" in err and "Nothing was transferred" in err
    assert calls == [] and not paths.checkpoint_dir(RUN, 10000, base).exists()


def test_unreachable_host_fails(base, remote, capsys, monkeypatch):
    from lab.core.remote import RemoteError

    def down(*a, **k):
        raise RemoteError("cannot reach lab@gpu: timed out")

    monkeypatch.setattr(remote.transport, "catalog", down)
    assert pull(remote, base) == 1
    assert "cannot reach" in lines(capsys)[1]


def test_main_protocol_and_stop(gpu, base, tmp_path, capsys, monkeypatch):
    write_run(gpu)
    config = tmp_path / "remote.yaml"
    config.write_text(json.dumps({"host": "gpu", "user": "lab", "repo_dir": "/r", "data_dir": gpu.as_posix(),
                                  "python": Path(sys.executable).as_posix()}), encoding="utf-8")
    argv = [f"--run={RUN}", "--step=10000", f"--data-base={base}", f"--remote-config={config}", "--transport=local"]
    assert checkpoint_sync.main(argv) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "STATUS started" and out[-1] == "STATUS done exit=0" and out[-2].startswith("PULLED ")

    def stopped(*a, **k):
        raise TransferStopped("stopped")

    monkeypatch.setattr(checkpoint_sync, "pull", stopped)
    assert checkpoint_sync.main(argv) == 143
    assert capsys.readouterr().out.splitlines()[-1] == "STATUS stopped exit=143"
    with pytest.raises(SystemExit):
        checkpoint_sync.main(["--run=../x", "--step=1"])


def test_archive_local_copy_and_partial(gpu, base, remote):
    write_run(gpu)
    assert pull(remote, base) == 0
    out = checkpoint_sync.archive_local(RUN, 10000, base)
    assert not paths.checkpoint_dir(RUN, 10000, base).exists()
    archived = base / out["archive_location"]
    assert (archived / "10000" / checkpoint_sync.MANIFEST_NAME).is_file()
    assert json.loads((archived / "manifest.json").read_text("utf-8"))["which"] == "copy"
    # The host is untouched.
    assert (gpu / "runs" / RUN / "lerobot/checkpoints/010000/pretrained_model/model.safetensors").is_file()
    with pytest.raises(FileNotFoundError):
        checkpoint_sync.archive_local(RUN, 10000, base)
    staging = paths.checkpoint_incoming_dir(RUN, 5000, base)
    staging.mkdir(parents=True)
    checkpoint_sync.archive_local(RUN, 5000, base, which="partial")
    assert not staging.exists()
    with pytest.raises(ValueError):
        checkpoint_sync.archive_local("..", 1, base)


# --- transports ---

def test_local_pull_only_writes_inside_incoming(gpu, tmp_path):
    write_run(gpu)
    with pytest.raises(ValueError):
        LocalTransport().pull(str(gpu), tmp_path / "elsewhere", 0, lambda n: None, print)


def test_rsync_pull_argv(tmp_path):
    t = SshTransport(RemoteConfig(host="gpu", user="lab", repo_dir="/r", data_dir="/d", python="/p", port=2222))
    argv = t.rsync_pull_argv("/d/runs/r 1/lerobot/checkpoints/010000/pretrained_model", Path("/data/x"))
    assert argv[:6] == ["rsync", "-a", "--partial", "--delete", "-s", "--info=progress2"]
    assert argv[-2] == "lab@gpu:/d/runs/r 1/lerobot/checkpoints/010000/pretrained_model/"
    assert argv[-1] == "/data/x/" and "-p 2222" in argv[7]


class _FakeProc:
    """An ssh process whose stdout is a tar stream built here."""

    def __init__(self, data: bytes, rc: int = 0):
        import io
        self.stdout, self.stderr, self.rc = io.BytesIO(data), io.BytesIO(b""), rc

    def wait(self, timeout=None):
        return self.rc

    def poll(self):
        return self.rc

    def terminate(self):
        pass


def _tar_bytes(build) -> bytes:
    import io
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        build(tf)
    return buf.getvalue()


def _ssh(monkeypatch, data: bytes) -> SshTransport:
    t = SshTransport(RemoteConfig(host="gpu", user="lab", repo_dir="/r", data_dir="/d", python="/p"))
    monkeypatch.setattr(t, "_start", lambda argv, **kw: _FakeProc(data))
    monkeypatch.setattr(t, "_rsync_compatible", lambda local: False)
    monkeypatch.setattr(t, "remote_has", lambda program: False)
    return t


def test_tar_pull_unpacks_regular_files(tmp_path, monkeypatch):
    src = tmp_path / "src"
    write(src / "a.json", {"x": 1})
    write(src / "sub" / "b.bin", "bytes")
    data = _tar_bytes(lambda tf: tf.add(src, arcname="."))
    dest = tmp_path / "data" / "checkpoints" / ".incoming" / "r" / "1" / "pretrained_model"
    write(dest / "leftover", "old")  # tar does not resume: an earlier attempt is replaced
    seen = []
    assert _ssh(monkeypatch, data).pull("/d/x", dest, len(data), seen.append, lambda m: None) == "tar"
    assert sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()) == ["a.json", "sub/b.bin"]
    assert seen[-1] == 100


@pytest.mark.parametrize("kind", ["symlink", "escape"])
def test_tar_pull_refuses_links_and_escapes(tmp_path, monkeypatch, kind):
    import io
    import tarfile

    def build(tf):
        if kind == "symlink":
            info = tarfile.TarInfo("./link")
            info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tf.addfile(info)
        else:
            info = tarfile.TarInfo("../../outside.txt")
            info.size = 3
            tf.addfile(info, io.BytesIO(b"bad"))

    dest = tmp_path / "data" / "checkpoints" / ".incoming" / "r" / "1" / "pretrained_model"
    from lab.core.remote import RemoteError
    with pytest.raises(RemoteError):
        _ssh(monkeypatch, _tar_bytes(build)).pull("/d/x", dest, 10, lambda n: None, lambda m: None)
    assert not (tmp_path / "data" / "checkpoints" / ".incoming" / "outside.txt").exists()


# --- runner ---

def test_pull_conflicts_with_dataset_sync_and_itself(tmp_path):
    paths.ensure_dirs(tmp_path)
    executor = LocalExecutor(repo_root=tmp_path)
    runner = Runner(JobStore(paths.jobs_ledger(tmp_path)), {Executor.LOCAL: executor}, tmp_path, tmp_path)
    sleep = subprocess.list2cmdline([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        runner.submit(JobSpec(kind=JobKind.SYNC, cmd=sleep, label="sync a"))
        with pytest.raises(JobConflict):
            runner.submit(JobSpec(kind=JobKind.CHECKPOINT_PULL, cmd=sleep, label="pull a"))
        for proc in executor._procs.values():
            proc.kill()
            proc.wait()
        runner.refresh()
        runner.submit(JobSpec(kind=JobKind.CHECKPOINT_PULL, cmd=sleep, label="pull b"))
        with pytest.raises(JobConflict):
            runner.submit(JobSpec(kind=JobKind.CHECKPOINT_PULL, cmd=sleep, label="pull c"))
        with pytest.raises(JobConflict):
            runner.submit(JobSpec(kind=JobKind.SYNC, cmd=sleep, label="sync b"))
        runner.submit(JobSpec(kind=JobKind.CONVERT, cmd=sleep, label="other kinds are not blocked"))
    finally:
        for proc in executor._procs.values():
            proc.kill()
            proc.wait()


# --- API ---

@pytest.fixture
def api(tmp_path, gpu, base):
    config = tmp_path / "remote.yaml"
    config.write_text(json.dumps({"host": "gpu", "user": "lab", "repo_dir": str(tmp_path / "repo"),
                                  "data_dir": gpu.as_posix(), "python": Path(sys.executable).as_posix()}),
                      encoding="utf-8")
    with TestClient(create_app(base, remote_config=config, remote_transport="local")) as client:
        yield client


def wait_done(client, job_id, timeout_s=60) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] != "running":
            return job
        time.sleep(0.2)
    raise AssertionError("pull job did not finish")


def test_api_pull_list_markers_and_delete(api, gpu, base):
    write_run(gpu)
    job = api.post("/api/checkpoints/pull", json={"run": RUN, "step": 10000, "part": "model"})
    assert job.status_code == 201, job.text
    job = job.json()
    assert job["spec"]["kind"] == "checkpoint_pull" and job["spec"]["executor"] == "local"
    assert job["spec"]["metadata"] == {"run": RUN, "step": 10000, "part": "model"}
    finished = wait_done(api, job["id"])
    log = api.get(f"/api/jobs/{job['id']}/logs", params={"tail_lines": 1000}).json()["content"]
    assert finished["status"] == "done", log
    assert "PROGRESS phase=transfer percent=100" in log and "already=false" in log

    local = api.get("/api/checkpoints/local").json()
    (entry,) = local["checkpoints"]
    assert entry["state"] == "on_this_machine" and entry["fingerprint"] == record(base)["fingerprint"]
    assert local["jobs"][0]["id"] == job["id"]

    checkpoints = api.get(f"/api/train/host-runs/{RUN}/checkpoints").json()
    assert checkpoints["local"]["10000"]["state"] == "on_this_machine" and "5000" not in checkpoints["local"]
    (run,) = api.get("/api/train/runs").json()["runs"]
    assert run["local_checkpoints"] == 1

    again = wait_done(api, api.post("/api/checkpoints/pull", json={"run": RUN, "step": 10000}).json()["id"])
    assert again["status"] == "done"
    assert "already=true" in api.get(f"/api/jobs/{again['id']}/logs").json()["content"]

    assert api.delete(f"/api/checkpoints/local/{RUN}/10000").status_code == 200
    assert api.get("/api/checkpoints/local").json()["checkpoints"] == []
    assert api.delete(f"/api/checkpoints/local/{RUN}/10000").status_code == 404
    assert (gpu / "runs" / RUN / "lerobot/checkpoints/010000/pretrained_model").is_dir()


def test_api_refusals(api, gpu, base):
    write_run(gpu)
    full = api.post("/api/checkpoints/pull", json={"run": RUN, "step": 5000, "part": "full"})
    assert full.status_code == 409 and "weights only" in full.json()["detail"]
    assert api.post("/api/checkpoints/pull", json={"run": "..", "step": 1}).status_code == 422
    assert api.post("/api/checkpoints/pull", json={"run": RUN, "step": -1}).status_code == 422
    assert api.post("/api/checkpoints/pull", json={"run": RUN, "step": 1, "part": "x"}).status_code == 422
    assert api.post("/api/checkpoints/pull", json={"run": "nope", "step": 1}).status_code == 409

    runner = api.app.state.runner
    sleep = subprocess.list2cmdline([sys.executable, "-c", "import time; time.sleep(30)"])
    busy = runner.submit(JobSpec(kind=JobKind.SYNC, cmd=sleep, label="sync other"))
    try:
        conflict = api.post("/api/checkpoints/pull", json={"run": RUN, "step": 10000})
        assert conflict.status_code == 409 and "sync" in conflict.json()["detail"]
    finally:
        runner.stop(busy.id)
    pulling = runner.submit(JobSpec(kind=JobKind.CHECKPOINT_PULL, cmd=sleep, label="pull other"))
    try:
        paths.checkpoint_incoming_dir(RUN, 10000, base).mkdir(parents=True)
        refused = api.delete(f"/api/checkpoints/local/{RUN}/10000", params={"which": "partial"})
        assert refused.status_code == 409
    finally:
        runner.stop(pulling.id)
    assert api.delete(f"/api/checkpoints/local/{RUN}/10000", params={"which": "partial"}).status_code == 200


def test_api_live_run_refused(api, gpu):
    write_run(gpu, status="running", result=False)
    api.app.state.runner.store.save(Job(
        id="live", spec=JobSpec(kind=JobKind.TRAIN, cmd="x", executor=Executor.SSH,
                                run_dir=f"{gpu.as_posix()}/runs/{RUN}", host="lab@gpu"),
        status=JobStatus.RUNNING, pid=None))
    refused = api.post("/api/checkpoints/pull", json={"run": RUN, "step": 10000})
    assert refused.status_code == 409 and "still training" in refused.json()["detail"]
