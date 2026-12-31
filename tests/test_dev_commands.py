"""Development server supervision using isolated HTTP processes, without Lab services."""

import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from unittest.mock import Mock

import psutil
import pytest

spec = importlib.util.spec_from_file_location(
    "mtrea_dev_commands", Path(__file__).resolve().parents[1] / "tools" / "dev" / "dev.py"
)
dev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev)


SERVER = """
from http.server import BaseHTTPRequestHandler, HTTPServer
import sys
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status": "ok"}')
    def log_message(self, *args):
        pass
HTTPServer(('127.0.0.1', int(sys.argv[1])), Handler).serve_forever()
"""
WRAPPER = """
import subprocess, sys
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]])
Path(sys.argv[3]).write_text(str(child.pid))
sys.exit(child.wait())
"""


@pytest.fixture
def ports(monkeypatch):
    with socket.socket() as first, socket.socket() as second:
        first.bind((dev.HOST, 0))
        second.bind((dev.HOST, 0))
        values = first.getsockname()[1], second.getsockname()[1]
    monkeypatch.setattr(dev, "BACKEND_PORT", values[0])
    monkeypatch.setattr(dev, "FRONTEND_PORT", values[1])
    return values


def test_version_mismatch_stops_before_install(tmp_path, monkeypatch, capsys):
    (tmp_path / ".python-version").write_text(sys.version.split()[0])
    (tmp_path / ".node-version").write_text("26.15.1")
    web = tmp_path / "web"
    web.mkdir()
    (web / "package.json").write_text(json.dumps({"engines": {"node": "26.15.1", "npm": "11.21.3"}}))
    monkeypatch.setattr(dev, "ROOT", tmp_path)
    monkeypatch.setattr(dev, "WEB", web)
    monkeypatch.setattr(dev, "tool", lambda name: name)
    monkeypatch.setattr(dev.subprocess, "run", Mock(return_value=subprocess.CompletedProcess([], 0, "v26.10.0\n")))
    start = Mock(side_effect=AssertionError("Must not install with wrong tool versions"))
    monkeypatch.setattr(dev, "start_process", start)
    monkeypatch.setattr(sys, "argv", ["dev.py", "setup"])

    assert dev.main() == 1
    assert "Expected node 26.15.1" in capsys.readouterr().err
    start.assert_not_called()


def test_occupied_port_refuses_start_without_stopping_owner(ports, monkeypatch, tmp_path):
    (tmp_path / "node_modules" / "vite").mkdir(parents=True)
    monkeypatch.setattr(dev, "WEB", tmp_path)
    monkeypatch.setattr(dev.importlib.util, "find_spec", lambda name: object())
    start = Mock(side_effect=AssertionError("Must not spawn when ports are occupied"))
    monkeypatch.setattr(dev, "start_process", start)
    with socket.socket() as owner:
        owner.bind((dev.HOST, ports[1]))
        owner.listen()
        with pytest.raises(dev.DevError, match=f"Port {ports[1]} is unavailable"):
            dev.run_servers("npm", fake=True)
        assert owner.getsockname()[1] == ports[1]
    start.assert_not_called()


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group lifecycle; native Windows requires separate validation")
@pytest.mark.parametrize("failure", ["interrupt", "backend_exit", "frontend_start"])
def test_both_servers_and_descendants_stop(ports, monkeypatch, tmp_path, failure):
    (tmp_path / "node_modules" / "vite").mkdir(parents=True)
    monkeypatch.setattr(dev, "WEB", tmp_path)
    monkeypatch.setattr(dev.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(dev, "STARTUP_TIMEOUT", 5.0)
    monkeypatch.setenv("MTREA_HARDWARE", "real")
    real_start = dev.start_process
    real_wait = dev.wait_ready
    started = []
    pidfiles = []

    def start(argv, cwd, env):
        assert env["MTREA_HARDWARE"] == "fake"
        index = len(started)
        if index == 1 and failure == "frontend_start":
            raise OSError("frontend start failed")
        pidfile = tmp_path / f"child-{index}.pid"
        process = real_start([sys.executable, "-c", WRAPPER, SERVER, str(ports[index]), str(pidfile)], tmp_path, env)
        started.append(process)
        pidfiles.append(pidfile)
        return process

    def ready(url, processes, health=False):
        real_wait(url, processes, health=health)
        if len(processes) == 2:
            if failure == "interrupt":
                raise KeyboardInterrupt
            started[0].terminate()
            started[0].wait(timeout=3)
            dev.ensure_running(processes)

    monkeypatch.setattr(dev, "start_process", start)
    monkeypatch.setattr(dev, "wait_ready", ready)
    error = {"interrupt": KeyboardInterrupt, "backend_exit": dev.DevError, "frontend_start": OSError}[failure]
    try:
        with pytest.raises(error):
            dev.run_servers("npm", fake=True)
        assert os.environ["MTREA_HARDWARE"] == "real"
        assert all(process.poll() is not None for process in started)
        deadline = time.monotonic() + 3
        for pidfile in pidfiles:
            pid = int(pidfile.read_text())
            while time.monotonic() < deadline:
                try:
                    if psutil.Process(pid).status() in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD):
                        break
                except psutil.NoSuchProcess:
                    break
                time.sleep(0.05)
            else:
                pytest.fail(f"Development server child {pid} survived cleanup")
        dev.check_ports()
    finally:
        for process in started:
            dev.stop_process(process)


def test_readiness_timeout_is_reported(ports, monkeypatch):
    monkeypatch.setattr(dev, "STARTUP_TIMEOUT", 0.1)
    with pytest.raises(dev.DevError, match="Timed out waiting"):
        dev.wait_ready(f"http://{dev.HOST}:{ports[0]}/", [])


def test_setup_does_not_repeat_python_sync(monkeypatch):
    process = Mock()
    process.wait.return_value = 0
    start = Mock(return_value=process)
    monkeypatch.setattr(dev, "start_process", start)
    monkeypatch.setattr(dev, "stop_process", Mock())
    monkeypatch.setattr(dev, "npm_command", lambda npm, *args: [npm, *args])
    monkeypatch.setattr(dev, "tool", Mock(side_effect=AssertionError("uv run owns Python synchronization")))

    dev.install("npm")

    start.assert_called_once()
    argv, cwd, _ = start.call_args.args
    assert argv == ["npm", "ci"]
    assert cwd == dev.WEB


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group shutdown")
@pytest.mark.parametrize("cooperative", [True, False])
def test_child_gets_grace_period_after_parent_exits(tmp_path, monkeypatch, cooperative):
    ready = tmp_path / "ready"
    finished = tmp_path / "finished"
    child_code = """
from pathlib import Path
import signal, sys, time
def finish(signum, frame):
    time.sleep(0.15)
    Path(sys.argv[2]).write_text('finished')
    sys.exit(0)
signal.signal(signal.SIGTERM, finish if sys.argv[3] == 'cooperative' else signal.SIG_IGN)
Path(sys.argv[1]).write_text(str(__import__('os').getpid()))
while True:
    time.sleep(0.05)
"""
    wrapper_code = """
import subprocess, sys
child = subprocess.Popen([sys.executable, '-c', *sys.argv[1:]])
sys.exit(child.wait())
"""
    process = dev.start_process([
        sys.executable, "-c", wrapper_code, child_code, str(ready), str(finished),
        "cooperative" if cooperative else "stubborn",
    ], tmp_path, os.environ.copy())
    monkeypatch.setattr(dev, "STOP_TIMEOUT", 1.0)
    real_killpg = os.killpg
    signals = []

    def record_signal(pid, signum):
        if signum != 0:
            signals.append((signum, time.monotonic()))
        return real_killpg(pid, signum)

    monkeypatch.setattr(dev.os, "killpg", record_signal)
    try:
        deadline = time.monotonic() + 5
        while not ready.exists():
            assert process.poll() is None
            assert time.monotonic() < deadline, "Child did not become ready"
            time.sleep(0.02)

        dev.stop_process(process)

        assert process.poll() is not None
        assert signals[0][0] == signal.SIGTERM
        if cooperative:
            assert finished.read_text() == "finished"
            assert all(signum != signal.SIGKILL for signum, _ in signals)
        else:
            assert not finished.exists()
            signum, kill_time = signals[-1]
            assert signum == signal.SIGKILL
            assert kill_time - signals[0][1] >= dev.STOP_TIMEOUT
    finally:
        dev.stop_process(process)


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(dev, "IS_WINDOWS", True)
    monkeypatch.setattr(signal, "CTRL_BREAK_EVENT", 1, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 512, raising=False)


def test_windows_npm_uses_node_cli_with_space_in_path(tmp_path, monkeypatch, windows):
    installation = tmp_path / "Node With Spaces"
    cli = installation / "node_modules" / "npm" / "bin" / "npm-cli.js"
    cli.parent.mkdir(parents=True)
    cli.write_text("")
    node = str(installation / "node.exe")
    monkeypatch.setattr(dev, "tool", lambda name: node)
    argv = dev.npm_command(str(installation / "npm.cmd"), "ci")
    popen = Mock()
    monkeypatch.setattr(subprocess, "Popen", popen)

    dev.start_process(argv, tmp_path, {})

    assert argv == [node, str(cli), "ci"]
    assert popen.call_args.args == (argv,)
    assert popen.call_args.kwargs["creationflags"] == subprocess.CREATE_NEW_PROCESS_GROUP
    assert popen.call_args.kwargs.get("shell", False) is False


def test_windows_missing_npm_cli_is_reported(tmp_path, windows):
    with pytest.raises(dev.DevError, match="Cannot find npm-cli.js"):
        dev.npm_command(str(tmp_path / "npm.cmd"), "ci")


def test_windows_commands_use_single_backend_and_direct_vite(tmp_path, monkeypatch, windows):
    cli = tmp_path / "node_modules" / "vite" / "bin" / "vite.js"
    cli.parent.mkdir(parents=True)
    cli.write_text("")
    monkeypatch.setattr(dev, "WEB", tmp_path)
    monkeypatch.setattr(dev, "tool", lambda name: "node.exe")

    backend = dev.backend_command()
    frontend = dev.frontend_command("npm.cmd")

    assert backend[:4] == [sys.executable, "-m", "uvicorn", "lab.server.main:app"]
    assert "--reload" not in backend
    assert backend[backend.index("--workers") + 1] == "1"
    assert frontend[:2] == ["node.exe", str(cli)]
    assert "npm.cmd" not in frontend
    assert "--strictPort" in frontend


def test_windows_graceful_backend_stop_does_not_kill_tree(monkeypatch, windows):
    process = Mock()
    process.poll.return_value = None
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)

    dev.stop_process(process, tree=False)

    process.send_signal.assert_called_once_with(signal.CTRL_BREAK_EVENT)
    process.wait.assert_called_once_with(timeout=dev.STOP_TIMEOUT)
    process.kill.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize("failure", ["signal", "timeout"])
def test_windows_backend_force_stop_never_uses_taskkill_tree(monkeypatch, windows, failure):
    process = Mock()
    process.poll.return_value = None
    if failure == "signal":
        process.send_signal.side_effect = OSError("No console")
    else:
        process.wait.side_effect = [subprocess.TimeoutExpired("backend", dev.STOP_TIMEOUT), None]
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)

    dev.stop_process(process, tree=False)

    process.kill.assert_called_once()
    run.assert_not_called()


def test_windows_frontend_force_stop_cleans_its_tree(monkeypatch, windows):
    process = Mock(pid=1234)
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("frontend", dev.STOP_TIMEOUT), None]
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)

    dev.stop_process(process)

    assert run.call_args.args[0] == ["taskkill", "/PID", "1234", "/T", "/F"]


@pytest.mark.parametrize("cleanup_failure", [False, True])
def test_windows_run_preserves_fake_settings_and_backend_jobs(tmp_path, monkeypatch, windows, cleanup_failure):
    cli = tmp_path / "node_modules" / "vite" / "bin" / "vite.js"
    cli.parent.mkdir(parents=True)
    cli.write_text("")
    monkeypatch.setattr(dev, "WEB", tmp_path)
    monkeypatch.setattr(dev, "tool", lambda name: "node.exe")
    monkeypatch.setattr(dev.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(dev, "check_ports", Mock())
    monkeypatch.setattr(dev, "wait_ready", Mock())
    monkeypatch.setattr(dev, "ensure_running", Mock(side_effect=dev.DevError("backend exited")))
    monkeypatch.setenv("MTREA_HARDWARE", "real")
    monkeypatch.setenv("UVICORN_RELOAD", "true")
    backend, frontend = Mock(), Mock()
    start = Mock(side_effect=[backend, frontend])
    stop = Mock()
    if cleanup_failure:
        stop.side_effect = [OSError("frontend stop failed"), None]
    monkeypatch.setattr(dev, "start_process", start)
    monkeypatch.setattr(dev, "stop_process", stop)

    message = "Failed to stop Frontend" if cleanup_failure else "backend exited"
    with pytest.raises(dev.DevError, match=message):
        dev.run_servers("npm.cmd", fake=True)

    assert start.call_count == 2
    assert all(call.args[2]["MTREA_HARDWARE"] == "fake" for call in start.call_args_list)
    assert all(call.args[2]["UVICORN_RELOAD"] == "false" for call in start.call_args_list)
    assert os.environ["MTREA_HARDWARE"] == "real"
    assert os.environ["UVICORN_RELOAD"] == "true"
    assert stop.call_args_list[0].args == (frontend,)
    assert stop.call_args_list[0].kwargs == {"tree": True}
    assert stop.call_args_list[1].args == (backend,)
    assert stop.call_args_list[1].kwargs == {"tree": False}


@pytest.mark.skipif(os.name != "nt", reason="Native Windows console process groups")
@pytest.mark.parametrize("force", [False, True])
def test_native_windows_backend_stop_keeps_independent_job(tmp_path, monkeypatch, force):
    ready = tmp_path / "job.pid"
    code = """
import signal, subprocess, sys, time
from pathlib import Path
job = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],
                       creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
signal.signal(signal.SIGBREAK, lambda signum, frame: sys.exit(0))
Path(sys.argv[1]).write_text(str(job.pid))
while True:
    time.sleep(0.05)
"""
    process = dev.start_process([sys.executable, "-c", code, str(ready)], tmp_path, os.environ.copy())
    job = None
    try:
        deadline = time.monotonic() + 5
        while not ready.exists():
            assert process.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.02)
        job = psutil.Process(int(ready.read_text()))
        if force:
            monkeypatch.setattr(process, "send_signal", Mock(side_effect=OSError("No console")))

        dev.stop_process(process, tree=False)

        assert process.poll() is not None
        assert job.is_running()
    finally:
        dev.stop_process(process, tree=False)
        if job is not None:
            try:
                job.kill()
                psutil.wait_procs([job], timeout=5)
            except psutil.NoSuchProcess:
                pass
