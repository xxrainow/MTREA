"""Install and supervise the existing local backend and frontend."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import psutil

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "lab" / "web"
HOST = "127.0.0.1"
BACKEND_PORT = 8001
FRONTEND_PORT = 8080
STARTUP_TIMEOUT = 30.0
STOP_TIMEOUT = 5.0
IS_WINDOWS = os.name == "nt"


class DevError(Exception):
    pass


def tool(name: str) -> str:
    executable = shutil.which(name)
    if executable is None:
        raise DevError(f"{name} is not on PATH. See README.md for prerequisites.")
    return executable


def npm_command(npm: str, *args: str) -> list[str]:
    if not IS_WINDOWS:
        return [npm, *args]
    # Avoid cmd.exe and its quoting rules, including installations under Program Files.
    cli = Path(npm).resolve().parent / "node_modules" / "npm" / "bin" / "npm-cli.js"
    if not cli.is_file():
        raise DevError("Cannot find npm-cli.js beside npm. Use a standard Node.js installation or fnm, then retry.")
    return [tool("node"), str(cli), *args]


def check_versions() -> str:
    python_version = (ROOT / ".python-version").read_text().strip()
    if sys.version.split()[0] != python_version:
        raise DevError(f"Use Python {python_version}; run this script with uv run --locked --extra server.")
    node_version = (ROOT / ".node-version").read_text().strip().removeprefix("v")
    engines = json.loads((WEB / "package.json").read_text())["engines"]
    if engines["node"] != node_version:
        raise DevError(".node-version and package.json engines.node must match.")
    executables = {name: tool(name) for name in ("node", "npm")}
    for name, expected in (("node", node_version), ("npm", engines["npm"])):
        argv = [executables[name], "--version"] if name == "node" else npm_command(executables[name], "--version")
        actual = subprocess.run(
            argv, cwd=ROOT,
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip().removeprefix("v")
        if actual != expected:
            raise DevError(f"Expected {name} {expected}, found {actual}. Select the pinned version first (fnm use).")
    return executables["npm"]


def start_process(argv: list[str], cwd: Path, env: dict[str, str]) -> subprocess.Popen:
    group = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if IS_WINDOWS else {"start_new_session": True}
    )
    return subprocess.Popen(argv, cwd=cwd, env=env, **group)


def process_group_running(process: subprocess.Popen) -> bool:
    if process.poll() is None:
        return True
    # Orphaned zombies cannot clean up or respond to signals.
    for member in psutil.process_iter(["pid", "status"]):
        if member.info["status"] in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD):
            continue
        try:
            if os.getpgid(member.pid) == process.pid:
                return True
        except (ProcessLookupError, PermissionError):
            continue
    return False


def stop_process(process: subprocess.Popen, *, tree: bool = True) -> None:
    if IS_WINDOWS:
        if process.poll() is not None:
            return
        try:
            process.send_signal(signal.CTRL_BREAK_EVENT)
            process.wait(timeout=STOP_TIMEOUT)
        except (OSError, subprocess.TimeoutExpired):
            if tree:
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                )
            elif process.poll() is None:
                # Backend runner jobs own separate groups and must survive our exit.
                process.kill()
            process.wait(timeout=STOP_TIMEOUT)
        return
    # npm and the backend reloader have children in the same process group.
    if not process_group_running(process):
        process.wait()
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    deadline = time.monotonic() + STOP_TIMEOUT
    while process_group_running(process):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            break
        time.sleep(min(0.05, remaining))
    process.wait()


def install(npm: str) -> None:
    # The documented uv run command already synchronizes Python dependencies.
    print(f"Installing in {WEB}: {npm} ci", flush=True)
    process = start_process(npm_command(npm, "ci"), WEB, os.environ.copy())
    try:
        code = process.wait()
        if code:
            raise DevError(f"Installation failed with exit code {code}.")
    finally:
        stop_process(process)
    print("Setup complete. Run: uv run --locked --extra server python tools/dev/dev.py run --fake", flush=True)


def check_ports() -> None:
    for port in (BACKEND_PORT, FRONTEND_PORT):
        with socket.socket() as listener:
            if not IS_WINDOWS:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                listener.bind((HOST, port))
            except OSError:
                raise DevError(f"Port {port} is unavailable. Stop the existing server before starting another.") from None


def ensure_running(processes: list[tuple[str, subprocess.Popen]]) -> None:
    for name, process in processes:
        code = process.poll()
        if code is not None:
            raise DevError(f"{name} exited with code {code}. See its logs above.")


def wait_ready(url: str, processes: list[tuple[str, subprocess.Popen]], health: bool = False) -> None:
    # Loopback probes must not use a user's HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        ensure_running(processes)
        try:
            with opener.open(url, timeout=0.5) as response:
                ready = response.status == 200
                if health:
                    ready = ready and json.loads(response.read(4096)).get("status") == "ok"
                if ready:
                    ensure_running(processes)
                    return
        except (OSError, urllib.error.URLError, ValueError):
            pass
        time.sleep(0.1)
    raise DevError(f"Timed out waiting for {url}. See server logs above.")


def backend_command() -> list[str]:
    argv = [sys.executable, "-m", "uvicorn", "lab.server.main:app",
            "--host", HOST, "--port", str(BACKEND_PORT)]
    if IS_WINDOWS:
        argv += ["--workers", "1"]
    else:
        argv += ["--reload", "--reload-dir", str(ROOT / "lab"), "--reload-dir", str(ROOT / "robot")]
    return argv


def frontend_command(npm: str) -> list[str]:
    if IS_WINDOWS:
        cli = WEB / "node_modules" / "vite" / "bin" / "vite.js"
        if not cli.is_file():
            raise DevError("Vite CLI is missing. Run the setup command first.")
        argv = [tool("node"), str(cli)]
    else:
        argv = [npm, "run", "dev", "--"]
    return [*argv, "--host", HOST, "--port", str(FRONTEND_PORT), "--strictPort"]


def run_servers(npm: str, fake: bool) -> None:
    if importlib.util.find_spec("uvicorn") is None or not (WEB / "node_modules" / "vite").is_dir():
        raise DevError("Server dependencies are missing. Run the setup command first.")
    check_ports()
    env = os.environ.copy()
    if fake:
        env["MTREA_HARDWARE"] = "fake"
    if IS_WINDOWS:
        env["UVICORN_RELOAD"] = "false"
    backend_argv = backend_command()
    frontend_argv = frontend_command(npm)
    processes: list[tuple[str, subprocess.Popen]] = []
    try:
        backend = start_process(backend_argv, ROOT, env)
        processes.append(("Backend", backend))
        wait_ready(f"http://{HOST}:{BACKEND_PORT}/api/health", processes, health=True)
        frontend = start_process(frontend_argv, WEB, env)
        processes.append(("Frontend", frontend))
        wait_ready(f"http://{HOST}:{FRONTEND_PORT}/", processes)
        print(f"\nFrontend: http://{HOST}:{FRONTEND_PORT}\nAPI docs: http://{HOST}:{BACKEND_PORT}/docs", flush=True)
        print(f"Hardware: {env.get('MTREA_HARDWARE', 'real')}. Remote configuration is unchanged.", flush=True)
        if IS_WINDOWS:
            print("Windows backend reload is disabled; restart this command after Python changes.", flush=True)
        print("Both servers are ready. Press Ctrl+C to stop both.", flush=True)
        while True:
            ensure_running(processes)
            time.sleep(0.2)
    finally:
        cleanup_errors = []
        for name, process in reversed(processes):
            try:
                stop_process(process, tree=name != "Backend")
            except (OSError, subprocess.SubprocessError) as exc:
                cleanup_errors.append(f"{name}: {exc}")
        if cleanup_errors:
            raise DevError("Failed to stop " + "; ".join(cleanup_errors))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("setup", help="Install frontend dependencies after uv run prepares Python")
    run = commands.add_parser("run", help="Start both local development servers")
    run.add_argument("--fake", action="store_true", help="Select existing fake hardware/collection mode; remote settings are unchanged")
    args = parser.parse_args()

    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        npm = check_versions()
        if args.command == "setup":
            install(npm)
        else:
            run_servers(npm, args.fake)
        return 0
    except KeyboardInterrupt:
        print("\nDevelopment command stopped.", flush=True)
        return 130
    except (DevError, OSError, subprocess.SubprocessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
