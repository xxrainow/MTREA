"""Exercise tool preparation with local release fixtures, without network or servers."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import tomllib
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
PWSH = os.environ.get("MTREA_TEST_PWSH") or shutil.which("pwsh")
BASH = shutil.which("bash")


def executable(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\n" + content)
    path.chmod(0o755)


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout with spaces"
    (root / "tools" / "dev").mkdir(parents=True)
    for name in ("bootstrap.sh", "bootstrap.ps1"):
        shutil.copyfile(ROOT / "tools" / "dev" / name, root / "tools" / "dev" / name)
    (root / ".node-version").write_text("26.15.1\n")
    (root / ".uv-version").write_text("0.12.19\n")
    (root / ".python-version").write_text("3.12.9\n")
    (root / "lab" / "web").mkdir(parents=True)
    (root / "lab" / "web" / "package.json").write_text(json.dumps({
        "engines": {"node": "26.15.1", "npm": "11.21.3"},
    }))
    return root


def manifest(path, filename):
    value = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"{value}  {filename}\n"


@pytest.fixture
def bash_release(checkout, tmp_path):
    fixtures = tmp_path / "releases"
    fixtures.mkdir()
    source = tmp_path / "archive-source"
    node = source / "node-v26.15.1-darwin-arm64"
    executable(node / "bin" / "node", """
if [[ "$1" == --version ]]; then echo v26.15.1
elif [[ "$1" == -e ]]; then echo 11.21.3
elif [[ "$2" == --version ]]; then cat "$(dirname "$1")/version"
elif [[ "$2" == install ]]; then
    [[ "$4" == --prefix && "$5" == "$EXPECTED_NODE_HOME" ]] || exit 80
    printf '%s\\n' "$*" >> "$NPM_INSTALL_LOG"
    echo 11.21.3 > "$(dirname "$1")/version"
else exit 81; fi
""")
    (node / "lib/node_modules/npm/bin").mkdir(parents=True)
    (node / "lib/node_modules/npm/bin/npm-cli.js").write_text("fixture")
    (node / "lib/node_modules/npm/bin/version").write_text("11.19.1\n")
    executable(node / "bin" / "npm", """
exec "$(dirname "$0")/node" "$(dirname "$0")/../lib/node_modules/npm/bin/npm-cli.js" "$@"
""")
    uv = source / "uv-aarch64-apple-darwin"
    executable(uv / "uv", """
if [[ "$1" == --version ]]; then echo 'uv 0.12.19'
else
    printf '%s\\n' "$PWD" "$*" >> "$UV_LOG"
    exit "${CHILD_EXIT:-0}"
fi
""")
    for directory in (node, uv):
        filename = directory.name + ".tar.gz"
        archive = fixtures / filename
        with tarfile.open(archive, "w:gz") as stream:
            stream.add(directory, arcname=directory.name)
        name = "SHASUMS256.txt" if directory == node else filename + ".sha256"
        (fixtures / name).write_text(manifest(archive, filename))
    return fixtures


def run_bash(checkout, fixtures, *args, exact=False, npm_wrong=False, fail_download=False, child_exit=0):
    system = checkout.parent / "old system tools"
    system.mkdir(exist_ok=True)
    executable(system / "node", f"echo v{'26.15.1' if exact else '26.10.0'}\n")
    if exact:
        executable(system / "node", 'if [[ "$1" == -e ]]; then echo 11.21.3; else echo v26.15.1; fi\n')
    executable(system / "npm", f"echo {'11.21.3' if exact and not npm_wrong else '11.19.1'}\n")
    executable(system / "uv", """
if [[ "$1" == --version ]]; then echo 'uv UV_VERSION'
else printf '%s\\n' "$PWD" "$*" >> "$UV_LOG"; exit "${CHILD_EXIT:-0}"; fi
""".replace("UV_VERSION", "0.12.19" if exact else "0.12.18"))
    harness = f"""
set -euo pipefail
source {shlex.quote(str(checkout / 'tools/dev/bootstrap.sh'))}
bootstrap_platform() {{ printf '%s\\n' darwin-arm64 aarch64-apple-darwin; }}
bootstrap_download() {{
    printf '%s\\n' "$1" >> "$DOWNLOAD_LOG"
    if [[ "$FAIL_DOWNLOAD" == 1 ]]; then return 72; fi
    cp "$FIXTURES/${{1##*/}}" "$2"
}}
bootstrap_main "$@"
"""
    env = {**os.environ, "PATH": str(system) + ":/usr/bin:/bin:/usr/sbin:/sbin",
           "FIXTURES": str(fixtures), "FAIL_DOWNLOAD": "1" if fail_download else "0",
           "EXPECTED_NODE_HOME": str(checkout / ".dev-tools/node-v26.15.1-darwin-arm64"),
           "DOWNLOAD_LOG": str(checkout / "downloads.log"),
           "NPM_INSTALL_LOG": str(checkout / "npm-install.log"),
           "UV_LOG": str(checkout / "uv.log"), "CHILD_EXIT": str(child_exit)}
    return subprocess.run([BASH, "-c", harness, "bootstrap-test", *args], env=env,
                          capture_output=True, text=True, timeout=20)


@pytest.mark.skipif(not BASH or os.name == "nt", reason="Bash/macOS tool layout")
def test_bash_reuses_exact_tools_and_delegates_setup(checkout, bash_release):
    result = run_bash(checkout, bash_release, "setup", exact=True)
    assert result.returncode == 0, result.stderr
    assert not (checkout / "downloads.log").exists()
    assert not (checkout / "npm-install.log").exists()
    assert (checkout / "uv.log").read_text().splitlines() == [
        str(checkout), "run --locked --extra server python tools/dev/dev.py setup",
    ]


@pytest.mark.skipif(not BASH or os.name == "nt", reason="Bash/macOS tool layout")
def test_bash_wrong_versions_prepare_private_tools_and_reuse_cache(checkout, bash_release):
    first = run_bash(checkout, bash_release, "tools")
    assert first.returncode == 0, first.stderr
    assert "npm@11.21.3" in (checkout / "npm-install.log").read_text()
    assert len((checkout / "downloads.log").read_text().splitlines()) == 4
    assert not (checkout / "uv.log").exists()
    second = run_bash(checkout, bash_release, "run", "--fake", fail_download=True)
    assert second.returncode == 0, second.stderr
    assert len((checkout / "downloads.log").read_text().splitlines()) == 4
    assert (checkout / "uv.log").read_text().splitlines()[-1].endswith("tools/dev/dev.py run --fake")
    assert len((checkout / "npm-install.log").read_text().splitlines()) == 1
    assert "26.10.0" in (checkout.parent / "old system tools/node").read_text()
    assert not list((checkout / ".dev-tools").glob(".staging*"))


@pytest.mark.skipif(not BASH or os.name == "nt", reason="Bash/macOS tool layout")
def test_bash_matching_node_with_wrong_npm_is_prepared_privately(checkout, bash_release):
    result = run_bash(checkout, bash_release, "tools", exact=True, npm_wrong=True)
    assert result.returncode == 0, result.stderr
    assert (checkout / ".dev-tools/node-v26.15.1-darwin-arm64/bin/node").exists()
    assert "11.19.1" in (checkout.parent / "old system tools/npm").read_text()
    assert "npm@11.21.3" in (checkout / "npm-install.log").read_text()


@pytest.mark.skipif(not BASH or os.name == "nt", reason="Bash/macOS tool layout")
@pytest.mark.parametrize("failure", ["checksum", "download"])
def test_bash_failed_download_is_not_published_and_retry_works(checkout, bash_release, failure):
    original = (bash_release / "SHASUMS256.txt").read_text()
    if failure == "checksum":
        (bash_release / "SHASUMS256.txt").write_text("0" * 64 + "  node-v26.15.1-darwin-arm64.tar.gz\n")
    failed = run_bash(checkout, bash_release, "setup", fail_download=failure == "download")
    assert failed.returncode != 0
    assert not list((checkout / ".dev-tools").glob("node-*"))
    assert not list((checkout / ".dev-tools").glob(".staging*"))
    assert not (checkout / "uv.log").exists()
    (bash_release / "SHASUMS256.txt").write_text(original)
    retry = run_bash(checkout, bash_release, "setup")
    assert retry.returncode == 0, retry.stderr


@pytest.mark.skipif(not BASH or os.name == "nt", reason="Bash/macOS tool layout")
def test_bash_child_failure_and_invalid_arguments(checkout, bash_release):
    result = run_bash(checkout, bash_release, "setup", exact=True, child_exit=23)
    assert result.returncode == 23
    for args in (("setup", "--fake"), ("tools", "--robot"), ("run", "--fake", "--robot"), ("run", "--robot", "--fake")):
        assert run_bash(checkout, bash_release, *args).returncode == 2
    assert not (checkout / "downloads.log").exists()


@pytest.mark.skipif(not BASH or os.name == "nt", reason="Bash/macOS tool layout")
@pytest.mark.parametrize("action", ["setup", "run"])
def test_bash_robot_uses_separate_locked_project(checkout, bash_release, action):
    result = run_bash(checkout, bash_release, action, "--robot", exact=True)
    assert result.returncode == 0, result.stderr
    assert (checkout / "uv.log").read_text().splitlines() == [
        str(checkout), f"run --locked --project tools/robot --python 3.12.9 python tools/dev/dev.py {action}",
    ]
    failed = run_bash(checkout, bash_release, action, "--robot", exact=True, child_exit=23)
    assert failed.returncode == 23
    assert "setup complete" not in failed.stdout


@pytest.mark.skipif(not BASH or os.name == "nt", reason="Bash wrapper")
@pytest.mark.parametrize(("system", "machine", "expected"), [
    ("Darwin", "arm64", ["darwin-arm64", "aarch64-apple-darwin"]),
    ("Darwin", "x86_64", ["darwin-x64", "x86_64-apple-darwin"]),
    ("Linux", "aarch64", ["linux-arm64", "aarch64-unknown-linux-gnu"]),
    ("Linux", "x86_64", ["linux-x64", "x86_64-unknown-linux-gnu"]),
    ("Linux", "riscv64", None),
])
def test_bash_selects_release_for_platform(system, machine, expected):
    result = subprocess.run([BASH, "-c", f"""
source {shlex.quote(str(ROOT / 'tools/dev/bootstrap.sh'))}
uname() {{ if [[ "$1" == -s ]]; then echo {system}; else echo {machine}; fi; }}
bootstrap_platform
"""], capture_output=True, text=True, timeout=20)
    assert (result.returncode == 0) == (expected is not None)
    assert result.stdout.split() == (expected or [])


@pytest.mark.skipif(not BASH or os.name == "nt", reason="Bash wrapper")
def test_bash_names_missing_linux_library_and_keeps_tools_for_retry(checkout, tmp_path):
    node_home = checkout / ".dev-tools/node-v26.15.1-linux-x64"
    executable(node_home / "bin/node", "echo 'libatomic.so.1: cannot open shared object file' >&2; exit 127\n")
    system = tmp_path / "empty"
    system.mkdir()
    result = subprocess.run([BASH, "-c", f"""
set -euo pipefail
source {shlex.quote(str(checkout / 'tools/dev/bootstrap.sh'))}
bootstrap_platform() {{ printf '%s\\n' linux-x64 x86_64-unknown-linux-gnu; }}
bootstrap_main setup
"""], env={**os.environ, "PATH": f"{system}:/usr/bin:/bin:/usr/sbin:/sbin"},
        capture_output=True, text=True, timeout=20)
    assert result.returncode != 0
    assert "sudo apt install -y libatomic1" in result.stderr
    assert node_home.is_dir()


def test_robot_lock_needs_no_compiler_on_linux():
    packages = tomllib.loads((ROOT / "tools/robot/uv.lock").read_text())["package"]
    pynput = next(p for p in packages if p["name"] == "pynput")
    assert [d["marker"] for d in pynput["dependencies"] if d["name"] == "evdev"] == ["sys_platform == 'never'"]


def test_robot_lock_pins_lerobot():
    packages = tomllib.loads((ROOT / "tools/robot/uv.lock").read_text())["package"]
    assert [p["version"] for p in packages if p["name"] == "lerobot"] == ["0.6.1"]


@pytest.fixture
def windows_release(tmp_path):
    fixtures = tmp_path / "windows-releases"
    fixtures.mkdir()
    files = {
        "node-v26.15.1-win-x64.zip": {
            "node-v26.15.1-win-x64/node.exe": "v26.15.1",
            "node-v26.15.1-win-x64/node_modules/npm/bin/npm-cli.js": "11.19.1",
        },
        "uv-x86_64-pc-windows-msvc.zip": {"uv.exe": "uv 0.12.19"},
    }
    for filename, entries in files.items():
        archive = fixtures / filename
        with zipfile.ZipFile(archive, "w") as stream:
            for name, value in entries.items():
                stream.writestr(name, value)
        name = "SHASUMS256.txt" if filename.startswith("node-") else filename + ".sha256"
        (fixtures / name).write_text(manifest(archive, filename))
    return fixtures


def run_powershell(checkout, fixtures, action="setup", *, exact=False, wrong=False, corrupt=False, fake=True, robot=False, node_arch="x64"):
    def quote(value):
        return "'" + str(value).replace("'", "''") + "'"

    if corrupt:
        (fixtures / "SHASUMS256.txt").write_text("0" * 64 + "  node-v26.15.1-win-x64.zip\n")
    harness = checkout.parent / "harness.ps1"
    harness.write_text(f"""
$ErrorActionPreference = 'Stop'
. {quote(checkout / 'tools/dev/bootstrap.ps1')}
$env:FIXTURES = {quote(fixtures)}
$script:ExactTools = ${str(exact).lower()}
$script:WrongTools = ${str(wrong).lower()}
function Get-BootstrapPlatform {{ return @{{Node='{node_arch}'; Uv='x86_64-pc-windows-msvc'}} }}
function Get-Command {{
    param($Name, $CommandType, $ErrorAction)
    if ($script:ExactTools -or $script:WrongTools) {{ return [pscustomobject]@{{Source=(Join-Path $script:BootstrapRoot "system/$Name")}} }}
    return $null
}}
function Get-BootstrapVersion {{
    param($Executable, $Arguments=@('--version'))
    if ($Executable -like '*system*') {{
        if ($Executable -like '*uv') {{ if ($script:WrongTools) {{ return 'uv 0.12.18' }}; return 'uv 0.12.19' }}
        if ($Arguments[0] -like '*npm-cli.js') {{ if ($script:WrongTools) {{ return '11.19.1' }}; return '11.21.3' }}
        if ($script:WrongTools) {{ return 'v26.10.0' }}
        return 'v26.15.1'
    }}
    if ($Arguments[0] -like '*npm-cli.js') {{ return (Get-Content -LiteralPath $Arguments[0] -Raw).Trim() }}
    return (Get-Content -LiteralPath $Executable -Raw).Trim()
}}
function Get-BootstrapDownload {{
    param($Url, $Destination)
    Add-Content -LiteralPath (Join-Path $script:BootstrapRoot 'downloads.log') -Value $Url
    Copy-Item -LiteralPath (Join-Path $env:FIXTURES ($Url.Split('/')[-1])) -Destination $Destination
}}
function Invoke-BootstrapCommand {{
    param($Executable, $Arguments)
    if ($Arguments[0] -like '*npm-cli.js') {{
        if ($Arguments[4] -notlike '*checkout with spaces*.dev-tools*') {{ throw 'Wrong npm prefix' }}
        Set-Content -LiteralPath $Arguments[0] -Value '11.21.3'
    }}
    [pscustomobject]@{{executable=$Executable; arguments=$Arguments; cwd=(Get-Location).Path}} |
        ConvertTo-Json -Compress | Add-Content -LiteralPath (Join-Path $script:BootstrapRoot 'commands.jsonl')
}}
$system = Join-Path $script:BootstrapRoot 'system/node_modules/npm/bin'
New-Item -ItemType Directory -Path $system -Force | Out-Null
Set-Content -LiteralPath (Join-Path $system 'npm-cli.js') -Value '11.21.3'
$previousPath = $env:PATH
$previousLocation = (Get-Location).Path
try {{
    Invoke-Bootstrap {quote(action)} ${str(fake).lower()} ${str(robot).lower()}
    if ($env:PATH -cne $previousPath -or (Get-Location).Path -ne $previousLocation) {{ throw 'Leaked process settings' }}
}} catch {{
    if ($env:PATH -cne $previousPath -or (Get-Location).Path -ne $previousLocation) {{ throw 'Leaked process settings' }}
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}}
""")
    return subprocess.run([PWSH, "-NoLogo", "-NoProfile", "-File", str(harness)],
                          capture_output=True, text=True, timeout=30)


@pytest.mark.skipif(not PWSH, reason="PowerShell is not installed")
@pytest.mark.parametrize("state", ["missing", "wrong", "exact"])
def test_powershell_prepares_or_reuses_tools_and_delegates_fake_run(checkout, windows_release, state):
    result = run_powershell(checkout, windows_release, "run", exact=state == "exact", wrong=state == "wrong")
    assert result.returncode == 0, result.stderr
    commands = [json.loads(line) for line in (checkout / "commands.jsonl").read_text().splitlines()]
    assert commands[-1]["arguments"] == [
        "run", "--locked", "--extra", "server", "python", "tools/dev/dev.py", "run", "--fake",
    ]
    assert commands[-1]["cwd"] == str(checkout)
    if state == "exact":
        assert not (checkout / "downloads.log").exists()
        assert len(commands) == 1
    else:
        assert len((checkout / "downloads.log").read_text().splitlines()) == 4
        assert "npm@11.21.3" in commands[0]["arguments"]
        assert "26.15.1" in commands[0]["executable"]
    assert not list((checkout / ".dev-tools").glob(".staging*"))


@pytest.mark.skipif(not PWSH, reason="PowerShell is not installed")
@pytest.mark.parametrize("action", ["setup", "run"])
def test_powershell_robot_uses_separate_locked_project(checkout, windows_release, action):
    result = run_powershell(checkout, windows_release, action, exact=True, fake=False, robot=True)
    assert result.returncode == 0, result.stderr
    command = json.loads((checkout / "commands.jsonl").read_text())
    assert command["arguments"] == [
        "run", "--locked", "--project", "tools/robot", "--python", "3.12.9", "python", "tools/dev/dev.py", action,
    ]


@pytest.mark.skipif(not PWSH, reason="PowerShell is not installed")
def test_powershell_robot_refuses_arm64_before_downloading(checkout, windows_release):
    result = run_powershell(checkout, windows_release, "setup", fake=False, robot=True, node_arch="arm64")
    assert result.returncode != 0
    assert "needs x64 Windows" in result.stderr
    assert not (checkout / "downloads.log").exists()


@pytest.mark.skipif(not PWSH, reason="PowerShell is not installed")
def test_powershell_robot_refuses_fake(checkout, windows_release):
    result = run_powershell(checkout, windows_release, "run", exact=True, robot=True)
    assert result.returncode != 0
    assert not (checkout / "commands.jsonl").exists()


@pytest.mark.skipif(not PWSH, reason="PowerShell is not installed")
def test_powershell_bad_checksum_does_not_publish_tools(checkout, windows_release):
    result = run_powershell(checkout, windows_release, "run", corrupt=True)
    assert result.returncode != 0
    assert "Checksum mismatch" in result.stderr
    assert not list((checkout / ".dev-tools").glob("node-*"))
    assert not list((checkout / ".dev-tools").glob(".staging*"))
    assert not (checkout / "commands.jsonl").exists()
