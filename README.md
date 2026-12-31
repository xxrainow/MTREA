# MTREA

Multi-Task Retentive Embodiment Adaptation

## Local development

Use the development helper to install dependencies and run both servers in one
terminal. The individual commands remain available below.

Development automation lives in `tools/dev/`. The `scripts/` directory contains
research entry points such as `train.sh` and `serve_policy.sh`.

### Quick start

Get the code, then choose **one** setup. You do not need both.

| Your computer | Follow |
| --- | --- |
| No robot connected: fake mode or development | [Option A](#option-a-no-robot-fake-mode-or-development) |
| SO-101 arms connected | [Option B](#option-b-robot-pc) |

#### 1. Get the code (everyone, first use only)

Git, repository access and internet access are required. Homebrew, WinGet, fnm,
Python, uv and Node.js do not need to be installed beforehand.

On Ubuntu, install these system packages first:

```bash
sudo apt install -y git curl libatomic1
```

macOS, Ubuntu and Windows:

```bash
git clone https://github.com/xxrainow/MTREA.git
cd MTREA
```

Run all the following commands from this directory. Already cloned? Receive the
shared updates in your existing checkout instead.

#### 2. Set up and run (choose one)

Run `setup` on first use and after dependency changes, and `run` each session.

##### Option A: No robot (fake mode or development)

For UI development and trying the pages with simulated arms.

macOS or Ubuntu, set up:

```bash
bash tools/dev/bootstrap.sh setup
```

macOS or Ubuntu, run:

```bash
bash tools/dev/bootstrap.sh run --fake
```

Windows PowerShell, set up:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\dev\bootstrap.ps1 setup
```

Windows PowerShell, run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\dev\bootstrap.ps1 run -Fake
```

To browse real datasets or work with the GPU server without arms, run without
`--fake` (Windows: `-Fake`). This setup has no LeRobot, so connecting arms,
calibration and recording need Option B.

##### Option B: Robot PC

For a computer connected to the SO-101 arms. It also installs LeRobot, in a
separate environment. Option A's `setup` is not needed.

macOS or Ubuntu, set up:

```bash
bash tools/dev/bootstrap.sh setup --robot
```

macOS or Ubuntu, run:

```bash
bash tools/dev/bootstrap.sh run --robot
```

On Ubuntu, also allow your user to open the arms' serial ports once, then log
out and in:

```bash
sudo usermod -aG dialout $USER
```

Windows PowerShell, set up:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\dev\bootstrap.ps1 setup -Robot
```

Windows PowerShell, run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\dev\bootstrap.ps1 run -Robot
```

After the first start, on each robot PC:

1. On the Devices page, detect both arms' ports. The checked-in ports are macOS
   names; Windows uses `COM` ports and Ubuntu usually `/dev/ttyACM0` and
   `/dev/ttyACM1`.
2. Calibrate both arms on the Devices page.
3. Check both camera previews and adjust `robot/configs/cameras.yaml` if the
   camera numbers differ.

#### 3. Open and stop

After `Both servers are ready`, open http://127.0.0.1:8080. Check
http://127.0.0.1:8080/api/health for `{"status":"ok"}` and
http://127.0.0.1:8080/api/hardware/config for the selected `real`/`fake` mode.
Stop both servers with **Ctrl+C**, then repeat `run` to restart.

Using the GPU host also requires `robot/configs/remote.yaml`, with either option.
These commands do not set up the GPU server.

### Setup details

Supported systems are Apple Silicon/Intel macOS, ARM64/x64 Windows and ARM64/x64
Linux with glibc (checked on Ubuntu 24.04). Option B needs x64 on Windows:
LeRobot's dependencies have no ARM64 Windows packages, so `-Robot` stops there
with an explanation. Native Windows console behavior still requires validation.

#### Tools

The wrapper reuses Node.js/npm only when **both** versions match
`.node-version` and `lab/web/package.json`. Otherwise it downloads the pinned
Node.js distribution into this checkout's ignored `.dev-tools` directory and
adjusts npm there. An existing installation of a different version is preserved.
uv is similarly reused only when it matches `.uv-version`, or downloaded there.
The current pins are Node.js **26.15.1**, npm **11.21.3**, and uv **0.12.19**.

Downloads come from the official Node.js and uv releases, with SHA-256 checks
against their published checksum files before extraction. npm updates use the
official npm registry. The wrapper then runs the existing locked Python and
frontend package setup; uv prepares Python **3.12.9** from `.python-version`.

These wrappers select tools only for their child processes. They do not edit
shell profiles or global PATH, so use the wrapper again in a new terminal;
there is no separate `fnm use` step. `run` checks tools again but does not repeat
`npm ci`. Use `setup` after frontend dependency changes. If you only want to
prepare tools without installing project packages, replace `setup` with `tools`.

On Windows, restart after Python code changes; frontend hot updates remain
enabled. The execution-policy option applies only to that PowerShell process;
organization policies may still restrict script execution.

#### Robot environment

Option B installs LeRobot 0.6.1 (motor control, recording and async inference
client) with the backend into `tools/robot/.venv`, using versions recorded in
`tools/robot/uv.lock`. It is separate from the root `.venv` because LeRobot
requires an older torch. There is no environment to activate: `run --robot`
selects it for the servers it starts. `--robot` cannot be combined with `--fake`.
Without `--fake`, an existing `MTREA_HARDWARE` setting is preserved (default: real).

On Linux the robot environment takes about 5.5 GB, because the torch package
includes CUDA libraries. No compiler is needed: `evdev`, an optional keyboard
backend without Linux wheels, is left out.

`.github/workflows/windows-robot-setup.yml` and `linux-robot-setup.yml` check
setup, LeRobot imports and fake startup on x64 Windows and Ubuntu 24.04. They
have no arms or cameras: calibration, teleoperation, recording and rollout on
Windows and Ubuntu still require validation with real hardware.

After changing dependencies in the root `pyproject.toml` or
`tools/robot/pyproject.toml`, refresh this lock as well:

```bash
uv lock --project tools/robot --python 3.12.9
```

### Manual tool setup and startup (optional)

Use this path if you prefer to manage your own uv and Node.js installations.

Git and repository access are required. Development uses Node.js **26.15.1**
with npm **11.21.3**. Install the tools in step 0, then select the project
versions in step 2. The helper checks these versions and the Python version in
`.python-version`; it does not install uv, fnm, or Node.js, or switch their
versions for you; those responsibilities belong to the bootstrap wrapper above
or your own installation tools. Python can be downloaded automatically by uv
when needed.

#### 0. Install the development tools (first use on this computer)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) to manage
Python and its packages. The Node.js examples below use
[fnm](https://github.com/Schniz/fnm#installation) to install and select Node.js;
fnm itself must be installed before using those commands.

macOS, if Homebrew is already installed:

```bash
brew install uv fnm
```

Windows PowerShell, if WinGet is available:

```powershell
winget install --id astral-sh.uv -e
winget install --id Schniz.fnm -e
```

Homebrew and WinGet are optional installation methods. If unavailable, use the
official uv standalone installer and fnm installation instructions linked above.
Alternatively, install Node.js **26.15.1** directly from the
[official downloads](https://nodejs.org/en/download), check npm in step 2, and
skip the fnm commands. fnm is optional if the required Node.js/npm versions
are already available.

After installing tools, open a new terminal and check `uv --version` and, if
using fnm, `fnm --version`. These installations prepare the tools; they do not
install this project's Python or frontend packages. Step 3 does that.

#### 1. Get the project code (new checkout only)

These commands download the repository and enter its root directory. They work
in both macOS Terminal and Windows PowerShell.

```bash
git clone https://github.com/xxrainow/MTREA.git
cd MTREA
```

Already cloned? Use your existing checkout, receive the shared code updates
through your normal Git workflow, and skip cloning again. Run the commands
below from the repository root, where `pyproject.toml` and `.node-version` live.

#### 2. Prepare the Node.js version

Use the block for your shell. It enables fnm in the current terminal, installs
the version recorded in `.node-version`, and selects it.

macOS Terminal (zsh):

```bash
eval "$(fnm env --shell zsh)"
fnm install
fnm use
```

Windows PowerShell:

```powershell
fnm env --shell powershell | Out-String | Invoke-Expression
fnm install
fnm use
```

After selecting Node.js, check `node --version` and `npm --version` (use
`npm.cmd --version` in PowerShell if npm's script is blocked). Expect
**v26.15.1** and **11.21.3**. Node.js installation includes npm, but `fnm use`
does not guarantee the npm version required by this project.

If npm differs, update it after selecting the project's Node.js version:

macOS/Linux:

```bash
npm install -g npm@11.21.3
```

Windows PowerShell:

```powershell
npm.cmd install -g npm@11.21.3
```

Check the versions again before continuing. The global npm update applies to
the selected Node.js installation, so select it first.

| Command | Purpose | When to run |
| --- | --- | --- |
| The `fnm env` line for your shell | Make fnm available in this terminal | Each new terminal, unless configured in your shell profile |
| `fnm install` | Install the Node.js version from `.node-version` | First use, or when the required version changes |
| `fnm use` | Select that Node.js version for this terminal | Before development in a new terminal |

Linux users can use the same helper commands; initialize fnm for their shell
instead, for example `eval "$(fnm env --shell bash)"` in Bash.

#### 3. Install project packages (first setup; both platforms)

Run this once after cloning, and again after dependency or lockfile changes.
It prepares the Python environment and installs frontend packages. It does not
start the servers. The command is identical in macOS Terminal and PowerShell.

```bash
uv run --locked --extra server python tools/dev/dev.py setup
```

#### 4. Start both servers (daily development; both platforms)

Run this whenever you start development. In a new terminal, initialize fnm and
run `fnm use` as described in step 2 first. There is no need to repeat step 3
unless dependencies have changed.

Normal startup (preserve the current hardware setting; default: real):

```bash
uv run --locked --extra server python tools/dev/dev.py run
```

UI development without robot hardware (select the existing fake mode):

```bash
uv run --locked --extra server python tools/dev/dev.py run --fake
```

Both commands start the backend and frontend together. Keep the terminal open
to see their logs. Actual robot operations still require separate LeRobot and
device setup.

Without `--fake`, the helper inherits `MTREA_HARDWARE` from your shell. If that
variable is already `fake`, omitting the option still uses fake mode. To select
real mode explicitly:

macOS/Linux (applies to this command only):

```bash
MTREA_HARDWARE=real uv run --locked --extra server python tools/dev/dev.py run
```

Windows PowerShell (sets the value for this session):

```powershell
$env:MTREA_HARDWARE = "real"
uv run --locked --extra server python tools/dev/dev.py run
```

On Windows, restart this command after Python code changes. Frontend hot
updates remain enabled. Native Windows validation is still pending.

#### 5. Check the screen and API connection

After `Both servers are ready` appears, open these URLs in your browser:

| URL | Expected result |
| --- | --- |
| http://127.0.0.1:8080 | Application screen |
| http://127.0.0.1:8080/api/health | `{"status":"ok"}` through the frontend proxy |
| http://127.0.0.1:8080/api/hardware/config | `"backend": "real"` or `"backend": "fake"`, matching the selected hardware mode |

#### 6. Stop or restart development (both platforms)

Press **Ctrl+C** in the running terminal to stop both development servers. This
is a keyboard shortcut, not a command to type. Wait for the prompt to return.
Open or refresh http://127.0.0.1:8080 and http://127.0.0.1:8001/api/health to confirm
neither server responds. To restart, repeat the command in step 4.

#### Helper behavior

The `uv run --locked --extra server` prefix synchronizes the Python environment
once using `uv.lock`. The `setup` subcommand then runs `npm ci` in `lab/web`.
Neither step updates the lockfiles. Use the full command above: invoking the
Python script directly does not install Python dependencies. `npm ci` replaces
an existing frontend `node_modules` directory.

`run` starts Uvicorn on port 8001, waits for `/api/health`, then
starts Vite on port 8080. Both bind to `127.0.0.1`. Open
http://127.0.0.1:8080 when the helper reports that both servers are ready. The
terminal shows both servers' logs. Ctrl+C stops both servers and their reload
children on macOS/Linux, allowing up to five seconds for the remaining processes
in each group to exit before force-stopping survivors. Windows sends a console
break to each server and waits up to five seconds; backend force-stop targets
only its own process so independently owned runner jobs survive. If either
server exits or fails to become ready, the other is stopped.
An occupied port is reported instead of stopping an existing process.

`--fake` only selects the existing `MTREA_HARDWARE=fake` robot/collection mode.
It does not start fake training or a policy server and does not disable remote
connections configured in `robot/configs/remote.yaml`. Without `--fake`, the
existing `MTREA_HARDWARE` environment setting (default: real) is preserved.
The helper does not edit hardware or remote configuration, load `.env`, install
LeRobot/CUDA itself, or manage GPU-server environments; see
[Option B](#option-b-robot-pc) for LeRobot. Existing runner jobs
retain their own lifecycle; this command supervises only the development servers.

The same setup/run commands support macOS, Linux, and Windows PowerShell once
the required tools are on PATH. Windows uses Node.js to launch the npm and Vite
CLIs directly, including installations in paths with spaces. Standard Node.js
installations and fnm are supported; npm shims without an adjacent
`node_modules/npm/bin/npm-cli.js` are reported as unsupported.

Backend reload is enabled on macOS/Linux. On Windows, the backend runs as a
single process to preserve independently owned runner jobs during forced
shutdown; restart the helper after Python changes. Frontend hot updates remain
enabled on every platform. Windows-specific command/cleanup logic has automated
coverage; native Windows startup and console behavior still require validation
on a Windows machine.

### Individual commands (optional)

Use the sections below when you want to install or run each component
separately instead of using the combined helper above.

#### Development environment setup

Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/),
and make sure you have access to this repository. Frontend development also
requires Node.js and npm.

```bash
git clone https://github.com/xxrainow/MTREA.git
cd MTREA
uv sync --locked
```

The development Python version is pinned to 3.12.9 in `.python-version`.
uv prepares a project-local `.venv` using the versions recorded in `uv.lock`,
and installs the project and the default `dev` group's testing and dataset
inspection tools. Run Python commands with `uv run --locked`; there is no need
to activate the virtual environment manually.

Use the committed lockfile for initial setup. Run `uv lock` when changing
dependencies, rather than as part of onboarding. Robot PCs use the separate
[Option B](#option-b-robot-pc). GPU-server environments, including LeRobot
and CUDA, require separate setup.

#### Backend installation

To run the backend server, install the `server` extra from the repository root.
The default `dev` group is included in this command as well.

```bash
uv sync --locked --extra server
```

`uvicorn` belongs to the `server` extra and is not installed by the basic
`uv sync --locked` command.

#### Start the backend

From the repository root:

macOS/Linux:

```bash
uv run --locked --extra server python -m uvicorn lab.server.main:app \
  --host 127.0.0.1 \
  --port 8001 \
  --reload
```

Windows PowerShell (single-process backend; restart after Python changes):

```powershell
uv run --locked --extra server python -m uvicorn lab.server.main:app --host 127.0.0.1 --port 8001 --workers 1
```

- API docs: http://127.0.0.1:8001/docs
- Health: http://127.0.0.1:8001/api/health

Use a single server worker. The current runner lock is process-local.

For Devices and Teleoperate UI development without arms, use the fake hardware
command under [Hardware UI](#hardware-ui). The command above uses the default
hardware mode.

#### Frontend installation

In a separate terminal, from the repository root:

macOS/Linux:

```bash
cd lab/web
npm ci
```

Windows PowerShell:

```powershell
Set-Location lab/web
npm.cmd ci
```

#### Start the frontend

From `lab/web/`:

macOS/Linux:

```bash
npm run dev -- --host 127.0.0.1 --port 8080 --strictPort
```

Windows PowerShell:

```powershell
npm.cmd run dev -- --host 127.0.0.1 --port 8080 --strictPort
```

Open http://127.0.0.1:8080 in your browser.

The Vite development server must proxy `/api` requests to
`http://127.0.0.1:8001`, preserving the request path.

For example, a browser request to `/api/jobs` on port 8080 is forwarded
to `/api/jobs` on port 8001. Keep both servers running.

This proxy is for local development. Production hosting requires
a separate configuration.

### Hardware UI

Devices and Teleoperate use the hardware API. On the computer connected to
the arms, open Devices to set each serial port (choose or type it and save,
or use Detect port). Detection snapshots the ports first: unplug only the
selected arm, press Check removed port, plug it back in, then save.

Calibrate each arm from Devices. Follow the status instruction: support the
arm with torque off, place it near the middle of its range and press Next,
then move the joints through their full ranges and press Finish and save.
Cancel exits without saving. The table shows raw encoder readings, not degrees.

Open Teleoperate to start leader-to-follower control. The page shows achieved
FPS and joint positions from `/ws/joints`; Vite proxies `/ws` with WebSocket
support alongside `/api`. Rest the follower before pressing Stop: stopping
disables its torque. Changing pages does not stop calibration or teleoperation;
return to the corresponding page to cancel or stop. Stop teleoperation before
starting CLI collection. Camera previews and Collect are still pending.

For UI development without arms, launch the backend in fake mode:

macOS/Linux:

```bash
MTREA_HARDWARE=fake uv run --locked --extra server python -m uvicorn lab.server.main:app --host 127.0.0.1 --port 8001
```

Windows PowerShell:

```powershell
$env:MTREA_HARDWARE = "fake"
uv run --locked --extra server python -m uvicorn lab.server.main:app --host 127.0.0.1 --port 8001
```

This setting selects the fake robot backend. It does not disable configured
remote-server connections.

Both pages explicitly label fake hardware. Fake mode simulates port detection
and joint motion and writes separate fake calibration files. It permits teleop
without calibration; real mode requires both calibration files and present
ports before the UI enables Start. A present port or file alone does not prove
that the robot can connect; connection errors appear on the page.

## Lab API

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Check API availability |
| GET | `/api/jobs` | Refresh and list jobs |
| GET | `/api/jobs/{job_id}` | Get a job |
| GET | `/api/jobs/{job_id}/logs` | Read the last log lines |
| POST | `/api/jobs/{job_id}/stop` | Stop a job |
| GET | `/api/hardware/config` | Arm ports, ids, calibration files, who holds the arms |
| GET | `/api/hardware/ports` | List serial ports |
| POST | `/api/hardware/ports/detect/start` | `{arm}`: snapshot the ports before unplugging that arm |
| POST | `/api/hardware/ports/detect/finish` | `{arm}`: wait up to 15 s for one port to disappear |
| POST | `/api/hardware/ports/save` | `{arm, port}`: write the port into `robot/configs/so101_<arm>.yaml` |
| POST | `/api/calibration/start` | `{arm}`: start calibrating one arm |
| POST | `/api/calibration/next` | Finish the current step (homing, then range recording) |
| POST | `/api/calibration/cancel` | Cancel; nothing is saved |
| GET | `/api/calibration/status` | Step, instruction text, per-joint min/max/current |
| POST | `/api/teleop/start` | Open both arms and start leader → follower |
| POST | `/api/teleop/stop` | Stop teleoperation |
| GET | `/api/teleop/status` | Running, achieved fps, error |
| WS | `/ws/joints` | Joint frames during teleoperation and calibration |

Hardware errors carry a `detail` message for the UI: 409 when the arms are
held by another session or the request does not fit the current step, 422
when port detection fails, 503 when an arm cannot be opened.

Job submission through HTTP is not implemented yet.

### Job status limitations

A job's exit code may be unavailable when it was started by another
process or its Popen handle was lost after a server restart.

When the exit code is unavailable, the runner leaves the ledger
unchanged rather than marking the job as failed. The process that
owns the Popen handle must refresh and persist the final result.

If that process exits before saving the result, a completed job
may remain recorded as `running`. Durable exit-result storage and
explicit handling of unknown outcomes are future work.

## Hardware

`lab/core/hardware/` handles port detection, calibration and teleoperation for
the SO-101 arms. The same code runs from the terminal, without the UI:

```bash
python -m lab.core.hardware.cli ports
python -m lab.core.hardware.cli detect --arm=follower --save
python -m lab.core.hardware.cli calibrate --arm=leader
python -m lab.core.hardware.cli teleop --seconds=30
```

- **Settings.** Ports, ids and `use_degrees` come from
  `robot/configs/so101_*.yaml`; saving a detected port rewrites only the
  `port:` line. Calibration files are written where lerobot v0.6.1 reads them:
  `~/.cache/huggingface/lerobot/calibration/robots/so_follower/<id>.json` and
  `.../teleoperators/so_leader/<id>.json`. The `so101_follower/` and
  `so101_leader/` directories used by older lerobot versions are not read.
- **One holder.** Calibration, teleoperation and `experiments/collect.py`
  take one lock (`data/locks/hardware.lock`, holding the owner's pid). A
  second one is refused until the first stops. A lock left by a process that
  died is reclaimed. A bare `lerobot-record` run does not take the lock.
- **Stopping teleoperation turns the follower's torque off** (lerobot's
  `disable_torque_on_disconnect`), so the arm goes limp. Rest it first.
- **Fake mode.** `MTREA_HARDWARE=fake` swaps in fake arms (ports, calibration,
  smoothly moving joints) for development without hardware. It is never the
  default. Fake mode edits copies of the arm yamls under `data/fake/` and
  saves calibrations as `<id>.fake.json`, which lerobot never reads. Every
  status reports `backend: "real" | "fake"`.

## Data location

Data defaults to the repository's `data/` directory.
Set `ROBOLAB_DATA_ROOT` to use another location.

Jobs are recorded in `jobs/jobs.jsonl`, and job output is stored in
`logs/`, relative to the data root.

## Tests

After completing the development setup above, run the full Python test suite
from the repository root:

```bash
uv run --locked pytest -ra
```

Some tests are skipped depending on the operating system and installed optional
dependencies. `-ra` includes skip reasons in the summary. Skipped tests do not
establish validation of those paths. The default suite covers `research/` and
`tests/`; it does not run the manual experiment scripts in `experiments/`.

To run selected tests:

```bash
uv run --locked pytest tests/test_api.py tests/test_boundary.py -v
uv run --locked pytest tests/test_hardware.py tests/test_hardware_api.py -v
```

The hardware tests use fake arms and need neither lerobot nor a robot.

API tests use temporary data directories.

### Continuous integration

The `Python CI` workflow runs on pull requests targeting `main` and on pushes
to `main`. It can also be started manually from the Actions tab once the
workflow is on the default branch.

Each run checks out the code on a GitHub-hosted Ubuntu 24.04 runner, installs
uv 0.12.19 and the Python version in `.python-version`, then runs:

```bash
uv sync --locked
uv run --locked pytest -ra
```

The workflow also checks that `ps` and `setsid` are available so the Linux
process tests can execute. Installation or test failures fail the check;
skipped tests and their reasons remain visible in the logs. Optional integration
dependencies are not installed by this workflow. It uses no robot devices,
GPU server connection or deployment credentials.

CI reports results on the pull request. Requiring a passing check before
merging is a separate repository branch-protection or ruleset setting.
