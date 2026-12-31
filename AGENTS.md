# AGENTS.md

MT-REA — studying whether narrow fine-tuning of a pretrained VLA on a new
embodiment preserves its capability on tasks it was not fine-tuned on.

## Vocabulary

Terms used throughout the code; they are not self-explanatory from names alone.

- **T** — the broad task distribution the base VLA was pretrained on (source embodiment).
- **T_sub** — the subset of tasks we actually fine-tune on with SO-101 demos.
- **held-out** — `T \ T_sub`. Tasks the base model could do but we never fine-tune on.
  These are the measurement target, not a test split of the training data.
- **H0, H1, H2, ...** — fine-tuning methods under comparison. H0 is naive
  single-task fine-tuning and serves as the baseline all others are compared against.
- **rollout** — one execution attempt of one task by a policy on the real robot.
- **episode** — one recorded human teleoperation demo.
- **oracle** — a reference model fine-tuned on a held-out task's own demos. It
  gives the ceiling for that task on SO-101. It is not a baseline and not a
  method under comparison.

## Invariants

- Baseline is H0, never zero-shot. Zero-shot on SO-101 floors near 0% from
  embodiment mismatch alone, so it carries no task-level signal.
- Metrics are absolute success rates, never ratios. Any ratio divides by a
  near-zero number here (H0's held-out success is expected to be low).
- An oracle's demos never enter the training data of H0 or any compared method.
  A held-out task stays held-out for every compared method.

## Tech stack

- Python 3.12+ (lerobot v0.6.1 requires it) · PyTorch
- LeRobot pinned to v0.6.1 (not PyPI latest) for hardware I/O, dataset format,
  training. GPU host: `lerobot[pi,async,training]`; robot side: `lerobot[feetech]`.
- Training is LeRobot-native: `lerobot-train --policy.type=pi05` starting from
  `lerobot/pi05_base`. H0 is full fine-tuning (`train_expert_only=false`,
  `freeze_vision_encoder=false`) at batch 16, the most one A100 MIG 3g.40gb
  slice holds (docs/COMPUTE.md). LoRA is not used (unsupported for π0.5).
- TODO: pin the package manager (uv vs pip) once the env is built
- Development CI uses `.github/workflows/dev-tests.yml`: GitHub-hosted Ubuntu
  24.04, uv 0.12.19 and Python from `.python-version`. Pull requests to main and
  pushes to main run `uv sync --locked` and `uv run --locked pytest -ra` without
  robot/GPU-server access. Optional integration dependencies remain excluded;
  skipped tests are not validation. Requiring this check for merge is separate.

## Commands

Git-only onboarding uses `bash tools/dev/bootstrap.sh setup` on macOS/Linux and
`powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\dev\bootstrap.ps1 setup`
on Windows. `run` (Bash `--fake`, PowerShell `-Fake`) delegates to the existing
development helper; `tools` prepares tools only. The wrappers reuse exact
Node/npm matches or prepare private Node/npm under ignored `.dev-tools/`, and
pin uv with `.uv-version` (currently the CI version). They verify official
release archive checksums, never install fnm or modify global tools/profiles,
and scope PATH changes to their process. Setup/run still use locked Python
dependencies and the existing frontend setup. Robot/GPU/remote/fake behavior
is unchanged. Native Windows onboarding/console validation remains required.

Robot-PC onboarding adds `--robot` (PowerShell `-Robot`) to bootstrap `setup`/`run`.
It runs the same `tools/dev/dev.py` in `tools/robot/.venv` from the separate
`tools/robot/pyproject.toml` + `uv.lock` (`lerobot[feetech,async,core-scripts]==0.6.1`
plus `mt-rea[server]`). Keep it separate: LeRobot 0.6.1 needs torch <2.12, which
conflicts with the root lock. Root dependency changes also require
`uv lock --project tools/robot --python 3.12.9`. `--robot` and `--fake` are exclusive.
Ports, cameras, calibration, `remote.yaml` and the GPU host are not set up by it.
Linux (glibc, x64/ARM64) uses the same Bash wrapper; the robot lock overrides
`evdev` away so no compiler is needed, and `.github/workflows/linux-robot-setup.yml`
checks setup, imports and fake startup. Real arms on Linux remain unvalidated.
Windows is x64 only (no ARM64 torch 2.11 wheels; the wrapper refuses).
`.github/workflows/windows-robot-setup.yml` checks setup, imports and fake startup
on Windows; real arms on Windows remain unvalidated. `atomic_write` retries
PermissionError on Windows for up to 0.5 s, because replacing a status file fails
while the web server is reading it.

Local development setup/run: `uv run --locked --extra server python tools/dev/dev.py setup`
lets `uv run` synchronize Python dependencies once, then runs `npm ci` without
another `uv sync` inside the script; replace `setup` with
`run --fake` to supervise Uvicorn and Vite together. Node 26.15.1 and npm 11.21.3
are checked against `.node-version` and `lab/web/package.json`. The helper
refuses occupied ports, checks readiness, and stops both server process groups
on exit, allowing each whole group (including children after a parent exits) up
to five seconds before force-stopping live survivors on macOS/Linux. Windows
launches npm/Vite through Node CLI files instead of batch shims. Its backend
runs without reload and receives CTRL_BREAK before PID-only force-stop; never
use `taskkill /T` on the backend, since independent runner jobs must survive.
Frontend/setup process trees can be stopped together. Native Windows validation
remains pending; platform-specific command/cleanup tests run without hardware.
Existing runner jobs use separate sessions and are not stopped.
`--fake` uses existing hardware/collection behavior; remote configuration is
unchanged. No new remote-disabling switch is implemented.

```bash
pip install -e .                      # editable install
pytest research/ -v                   # research-side tests (no GPU/robot needed)
pytest tests/test_boundary.py         # enforces lab -> research direction
scripts/train.sh --method=h0 --dataset=<repo_id> --output=data/runs/h0_pickplace_seed0 --seed=0 [--dry-run]
scripts/train.sh --describe                       # JSON: methods, options, run files (for lab's Train page)
scripts/train.sh <run flags> --check              # JSON preflight, writes nothing; exit 0 ok, 2 failed
scripts/train.sh <run flags> --fake               # fake lerobot-train: no GPU, synthetic losses
python -m research.infer_offline --checkpoint=<dir> --dataset-root=<dir> --samples=50 --seed=0 --out=<report.json> [--compare=lerobot/pi05_base]
scripts/serve_policy.sh --checkpoint=<dir or hub id> [--fake=hold|replay --dataset-root=<dir>]    # docs/SERVING.md
python -m research.serve_client_check --server=127.0.0.1:<port> --checkpoint=<same string> --dataset-root=<dir> --episodes=2
```

Wrapper scripts live in top-level `scripts/*.sh` (not `research/scripts/`).
They take `--flag=value` arguments, print one parseable progress line at a time
to stdout, and exit 0 on success. GPU/robot commands among them need the A100
SSH host or the arm plugged in. They will not run in a plain checkout — check
before invoking.

## Structure

```
lab/core/    robot control, recording, job runner, state — knows nothing about HTTP
lab/server/  FastAPI (:8001) + hardware API/WebSocket — delegates to core
lab/web/     React + Vite (:8080) — buttons and status only, no Python
research/    methods, task definitions, eval, analysis
scripts/     thin shell wrappers over `python -m research.*`
tools/dev/   local development tool bootstrap and backend/frontend supervision
tools/robot/ robot-PC LeRobot environment (own pyproject.toml and uv.lock)
robot/configs/ so101_follower/leader.yaml, cameras.yaml, remote.yaml (gitignored)
experiments/  one-off hardware/data checks, not part of the pipeline
data/        raw, datasets, norm_stats, runs, rollouts, jobs, logs — gitignored, never committed
```

`lab/` is three layers that do not mix: `core/` never imports FastAPI, `server/`
API handlers never contain robot code, and `core/runner.py` never imports
`research/` — it only runs the shell wrappers as subprocesses (local or over SSH).
`lab/` and `research/` share only the `data/` layout and `robot/configs/`.

`research/` must never import from `lab/`. The dependency runs one way so
`research/` can be lifted into a standalone paper repo. `tests/test_boundary.py`
enforces this; a violation is a failing test, not a style opinion.

## Experiment conventions

- `experiments/inspect_dataset.py` performs read-only recording integrity checks
  across all parquet files and within each episode. `--check-videos` additionally
  decodes all MP4s with ffmpeg. Passing does not establish training compatibility,
  camera identity, synchronization, or demonstration quality.
- T_sub demos are recorded with `experiments/collect.py` from a fixed plan in
  `research/collect/plans/*.yaml` (one lerobot-record session per object,
  appended with `--resume`). Its ledger `data/raw/<dataset>.collection.jsonl`
  is append-only, like rollout results.
- Every training run gets a directory under `data/runs/<run_id>/` holding its
  resolved config, `metrics.jsonl`, and checkpoints. Nothing about a run is
  reconstructed from memory or from the command line after the fact.
- lab drives training only through `scripts/train.sh` (`--describe`, `--check`,
  the run, `--fake`) and the run-directory files (`status.json`,
  `metrics.jsonl`, `checkpoints.json`, `result.json`). docs/TRAINING_JOBS.md is
  that contract; change it in the same PR as `research/train.py`. Checkpoints
  older than lerobot's `last` are pruned by default, and evaluation uses the
  last checkpoint of every method.
- Record the git commit with each run. A result that cannot be traced to a
  commit is not usable in the paper.
- Seeds are explicit arguments, never defaulted silently.
- Rollout results are append-only. Never rewrite or delete a past result file
  to "clean up" — the comparison across methods depends on them.
- Task definitions in `research/collect/tasks/*.yaml` carry the T_sub vs held-out
  role. Changing a task's role invalidates every prior result that used it, so
  it is a new task definition, not an edit.

## Conventions

Only deviations from ordinary Python practice are listed; the rest is standard.

- Comments and docstrings in English, and sparse. Explain why, not what.
- Robot constants (FPS, joint order, camera names) live only in `robot/config.py`.
  Nothing else defines them; everything else imports them.
- `POLICY_SERVER_HOST/PORT` in `robot/config.py` (127.0.0.1:8765) is the robot-side
  end of an SSH tunnel, never a remote address. `serve_policy` on the GPU host binds
  its own localhost only; the GPU-side port lives in `robot/configs/remote.yaml`.
- Hardware is assumed to be SO-101 throughout. Supporting another arm means
  changing `robot/config.py`, `lab/core/robot.py`, and `robot/configs/` — not a
  config flag today.
- Analysis code must run on synthetic inputs, so correctness is testable with
  no GPU and no robot.

## Boundaries

- One process at a time holds the SO-101 arms. `lab/core/hardware/lock.py`
  (`data/locks/hardware.lock`) is taken by calibration, teleoperation and
  `experiments/collect.py`; any new code that opens the serial ports takes it
  too.
- Devices and Teleoperate use the hardware API; page changes do not stop an
  active calibration or teleoperation. Return to the page to cancel/stop.
  Vite proxies `/api` and `/ws` (WebSocket) to the backend. Joint order comes
  from `robot/config.py` through `/api/hardware/config`, never a web constant.
- Never commit anything under `data/`, `.env`, or calibration files.
- `lab/core/remote.py` is the only place that builds ssh, rsync or tar-over-ssh
  command lines, from `robot/configs/remote.yaml`. The SSH job executor must use
  it and run every command as `remote_prefix()` + the command, so it starts in
  repo_dir with the configured venv on PATH. Remote values are shlex-quoted
  there; dataset names pass `validate_dataset_name` first.
- Datasets on the GPU host (`<data_dir>/datasets/<name>`) are immutable and
  identified by content fingerprint (`lab/core/dataset_manifest.py`), recorded
  in `<name>.manifest.json` beside the copy. A sync is verified on the host
  before it is moved out of `.incoming/`. A different dataset under an existing
  name is refused, never overwritten: a changed dataset gets a new name. Only
  `data/datasets/<name>`, or `data/raw/<name>` with q01/q99 stats, is sendable;
  fake datasets never are.
- Dataset sync uses rsync only when both sides support protected arguments and
  `--info=progress2`; missing or incompatible rsync (including macOS openrsync)
  uses tar over SSH. Tar transfers restart after interruption.
  Tar runs with `COPYFILE_DISABLE=1` to avoid macOS AppleDouble sidecar files
  changing the remote fingerprint.
- Never bind the policy server to 0.0.0.0 — it must be 127.0.0.1 behind an SSH
  tunnel.
- Serving (docs/SERVING.md is the robot side's contract): one checkpoint per
  `scripts/serve_policy.sh` run, chosen at start and never by the client. It
  speaks LeRobot's async inference protocol unchanged; `research/serve_backend.py`
  subclasses PolicyServer, and SendPolicyInstructions only compares, refusing with
  every mismatch named. The client's pretrained_name_or_path must equal the
  server's checkpoint string. Serving and training never share the GPU slice: more
  than 1 GiB in use on the device exits "GPU busy". PI05Policy.from_pretrained
  returns random weights on a load failure, reporting it only with a print, so
  `load_policy` refuses unless it prints that all keys loaded. Importing lerobot's
  PolicyServer or RobotClient creates `logs/` under the working directory, so import
  them inside `lerobot_log_dir()`. Sessions in
  `<data_dir>/rollouts/serve/<session>/` are append-only records, like rollouts.
  The gripper is 0-100, not degrees. Physically swapped cameras cannot be detected:
  the protocol carries names and shapes only.
- Checkpoint pull (`lab/core/checkpoint_sync.py`, a LOCAL `CHECKPOINT_PULL` job) is
  dataset sync reversed: host -> this machine, staged in
  `data/checkpoints/.incoming/<run>/<step>/<part>`, verified against
  `dataset_manifest` hashed on the host, renamed into
  `data/checkpoints/<run>/<step>/` and recorded in `checkpoint.manifest.json`
  (immutable afterwards: a different fingerprint is refused, delete first). Parts:
  model (`pretrained_model`) or full (+ `training_state`, only while the step keeps
  it). The step's checkpoints.json entry must be complete and its path checked like
  `serving.last_checkpoint`; a live run (local job active, or live host job / files
  "running" with GPU jobs unknown) is refused, `ended_unknown` is allowed. Free space
  (+5%) is checked before transfer. rsync pulls only off Windows with both sides
  compatible; otherwise tar over ssh, unpacked by Python `tarfile` with the "data"
  filter and regular files/dirs only (restarts after interruption). One big transfer
  at a time on this machine: CHECKPOINT_PULL and SYNC exclude each other; it never
  takes the GPU lock. Delete archives to `data/trash/checkpoints/`; nothing on the host
  is changed. Serving a pulled checkpoint locally is not implemented.
- Devices and Collect share the backend camera preview service. Page changes do not stop preview. A camera frame-read failure stops all preview cameras and exposes an error in status; reconnecting requires an explicit start.
- Collect opens a dedicated recording workspace. Both modes have a 3-second preparation phase. Fake illustrations are explicitly simulated. Real web collection runs `lab.core.recording_worker` in the server's Python environment, wrapping installed LeRobot 0.6.0/0.6.1 recording hooks to report phase timing and publish existing observation frames. It retains LeRobot dataset writing/finalization. Temporary latest-frame IPC is bounded, JPEG encoding runs outside the control loop, stale frames are rejected, and files are removed after exit. Recording owns cameras exclusively; standalone preview is stopped before collection starts. CLI collection keeps its ordinary `lerobot-record` path. Real hardware end-to-end validation remains required.
- Collect retains timed episode/reset settings, with no separate manual mode. Real recording controls can end preparation, recording, or reset early through the command API and temporary command-file IPC; Fake simulates the same phase advances with an in-memory event and writes metadata only. During recording, Discard & retry confirms discarding the current unsaved take, runs reset, and repeats the same episode without changing previously saved data. Real recording uses LeRobot's rerecord flag and buffer cleanup; Fake omits the discarded take from metadata. Every phase has a new phase_id, required by commands, so stale requests and button locks do not carry into a repeated attempt even with zero reset duration. A queued response is not execution confirmation; the web waits for the reported phase ID to change before allowing another command. Web collection saves successful episodes before reset in both backends; the real adapter defers LeRobot's normal reset call until native saving succeeds. Retry still resets without saving the discarded take. Fake simulates one second of saving latency so status polling can display Saving; stop interrupts this delay but still completes the pending metadata save. Real saving has no artificial delay. Reset keeps its timer and Start shortcut; the last successful episode skips reset. CLI collection retains LeRobot's original order. Whole-session stop remains separate.
- Datasets reads local recording metadata from `data/raw/` and `data/fake/collection/raw/` through the read-only `/api/datasets` endpoints. Real and Fake datasets have separate identities, even with matching names. Metadata availability is not validation or research-role approval; Fake datasets contain no recorded video. Dataset browsing does not open hardware.
- After collection ends with saved episodes, View dataset opens that dataset's detail screen directly using its backend and name. Partial saved results can also be inspected after a stopped/failed run. Navigation remains disabled while collection is active; ordinary sidebar navigation to Datasets opens the list.
- Stop recording requires confirmation. After an intentional stop, verification permits fewer episodes than requested but still checks exit status and metadata. Valid partial runs use an interrupted ledger status so they remain resumable. The web shows the verified saved count and remaining target in plain language; it never promises that an in-progress take was saved before verification. CLI verification remains strict.
- Web collection has no seed input or seed metadata in new snapshots/ledger entries: recording does not use randomness. Historical snapshots containing seed remain unchanged and retain their hashes for resuming partial collections. Research plan generation, training and evaluation seed requirements remain separate.
- Dataset playback resolves v2 episode MP4s or v3 shared MP4s and timestamp bounds from saved metadata. Video responses support byte ranges; only paths inside the selected dataset are served. Each camera plays independently, with an episode-relative timeline. Original recordings are never rewritten for playback.
- Episode joint charts default to all recorded joints overlaid on a shared value scale. The selector or color legend can isolate one joint with its own scale. Names and values come from the dataset API; units are not assumed to be radians. Charts do not change recordings.
- Completed collections are not reopened for episode deletion, replacement or additional recording. Partial collections can resume with unchanged settings; retry applies only to the current unsaved take. Whole-dataset deletion remains a separate existing action.

- Train and Checkpoint are separate sidebar pages. Train uses setup -> progress -> completed monitor, with Start training at the top right. The form is built from `scripts/train.sh --describe` (basic, collapsed advanced, read-only fixed); seed is required with no default, and the run name follows run_name_template and stays editable. Targets: the GPU host over SSH (real, or fake to exercise the remote path) and this machine (fake only; there is no local GPU for pi05, so real local runs are refused). An ssh run needs the dataset on the GPU host (synced from any machine; Datasets → GPU server) and trains on its remote_path; local fake runs write data/fake/runs/<run name>, host runs <data_dir>/runs/<run name>, and fake runs carry "fake": true in their files. Check settings runs lab's checks (host reachable, dataset synced, host commit vs this checkout, warning with "git pull on the GPU host") and train.sh --check on the target; Start is enabled only after a passing check with unchanged inputs, and the server checks again before submitting. The run's files (status.json, metrics.jsonl, checkpoints.json, result.json, config.json) are the source of truth; nothing about a run is held only in the browser, so the monitor survives navigation and reload, polling every 2 s while active. A job that is no longer active while status.json still says running shows as ended with unknown status (or stopped, if the runner stopped it). Completion keeps the monitor with final graphs and logs and View final checkpoint / New training setup actions; menu navigation preserves it and only New training setup clears it. Sidebar Checkpoint opens a master-detail browser: training runs on the left, only the selected run's checkpoints (from checkpoints.json) on the right, sorted by descending step, with full vs weights-only and the path on the host; nothing is downloaded. Run identity is the run key: "host:<run name>" for runs on the GPU host (whichever machine started them), "job:<id>" for runs only this machine knows; links from Train by job id still resolve. Details retain the run list; returning to the list retains the selected run. Jobs lists training runs as ordinary jobs; stop is POST /api/jobs/<id>/stop.
- The GPU host's filesystem is the source of truth for durable things on it:
  `<data_dir>/runs/<name>/` and `<data_dir>/datasets/<name>.manifest.json`. The
  local job ledger only controls processes this machine started (stop, log tail).
  `lab/core/catalog.py` reads both in one round trip (`Transport.catalog`, a
  read-only, size-capped stdin script), cached for a few seconds in the backend;
  every name from the host is validated and every path rebuilt under
  remote_runs_dir/remote_datasets_dir. An unreachable host is shown as
  unreachable, never as empty. Train/Checkpoint list host runs by run name with
  the matching local job attached (runs started elsewhere are read-only);
  Run & Evaluate offers host checkpoints by run name and start re-reads the run's
  files on the host; a dataset with a host manifest is trainable without a local
  copy (a differing local copy only warns), and Datasets/Train list host-only
  datasets, with browsing/edit/merge/delete local-only. Host-only v3 datasets list
  their tasks from meta/tasks.parquet (tasks.jsonl for v2).
- GPU exclusivity is enforced on the GPU host (`lab/core/host_jobs.py`): SSH
  TRAIN/NORM_STATS/SERVE_POLICY jobs check and start in one remote command under
  `fcntl.flock` on `<data_dir>/locks/gpu.lock` and leave
  `<data_dir>/logs/<job>.job.json`; a live record or an unrecorded
  train/serve_policy process refuses the start with "GPU busy: <kind> <name>
  started from <machine> at <time>". Runner._EXCLUSIVE is only a fast local
  first check. A record is live only with no exit file and a non-zombie pid whose
  command line still names the job. A host run is "running" only while a live
  job trains it; files stuck at "running" are `ended_unknown` and their complete
  last checkpoint is servable. Never use status.json's age as liveness.
  Stopping another machine's job from the UI is not implemented.
- `lab/core/executors/ssh.py` runs a job on the GPU host as `setsid nohup bash -c '<remote_prefix> <cmd>; echo $? > <job>.exit'`, logging to `<data_dir>/logs/<job>.log` (a local copy is kept for the Jobs page). The PID is its process group: stop sends SIGTERM to the group, then SIGKILL after a grace period. Gone without an exit file is UNKNOWN. Unreachable is not failed: the runner leaves the status as recorded and reports `unreachable`. SSH jobs exist only when remote.yaml loads. LocalExecutor on Windows starts jobs in a new process group and stops them with `taskkill /T` (then `/F`); local training jobs run `python -m research.train`, never bash.

## Ownership

Dev A owns `robot/`, `research/`, `docs/`. Dev B owns `lab/core/`, `lab/server/`,
`lab/web/`, `scripts/`, `tools/dev/`. Changes to the other person's area go through
a PR they review; nobody pushes to main directly.

## Keeping this file current

- Dataset detail places Merge datasets and Delete side by side. Merge X/Cancel/Escape explicitly call the native dialog close before updating React state; closing remains available during requests and does not stop a submitted job. Delete retains the existing confirmation/archive behavior and returns to the list after success. Merge selects at least two same-backend sources, checks metadata/settings and a new name, then runs as a local `merge` job (`python -m lab.core.dataset_merge`). Real merges require installed LeRobot 0.6.1 and v3.0 datasets; older formats must be converted separately. Fake merges combine metadata only. Output uses a new `data/raw/<name>` (Fake: `data/fake/collection/raw/<name>`) so existing browsing/playback and GPU sync work. Sources and collection ledgers are preserved; no collection resume ledger is created for merged outputs. The worker holds the hardware lock against collection/deletion, checks source versions again, stages under `.merging/`, verifies output and unchanged source fingerprints, then publishes the new directory. `meta/merge.json` records ordered sources, fingerprints, episode offsets and git commit. Roles are never inferred; merging does not approve a dataset for research training. Jobs retains progress/logs after navigation; the dialog offers View dataset after successful completion. `/merge-preview.html` remains an illustrative, non-writing UI preview.

- Dataset detail Edit saves a new named copy; it never renames or relabels the source in place. Instructions are edited per existing task and apply to all corresponding episodes in the copy. Real v2.0/v2.1/v3.0 task and episode metadata (and any inline frame task text) are updated with task IDs, numerical data and videos preserved; duplicate resulting task labels are refused. Fake stays metadata-only. Edit runs as a local `edit` job, mutually exclusive with merge, under the hardware lock. Copies stage under `.editing/`, verify source/copy fingerprints before edits and unchanged source afterwards, then publish under the same backend raw storage. `meta/edits.jsonl` preserves provenance across successive copies. Original collection ledgers/snapshots and GPU copies are unchanged; edited copies have no resume ledger and require separate GPU sync.

- Policy server management is connected to Run & Evaluate: checkpoint selection,
  server start/stop, session polling, error display and SSH tunnel start/status.
  Run settings expose real/hold modes on the GPU host and hold-only on this
  machine. Local hold takes camera/joint features from a selected real recorded
  dataset, uses no model/GPU/tunnel, and requires LeRobot async support in the
  backend environment. Fake collection metadata is excluded. Session cards show
  target/mode; tunnel controls apply only to SSH sessions. Dataset client checks
  still run separately via CLI. Local hold was manually verified on macOS with
  LeRobot 0.6.1: one 589-frame recorded episode sent 78 observations and received
  27 action chunks with no queue stalls. This verifies local hold communication,
  not GPU inference, SSH connectivity or physical robot execution.
  Server logs expand under the selected session; Execution logs shows the selected
  robot rollout's job output through the monitor below. TypeScript and lint checks pass. Disabled
  tunnel controls for stopped sessions and requested checkpoint display were
  verified manually. Dedicated tests cover session state, error classification,
  API refusals, GPU job exclusion and tunnel cleanup. Policy start refuses remote
  configuration changes that differ from the existing SSH executor and asks for
  a backend restart; equal reloaded configurations reuse the executor. Related serving, runner,
  boundary and existing API tests pass. A real start attempt was refused with
  GPU busy; successful model readiness and tunnel connectivity remain unverified.

- Robot-side rollout is under development in `robot/rollout_client.py` and
  `robot/rollout_records.py`; rollout API/UI wiring is still pending.
  Client creation takes the existing hardware lock first. Stop blocks
  new actions, closes inference communication and sends measured positions as hold
  targets while retaining torque, device connections and the lock. Only explicit
  Release arm disables torque and returns the lock after workers and devices are
  stopped; cleanup failures retain the lock for retry. `hold_command_sent` records
  command transmission, not verified physical holding. Trial events are append-only
  and status snapshots use the existing atomic writer; existing trial files are
  refused. Chunk/action counts, queue size and last/max observation-to-chunk latency
  are collected in memory and status is refreshed at most 5 Hz by the monitoring
  thread, outside control and receive threads. Latency stays null before a valid
  sample. `robot/rollout_stalls.py` tracks action gaps from acceptance or the last
  successful policy action using a monotonic clock. The 500 ms threshold logs one
  stall per gap, retaining the last target and torque without issuing extra
  targets. Resumption continues the trial; a gap still open at stop is recorded as
  ended. Stall events are drained by the monitor and terminal recorder, not written
  by the control thread. Connection failures still abort, and time limits still
  stop trials. Fake-client tests cover lifecycle, recording, metrics and stalls;
  actual LeRobot transport integration is also covered below. Emergency-stop
  timing and physical execution remain unverified or unimplemented.

- Rollout preview now uses `robot/rollout_preview.py` and the shared
  `FramePublisher` from recording telemetry. It submits already acquired RGB
  observations immediately before transport, never opens cameras, and performs
  JPEG encoding/writes on a separate worker at most 5 Hz with one pending frame
  set. `frames/frames.json` retains observation timestamps; frames older than 2 s
  are rejected before/after encoding and when read, regardless of JPEG mtime.
  Preview errors are exposed separately and do not abort policy control. The
  preview worker closes after policy workers stop; stopped previews are not live.
  Trial `session.json` is immutable and records full resolved client configuration,
  effective instruction, time limit, robot id, LeRobot version and Git commit/dirty
  state (null if unavailable). Metadata and previews are connected to
  `run_recorded_policy`, with synthetic-image and fake-client tests plus the
  actual hold transport tests below. Rollout API/UI and hardware validation remain pending.

- `python -m robot.rollout_worker` now owns one rollout in a dedicated process;
  `python -m robot.rollout_commands stop|release --trial-dir=...` submits per-id
  command files. Results distinguish accepted from completed; trial tokens reject
  stale commands and PID/start-time checks reject dead or reused owners. Stop,
  time limits, errors and SIGINT/SIGTERM retain connections/torque/lock until
  explicit Release. Release before worker cleanup is rejected; release failure
  retains ownership for retry. Successful Release records release and exits
  (1 after policy failure, otherwise 0). Initialization failure exits 1. Never
  route ordinary Stop through Runner's terminate/kill escalation. Session metadata
  is persisted before device construction. The real factory imports RobotClient
  under the trial directory for logs and refuses absent calibration without
  prompting. When motor calibration differs, it reapplies the saved calibration
  and rechecks the motor values before native connect continues to cameras and
  configure; write/read errors or a persistent mismatch abort initialization.
  Already matching calibration is not rewritten. Synthetic factory tests cover
  missing/matching/restored/persistently mismatched calibration and I/O failures;
  this change has not been validated on physical hardware. Fake-client and
  subprocess signal tests cover process ownership; actual hold transport is
  covered below. No real hardware has been opened.

- `tests/test_rollout_hold_integration.py` launches the existing
  `research.serve_policy --fake=hold` and installed LeRobot 0.6.1 RobotClient
  in separate processes, using `tests/rollout_fake_worker.py` to replace only
  hardware construction. Synthetic images use camera dimensions from
  `robot/config.py`; a temporary checkpoint config fixes protocol features, with
  no weights, dataset, GPU or SSH. Serial/VideoCapture opens are forbidden and
  the test takes an isolated hardware lock. Five passing scenarios cover actual
  observation/action transport and hold targets, Stop/Release, time limit,
  checkpoint/shape refusal and server disconnect. Terminal states retain the
  owner/lock until Release; failed trials exit 1 after successful Release.
  These are communication/ownership checks, not physical holding or timing
  validation. The additional API/restart integration below also passes.

- Lab rollout API now exposes check/start, list/detail, Stop/Release, per-command
  acknowledgements and job logs under `/api/rollouts`. `lab/core/rollout.py`
  reuses serving's session/tunnel checks and Runner; checkpoints/addresses come
  from selected server jobs, never request-supplied strings. Trials live under
  `<data_dir>/rollouts/robot/<unique_id>`. The local owner receives `--data-dir`
  so its hardware lock matches the backend's shared lock. Rollout LocalExecutor
  starts stored argv without a shell. Jobs Stop routes rollout jobs to command
  IPC and never terminate/kill; a missing/unready channel is 409. Start stops
  standalone camera preview only after preflight, refuses fake hardware mode,
  and serialized starts cannot overlap. Pending/running/stopped-but-owned rollout
  jobs block new rollout, collection and standalone camera preview. PID/start-time
  and file-backed status recover ownership after backend restart; dead owners with
  stale active files are `ended_unknown`. Backend shutdown leaves owners alive
  until explicit Release. Release requires terminal policy state; the worker
  verifies actual thread cleanup and permits retries. API and actual hold + fake
  hardware process tests cover start, Stop, backend restart, Jobs Stop and Release
  using the Lab data-root lock. No physical hardware has been opened. Web controls
  and preview HTTP access are connected below; GPU/SSH and actual arm + local hold
  validation remain pending.

- Run & Evaluate now mounts `RolloutPanel` with ready server selection, instruction,
  explicit positive relative-target/time limits, read-only preflight and Start.
  Changed inputs invalidate Start until checked again; the backend still rechecks.
  `useRollouts` polls file-backed status and prioritizes the owner, restoring the
  selected job and pending command ids across navigation/reload. Stop/Release wait
  for execution acknowledgements, not only HTTP acceptance; failed Release permits
  retry and a dead owner with no acknowledgement is shown as unconfirmed. Stopped
  owners keep settings/history locked until Release. The monitor shows metrics,
  errors, selected policy/instruction, ownership, and independently polled execution
  logs. Camera names come from worker status. `/api/rollouts/<job>/frames/<name>`
  reuses the preview freshness check, serves only running/live owners and JPEGs
  within the trial directory, with no-store; stale/inactive/unknown/symlink-escaping
  frames are refused. The UI hides failed/stopped previews and never starts camera
  capture. Rollout monitor/frame/log/command reads do not probe SSH; Runner supports
  kind-filtered local refresh, while Start/check retains server/tunnel preflight.
  The page disables stopping a policy server used by the owner. Hardcoded task-role
  placeholder choices were removed; this UI does not assign research roles. Success/
  failure annotation and aggregate evaluation remain pending. TypeScript/lint,
  actual hold + fake-hardware preview/API integration and API/runner regressions
  pass. Isolated mock-API browser checks cover settings invalidation, live preview/
  logs, navigation/reload, command waiting and failed Release retry. These checks
  do not establish real hardware holding, GPU inference or SSH timing.

- Robot rollout timing diagnostics now accumulate bounded monotonic-clock samples
  in memory and expose them in status.json through the existing monitor. New real
  workers time observation reads, each camera async_read, serial reads/writes,
  robot action sends, observation sends, I/O-lock waits and action completion
  intervals. Last/mean/max use at most 256 recent samples; counts are cumulative.
  Nested stages overlap and must not be summed. Camera timing is caller wait,
  not capture-thread FPS; action timing is command execution, not physical motion.
  `python3 -m robot.rollout_watch` on the robot machine reads the latest trial
  (or --trial-dir/--data-dir) and prints timings without hardware/network access.
  It requires a new rollout with current code; old records are not rewritten.
  Synthetic tests cover bounded timing, wrapped I/O errors/results, nested stage
  snapshots and Stop/Release. Physical timing/overhead remain unverified.

- Rollout observation transport now uses a third managed worker; the control
  loop only acquires observations, publishes preview and hands off an owned
  native-protocol snapshot. One RPC may be in flight and only the latest pending
  observation is retained, preserving timestamp/timestep and pending must_go.
  Pending snapshots older than the 2 s monotonic local queue-age guardrail are
  dropped, retaining must_go for the next submission. No in-flight RPC deadline
  is implied. Stop closes/discards the handoff and cancels the channel; all three
  workers must stop before Release, with lock/torque retained on cleanup failure.
  `observation_send` timing now runs on the sender; `observation_enqueue` and
  observation_sender counters expose the handoff. Camera/joint acquisition remains
  on the control thread under its existing I/O lock. Blocked-transport synthetic
  tests cover continued actions, replacement/copy ownership, stale dropping,
  Stop/time-limit cancellation, failure propagation and Release refusal/retry.
  Actual hardware smoothness and GPU/SSH timing remain unverified.

- Rollout control now follows monotonic absolute deadlines at configured FPS;
  normal sleep overshoot is compensated on the next tick and missed deadlines
  are skipped without catch-up bursts. Stop interrupts waits. Timing adds
  control_tick_lateness, control_deadlines_skipped and observation_queue_wait.
  A successful chunk merge that leaves actions queued invalidates prior-cycle
  pending observations; local generation tokens also reject captures crossing
  the refill. Existing in-flight RPCs are not cancelled and native received
  actions/threshold/aggregation are preserved. observation_sender.superseded
  counts invalidations. Camera timing uses read_latest where available, falling
  back to async_read. Synthetic clock tests cover overshoot/overruns/Stop and
  concurrent-refill tests cover stale captures; native hold integration includes
  a 200 ms delayed send with hardware construction replaced. Physical cadence,
  task success and GPU/SSH latency still require real rollout measurements.

- Task-approach diagnosis uses `python3 -m robot.rollout_watch --joints` and new
  joint_tracking status snapshots. Hooks retain normalized positions from existing
  serial/observation reads and requested vs returned (clamped) action targets with
  separate timestamps, adding no hardware I/O. No-return targets remain unknown;
  raw encoder reads are excluded. These are joint values, not Cartesian position
  or proof of physical arrival. A 30 Hz command cadence does not establish task
  success. Visual inspection of pick_and_place training videos confirmed the
  historical names are unconventional: wrist is the external overview and scene
  is the gripper-mounted close view. Current preview has the same assignment;
  never swap them based only on their names. The blue-block/blackbox instruction
  has 10 demos (episodes 30–39). The 2026-11-16 20:40 rollout recorded "blaxbox"
  instead of training's "blackbox."; use the exact task text for diagnosis, but
  this typo alone has not been established as the reason for failed approach.

- Checkpoint shows the last complete saved step and all three training curves
  (loss, learning rate, gradient norm) in both the run list view and checkpoint
  detail. Curves read the selected run's full metrics.jsonl history from offset
  zero, without the live monitor's point limit; they are run-level history even
  when viewing a kept checkpoint. Refresh reloads them; missing metrics and read
  errors are shown separately from checkpoint metadata. Train and Checkpoint
  share the same curve components, including explicit Fake labels.

- Run & Evaluate redesign stage 1 uses Policy server / Rollout execution tabs.
  Both remain mounted, preserving form inputs, preflight and command state across
  tab switches. One page-level useRollouts instance tracks ownership regardless
  of the visible tab. Selected session/checkpoint/state/target/mode/tunnel are
  shown above both tabs; an owner pins the server selection until Release.
  Ready sessions offer Use for rollout. Tab and explicitly selected server are
  retained in sessionStorage; backend records still determine ownership. Server
  Stop is disabled during unknown ownership, pending rollout actions or ownership
  by that server. Unconnected success/failure and evaluation-history placeholders
  were removed. Execution still uses the existing inline single-trial monitor;
  the dedicated execution workspace, repeated validation and separate grouped
  results page are subsequent stages. Build/lint and isolated mock-API browser
  checks cover tab/keyboard switching, input/preflight preservation, server Stop
  exclusion, Stop/Release acknowledgements and reload recovery. No hardware/GPU
  execution was performed for this UI change.

- Run & Evaluate redesign stage 2 moves the inline monitor into a native modal
  execution workspace outside both tab panels. Rollout settings stay on the tab;
  Start opens the workspace, and a recovered owner automatically reopens it when
  returning to Run & Evaluate after navigation/reload. Camera observations occupy
  the main area, with status/metrics beside them, collapsible execution logs and
  sticky Stop/Release controls. No camera capture is started by the workspace.
  Close and Escape are blocked while ownership or a pending command remains;
  backdrop clicks do not close it. Stop retains ownership; Release failures allow
  retry. Command completion still requires worker acknowledgement. Release does
  not dismiss the workspace; Close explicitly closes the native dialog before
  returning to settings. Losing an owner also leaves the last state/errors visible.
  Recent rollouts can reopen the workspace for inspection. Build/lint, existing
  training helper tests and isolated mock-API browser checks pass, covering camera
  rendering, Escape, command waiting, reload recovery, Release failure/retry,
  close/reopen and logs. Repeated validation and grouped results remain subsequent
  stages; physical hardware/GPU validation was not performed.

- Run & Evaluate redesign stage 3 adds an explicit 1–1000 attempt count to
  Rollout settings and manual repeated validation. One validation freezes the
  instruction, server job/checkpoint and execution limits; each attempt remains
  an independent existing rollout-worker job. No attempt starts from polling,
  elapsed time, Stop or Release. Next requires recorded arm_released, an inactive
  owner/job, a new request ID with the expected attempt number and explicit
  scene-reset/readiness confirmation. The backend rechecks server/hardware each
  time and refuses checkpoint changes. One open validation blocks another and
  standalone API starts; UI policy selection/server Stop stays locked until it
  completes or is explicitly ended. Closing between attempts pauses the workflow;
  End validation preserves partial results and never sends robot commands.
  `data/rollouts/validation/<id>/session.json` is immutable and records configuration,
  target count, exact instruction hash, checkpoint, server mode/target and commit.
  `events.jsonl` appends attempt reservations, annotations and early-end events.
  Job metadata links each attempt/request back to the validation, recovering
  across backend restart without modifying historical trials. Duplicate requests
  do not spawn another owner; unconfirmed starts block continuation, and torn event
  tails are never overwritten. Existing runner/collection locks serialize mutations.
  Workspace shows round progress and per-attempt manual success/failure/unjudged
  plus notes; execution failures and time limits never assign task outcomes.
  Annotation corrections append events. Unsaved edits require save/discard before
  switching/continuing/closing; selecting or starting another attempt returns the
  view to the cameras. Read polling is local and does not probe SSH. Dedicated
  core/API and isolated real-API + synthetic-executor browser checks cover repeat,
  readiness/Release gating, count limits, concurrency/idempotency, restart, partial
  ending, annotations and edit protection. Build/lint pass. A two-attempt native
  hold/restart scenario was added to the existing transport integration test but
  is skipped when LeRobot is unavailable. No physical hardware or GPU was opened;
  grouped result browsing remains the next stage.

- Run & Evaluate redesign stage 4 adds a separate Rollout results sidebar page.
  Results now list one entry per rollout execution, newest first, like Datasets;
  instruction text is searchable metadata, not a folder/grouping key. A repeated
  validation keeps all its attempts inside one entry. Each historical standalone
  rollout is displayed as a separate one-attempt run (1/1), without rewriting or
  migrating its files. The list shows instruction, checkpoint, recorded/requested
  counts and status, retaining separate policy, date, mode, limits and
  target/started/released/judged counts per run. A run opens
  an attempt table with metrics, end reasons/errors, local logs, configuration and
  provenance. Outcomes/notes reuse the existing append-only annotation API; edits
  require save/discard before record or sidebar navigation, and selection survives
  navigation/reload. Counts never infer failure from execution errors or merge
  success statistics across policies/modes. Legacy standalone and unlinked saved
  attempts are visible read-only and are not converted into validation records;
  linked trials are not duplicated. Timestamp ordering respects recorded offsets.
  Results polling only uses existing local rollout/validation reads, never SSH or
  hardware. Failed reads retain the last loaded records and disable edits. View
  results in the released execution workspace closes the native dialog before
  navigating to that validation/attempt; live ownership/pending commands/unsaved
  edits block this action. Results can return to Run & Evaluate without starting
  execution. Run listing is a display normalization, not filesystem moves or
  research-role assignments. The current rollout recorder stores no playback
  video; temporary JPEG preview frames are not shown as archived recordings.
  Build/lint, result-identity/count tests and existing API regressions
  pass. Isolated real-API synthetic-record browser checks cover run/
  attempt navigation, partial/failed/legacy records, annotation persistence,
  unsaved guards, search, logs and workspace-to-result handoff. No physical robot,
  GPU or SSH execution was performed for this page.
  The rollout-based revision additionally verifies that matching instructions
  remain separate runs, repeated attempts are not split into duplicate entries,
  legacy runs contain one attempt each and selection survives reload.
  Result details now follow Datasets: a top back link above the instruction/title,
  summary strip, policy/limits panel, left Attempts selector and right selected
  attempt content. Whole result rows (including keyboard Enter/Space) or their date
  button open details. The back link uses normal text color by default and orange
  accent on hover/focus. Delete is reversible result-list archival, confirmed in
  the UI; `data/rollouts/result_archive.jsonl` appends archive/restore events without
  changing trial/session/validation files or removing Jobs/control history. Show
  deleted exposes archived results and Restore; archived outcomes are read-only
  until restored. `/api/rollout-results/archive` GET/POST and `/restore` POST use
  local state only. Live/queued owners and unfinished validations cannot be
  archived, and linked attempts cannot be archived separately from their batch.
  Tests verify source bytes stay unchanged, archive idempotency/recovery, restore,
  active-state refusals and torn-append protection. Isolated synthetic browser
  checks verify cell/row navigation, Attempt selection, deletion persistence and
  restore. Build/lint and related backend/frontend tests pass; no real records
  were archived during development.

This file is the project's memory across sessions. When a decision is made or
reversed update this file in the same change, or the next session will repeat the mistake.

- Rollout results has Merge then Delete in its detail header; no Edit or manual
  Refresh button. The catalog polls every two seconds and retries failed reads.
  Merge creates an immutable named bundle under `rollouts/merged/`, referencing
  original job IDs and snapshotting their manual outcomes/notes and source attempt
  numbers. It requires at least two closed, nondeleted results with equal recorded
  checkpoint, instruction and execution settings, and rejects duplicate attempts.
  Source trials, validations and judgments stay unchanged; later source annotations
  do not rewrite a merged report. Merged outcomes are read-only. Merge supports
  validation runs, historical singles and prior bundles. Deleting/restoring a
  bundle uses the existing append-only result archive, preserving its sources.
