# Training jobs: the contract between lab and `research/train.py`

lab's Train page drives training through two channels only: the CLI
(`scripts/train.sh`, which execs `python -m research.train`) and files in the
run directory. lab never imports `research/` (`tests/test_boundary.py`), so
everything the page needs is in this document. Verified against lerobot
v0.6.1 (git tag `v0.6.1`); see the module docstring of `research/train.py` for
the exact source locations.

## 1. Describe: what to render

```bash
scripts/train.sh --describe
```

Needs no other flag and touches nothing. Prints one JSON object:

| key | meaning |
|---|---|
| `schema_version` | `1`. Bumped on an incompatible change to this output. |
| `entrypoint` | `"scripts/train.sh"` |
| `lerobot_version_tested` | `"0.6.1"` |
| `methods[]` | `name`, `label`, `description`, `flags` (lerobot flags), `max_batch_size_tested`, `oom_batch_size` (or null), `seconds_per_step` (keys are batch sizes as strings), `params` (method-specific inputs; empty for now) |
| `params[]` | one per CLI option: `name`, `flag`, `type` (`string`, `int`, `float`, `bool`, `flag`, `int_list`), `required`, `default`, `choices`, `min`, `label`, `help`, `group` |
| `fixed` | lerobot flags every run gets, and the scheduler |
| `run_name_template` | `"{method}_{dataset_name}_s{seed}_{yyyymmdd-HHMM}"` |
| `run_files` | one line per file in the run directory |

Groups: `basic` (method, dataset, dataset_root, seed, output, steps,
batch_size, save_freq) belongs on the form; `advanced` (lr, warmup_steps,
log_freq, keep_checkpoints, prune_checkpoints, wandb, wandb_project) behind a
disclosure; `fixed` (base) shown, not edited; `fake` (fake,
fake_seconds_per_step, fake_fail) only in fake mode.

Value syntax: `bool` is `--flag=true|false`; `flag` is the bare flag;
`int_list` is comma-separated (`--keep-checkpoints=5000,10000`).

Batch-size limits are hints: show a warning above `max_batch_size_tested`;
`--check` reports the same. Nothing is enforced.

`dataset_name` in the run name is the part of the repo_id after the last `/`.
The page builds `--output` as `<runs root>/<run name>`; see section 4.

## 2. Check: before Start

```bash
scripts/train.sh <the same flags as the run> --check
```

Writes nothing. Prints one JSON object and exits 0 if no check failed, 2 if
any did:

```json
{"ok": true,
 "checks": [{"id": "output", "status": "ok", "message": "..."}, ...],
 "estimated_seconds": 39200,
 "command": "scripts/train.sh --method=h0 --dataset=... --seed=0 ..."}
```

| id | fails when | warns when |
|---|---|---|
| `output` | the run directory exists and is not empty | |
| `warmup` | `--warmup-steps` >= `--steps` | |
| `stats` | `meta/stats.json` is unreadable or lacks q01/q99 for state/action (message says how to recompute) | same problem in fake mode |
| `lerobot` | `lerobot-train` is not on PATH | installed lerobot is not 0.6.1 |
| `batch_size` | | above `max_batch_size_tested` (mentions the measured OOM size) |
| `keep_checkpoints` | | a kept step is never saved (not a multiple of save_freq, not the final step) |

`estimated_seconds` is `seconds_per_step[batch_size] * steps` from
docs/COMPUTE.md, training steps only (startup and checkpoint saves are
extra), or `null` when that batch size was never measured. In fake mode it is
`fake_seconds_per_step * steps`.

`command` is the run's command line with every option written out. Submitting
it is the simplest correct JobSpec.

## 3. Start: building `JobSpec.cmd`

`JobSpec(kind=TRAIN, cmd=..., executor=...)`. Rules:

- Pass every `basic` value explicitly, `--seed` included. Defaults can change
  between commits; an explicit command line reproduces the run (AGENTS.md).
  Taking `command` from `--check` satisfies this.
- `--output` must be new for every run. A non-empty directory is refused
  (exit 2) and never overwritten.
- No `--check`, `--dry-run` or `--describe` in a submitted job.
- The command runs from the repo root on the executing machine.

```bash
scripts/train.sh --method=h0 --dataset=lab/pick_place --dataset-root=<dataset dir on the GPU host> \
  --seed=0 --output=/data/mtrea/data/runs/h0_pick_place_s0_20261031-1200 \
  --steps=10000 --batch-size=16 --save-freq=1000
```

### Fake vs real

Switching the page from fake to real removes `--fake` (and the `fake` group
options) and changes where things live. Nothing else changes: same flags, same
files, same stdout lines.

| | fake | real |
|---|---|---|
| flag | `--fake` | none |
| runs on | lab machine (LocalExecutor) or GPU host (SSH executor) | GPU host, SSH executor |
| run directory | `data/fake/runs/<run name>`, or the host's runs dir | `<data_dir>/runs/<run name>`, e.g. `/data/mtrea/data/runs/` |
| datasets | `data/fake/collection/raw/<name>` | real recordings |
| missing quantile stats | warning on stderr, run continues | refused, exit 2 |
| lerobot | not needed (`research/fake_lerobot_train.py`) | `lerobot-train` v0.6.1 |
| losses, weights | synthetic; placeholder bytes in checkpoint files | real |
| `config.json` | `"fake": true`, `"lerobot_version": "fake"` | `"fake": false`, installed version |
| W&B url | `https://wandb.invalid/...` | real W&B run |
| failure drill | `--fake-fail=oom` (MIG NVML assert at step 2) or `error` (right after the halfway step) | |

`--fake-seconds-per-step` (default 0.01) sets the speed of a fake run.

## 4. Run directory

Every file is written atomically (temp file + rename) except the two
append-only logs. A reader may see the previous version of a JSON file, never
a partial one. In `metrics.jsonl`, ignore a last line without a newline.

| file | written | content |
|---|---|---|
| `config.json` | once, before launch | every resolved option, `fake`, the exact lerobot argv, git commit and dirty flag, lerobot/python versions, host, start time |
| `status.json` | at start, every log step, every checkpoint, on stop, at the end | see below |
| `metrics.jsonl` | one line per lerobot log step (every `--log-freq` steps) | `step`, `step_exact`, `step_logged`, `loss`, `lr`, `epoch`, `grad_norm`, `update_s`, `data_s`, `samples_per_s`, `mem_gb` (only on a GPU), `time` |
| `checkpoints.json` | whenever the set of checkpoints changes | `{"checkpoints": [...], "updated_at"}` |
| `result.json` | on stop (immediately) and at the end | `status`, `exit_code`, `end_time`, `last_step`, `last_loss`, `last_checkpoint_step`, `fake`, and `failure` when failed |
| `train.log` | streamed | lerobot's stdout and stderr, unmodified |
| `lerobot/` | by lerobot | its output_dir; checkpoints in `lerobot/checkpoints/<step>/` |

`status.json`:

| field | meaning |
|---|---|
| `status` | `running`, `done`, `failed`, `stopped` |
| `fake`, `method`, `seed`, `total_steps`, `started_at` | from the command line |
| `step`, `loss`, `lr` | from the latest log line (window averages, as lerobot logs them) |
| `seconds_per_step` | `updt_s + data_s` of the latest log line |
| `eta_s` | `(total_steps - step) * seconds_per_step`; excludes checkpoint saves |
| `last_checkpoint_step` | the latest complete checkpoint, or null |
| `wandb_url` | null unless W&B is on |
| `failure` | `oom` or `error` when failed, else null |
| `updated_at` | time of this write |

Each `checkpoints.json` entry: `step`, `path` (relative to the run directory),
`complete` (step <= the one `last` points to), `has_training_state`, `last`,
`saved_at`.

`status.json` cannot change after the process is SIGKILLed. If the job is no
longer active but `status.json` still says `running`, show the run as ended
with unknown status.

## 5. stdout protocol

Captured in the job log. One line per event, nothing else on stdout. Warnings
and errors go to stderr.

```
STATUS started
PROGRESS step=<n>/<total> loss=<x> lr=<y>
CHECKPOINT step=<n>
WANDB url=<url>
STATUS done|failed|stopped exit=<code>
```

- `CHECKPOINT step=n`: checkpoint n is complete. Every saved checkpoint is
  announced once, in order. It is reported at the next log line or checkpoint
  line after the save, so it lags by up to one `--log-freq` interval. An
  announced checkpoint can be pruned later (section 6). Use
  `checkpoints.json` for what is on disk now.
- `WANDB url=...`: emitted once, ANSI colour codes stripped.
- The files carry the same information. The lines exist for a page that reads
  the job log.

## 6. Checkpoints

lerobot v0.6.1 saves every `--save-freq` steps and always after the final
step, into `checkpoints/<step zero-padded to max(6, digits of --steps)>/`
with `pretrained_model/` (weights, configs, processors) and `training_state/`
(optimizer, scheduler, RNG, step). After each save it re-points
`checkpoints/last` by unlink + symlink.

Pruning (`--prune-checkpoints=true`, the default):

- Runs when lerobot logs "Checkpoint policy after step N" (a save starts) and
  once after the process exits.
- Deletes every checkpoint older than the one `last` points to.
- Steps listed in `--keep-checkpoints` keep `pretrained_model/` and lose only
  `training_state/`.
- Never touches `last` or anything newer, because a save may be in progress.
- If `last` cannot be read (two or more step dirs and the symlink is missing
  through a brief retry), pruning is skipped that time. It never guesses.

So a finished run holds the final checkpoint with its training state, plus
the weights of each kept step. With `--prune-checkpoints=false` every
checkpoint stays.

Only `complete` checkpoints may be evaluated or served. An incomplete one is
still being written, or was cut off by a stop or crash.

Evaluation rule (research/collect/protocol.md): evaluate the last checkpoint
of every method. Kept intermediate checkpoints are for analysis only.

## 7. Exit codes

| code | meaning | status.json / result.json |
|---|---|---|
| 0 | training finished | `done` |
| 1 | lerobot failed (its non-zero code is passed through; killed by signal N gives 128+N) | `failed`, `failure` = `oom` or `error` |
| 2 | refused before launch: bad option, non-empty output, warmup >= steps, missing stats (real mode); also `--check` with a failed check | not written (run dir not created) |
| 127 | `lerobot-train` could not be started | `failed`, `failure` = `error` |
| 143 | stopped by SIGTERM (130 for SIGINT) | `stopped` |

On SIGTERM, `result.json` and `status.json` say `stopped` immediately, the
signal is forwarded to lerobot, and the final prune and files follow when it
exits. lab's runner records a stopped job as STOPPED itself. A job that exits
143 for another reason shows as FAILED in the ledger, so read `status.json`.
On Windows the child is terminated rather than signalled, and the exit code
is lerobot's (usually 1); `status.json` still says `stopped`.

## 8. Not covered here

- Dataset sync is a separate job: the Datasets page's GPU server panel sends
  a training-ready dataset (`lab/core/dataset_sync.py`, a JobKind.SYNC job)
  and `GET /api/datasets/real/<name>/remote` returns its `remote_path`. Use
  that as `--dataset-root` only when its `state` is `synced`.
- Resume: lerobot's `--resume` is not wired, and a stopped run's directory
  cannot be reused. A new run starts from `--base`.
- An eval split: lerobot's held-out-frame `eval_loss` is not configured, and
  held-out *tasks* are measured by rollouts, not by training loss.
- Multi-GPU: one MIG slice, one process.

## 9. How lab runs it

`lab/core/training.py` (`/api/train`, the Train page) implements this
contract; `lab/core/executors/ssh.py` runs GPU-host jobs.

- Targets: `ssh` (the GPU host; real, or `--fake`) and `local` (this machine,
  `--fake` only). An ssh run needs its dataset synced and uses its
  `remote_path` as `--dataset-root`; `--output` is `<data_dir>/runs/<run name>`.
  A local fake run writes `data/fake/runs/<run name>`.
- The form sends only the values the user set. `--check` runs on the target
  (`remote_prefix()` + `bash scripts/train.sh ... --check` over SSH; `python -m
  research.train ... --check` locally) and its `command` is what gets
  submitted: `bash scripts/train.sh ...` on the host, `python -m
  research.train ...` locally (no bash on Windows).
- lab adds its own checks: host reachable, dataset synced, and the host's
  commit. The host runs its own checkout, so `git -C <repo_dir> rev-parse
  HEAD` and `status --porcelain -uno` are compared with this checkout; a
  different or dirty host checkout warns "git pull on the GPU host". It does
  not block: `config.json` records the commit that actually ran.
- Start re-runs the checks on the server. One GPU job at a time on the host
  (see the GPU lock below).
- Run files are read back by path (`status.json`, `metrics.jsonl` from a byte
  offset, `checkpoints.json`, `result.json`, `config.json`), over the SSH
  transport for host runs. Unreachable leaves the job's status unchanged.
- The GPU host is the source of truth for runs on it. `GET /api/train/runs`
  starts from one catalog read of the host (`lab/core/catalog.py`: every
  `<data_dir>/runs/<name>/` holding `status.json` or `config.json`, with its
  four JSON files, size-capped, symlinks skipped) and attaches the local job
  whose `run_dir` matches. A run with no local job was started from another
  machine: it is listed with origin "GPU host" and is read-only (no stop, no job
  log). Local fake runs and ssh jobs the host does not list stay visible from the
  ledger. The response is `{"runs", "host", "unreachable"}`; an unreachable host
  is reported, never shown as "no runs".
- `GET /api/train/host-runs/<name>/{status,metrics,checkpoints,config,result}`
  read a host run by name (validated like a dataset name, joined under
  `<data_dir>/runs`). The job-id endpoints remain for runs this machine started.
- The dataset check passes when the host has a valid
  `<data_dir>/datasets/<name>.manifest.json`, with or without a local copy. A
  local copy whose cached fingerprint differs, or was never computed, is a
  warning: training uses the host's copy.
- GPU lock on the host. TRAIN, NORM_STATS and SERVE_POLICY jobs over SSH start
  through `lab/core/host_jobs.py`, fed on stdin to the configured python: under
  `fcntl.flock` on `<data_dir>/locks/gpu.lock` it lists who holds the GPU and,
  if nobody does, runs the usual `setsid nohup bash -c ...` command and writes
  `<data_dir>/logs/<job id>.job.json` (job_id, kind, pid, run_dir or
  session_dir, label, started_at in UTC, origin = the lab machine's hostname,
  git_commit), all in one SSH round trip. Otherwise it exits 75 with the
  holders and lab refuses with "GPU busy: TRAIN <run> started from <machine>
  at <time>" (HTTP 409). The lock is on the host, so it holds across every lab
  machine; each Runner's own exclusivity check is only a fast first check. An
  unreachable host refuses the start. Other ssh jobs (sync, ...) are unaffected.
- A job record is never proof of life. It is live while there is no
  `<job id>.exit` and `ps -ww -o stat=,args= -p <pid>` shows a non-zombie
  process whose command line contains the job id (a PID reused after a
  container restart does not). Processes running `research/train.py`,
  `research.train`, `research.serve_policy` or `scripts/{train,serve_policy}.sh`
  outside a live record's session (not `--describe`/`--check`) hold the GPU
  too, as "unrecorded". The catalog returns both as `gpu_jobs`, read-only;
  dead records are left in place.
- "Running" comes from a live process, not from `status.json` (its
  `updated_at` changes only on events, so its age proves nothing). A host run is
  running while this machine's job is active, or a live record trains its
  `run_dir`, or an unrecorded training process exists. Files that say
  "running" with none of these (SIGKILL, container restart: no `result.json`)
  show as `ended_unknown`, "ended without a result (process gone)"; runs from
  before the lock have no record and are judged the same way. If the host
  cannot list its processes, the files' word stands.
- Train and Run & Evaluate show "GPU in use" from `GET /api/remote/gpu`
  (`{"known", "host", "error", "holders"}`): kind, run or session name, origin
  machine and start time. Stopping another machine's job is not available.

## 10. Pulling a checkpoint to another machine

Checkpoints stay on the GPU host. lab can copy one to the machine it runs on
(`lab/core/checkpoint_sync.py`, the Checkpoint page's "Download to this
machine"); research/train.py's files and layout are unchanged by it.

- Request: run name, step, and part: `model` (`pretrained_model/`) or `full`
  (`pretrained_model/` + `training_state/`, only while checkpoints.json says
  `has_training_state`; kept steps are weights-only after pruning).
- Source: `<data_dir>/runs/<run>/<path from checkpoints.json>/<part>`. The entry
  must be `complete`, and its path relative, without `..`, normalizing inside the
  run directory (the check `serving.last_checkpoint` uses).
- Refused while the run is live: a local TRAIN job is active, or the host's GPU
  jobs train it (or files say `running` and the host cannot list its jobs).
  Pruning may delete or slim checkpoints during a copy. `ended_unknown`, `done`,
  `stopped` and `failed` runs are allowed.
- The host hashes each part (`dataset_manifest.py` from stdin); the copy is
  staged under `data/checkpoints/.incoming/<run>/<step>/<part>`, hashed locally,
  and must match before it is renamed into `data/checkpoints/<run>/<step>/<part>`.
  `checkpoint.manifest.json` records run, step, parts, fingerprint (all parts'
  files as `<part>/<relpath>`), file count, bytes, host, source path, pull time,
  config.json essentials (method, seed, dataset, base, training commit) and lab's
  commit. A local copy is immutable: the same fingerprint is "already pulled", a
  different one is refused.
- Job protocol: `PROGRESS phase=hash|check|transfer|verify percent=<n>`,
  `PULLED fingerprint=<sha256> path=<dir> already=true|false`; exit 0, 1 failed,
  2 refused, 143 stopped (the staged copy resumes on the next pull).
- API: `POST /api/checkpoints/pull {run, step, part}` -> job; `GET
  /api/checkpoints/local` -> `{"checkpoints", "jobs"}`; `DELETE
  /api/checkpoints/local/<run>/<step>?which=copy|partial` archives to
  `data/trash/checkpoints/`. `GET /api/train/host-runs/<name>/checkpoints`
  carries `local` (step -> this machine's copy) and `/api/train/runs` entries
  carry `local_checkpoints`.
