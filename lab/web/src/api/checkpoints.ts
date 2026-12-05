import { hardwarePost, hardwareRequest } from './hardware';

// model: pretrained_model only (what serving loads); full: also training_state.
export type CheckpointPart = 'model' | 'full';

// A checkpoint copied from the GPU host (lab.core.checkpoint_sync.local_checkpoints).
// on_this_machine: a manifest records its fingerprint. partial: staged or unrecorded;
// pulling again resumes or checks it.
export type LocalCheckpoint = {
  run: string;
  step: number;
  path: string;
  state: 'on_this_machine' | 'partial';
  parts: string[];
  fingerprint: string | null;
  total_bytes: number | null;
  file_count: number | null;
  pulled_at: string | null;
  host: string | null;
  source_path: string | null;
  run_config: Record<string, unknown> | null;
  message: string | null;
  staging: {
    path: string;
    staged_bytes: number;
    expected_bytes: number | null;
    part: CheckpointPart | null;
    started_at: string | null;
  } | null;
};

export type PullJob = {
  id: string;
  status: string;
  exit_code: number | null;
  submitted_at: string;
  spec: { kind: string; label: string; metadata: { run?: string; step?: number; part?: CheckpointPart } };
};

export type LocalCheckpoints = { checkpoints: LocalCheckpoint[]; jobs: PullJob[] };

export type PullProgress = { phase: 'hash' | 'check' | 'transfer' | 'verify'; percent: number };

// What the job log says once a pull has ended.
export type PullOutcome = { fingerprint: string | null; path: string | null; already: boolean; error: string | null };

export function loadLocalCheckpoints(signal?: AbortSignal) {
  return hardwareRequest<LocalCheckpoints>('/api/checkpoints/local', { signal });
}

export function pullCheckpoint(run: string, step: number, part: CheckpointPart) {
  return hardwarePost<PullJob>('/api/checkpoints/pull', { run, step, part });
}

export function deleteLocalCheckpoint(run: string, step: number, which: 'copy' | 'partial') {
  return hardwareRequest<{ archive_location: string }>(
    `/api/checkpoints/local/${encodeURIComponent(run)}/${step}?which=${which}`,
    { method: 'DELETE' },
  );
}

async function jobLog(jobId: string, signal?: AbortSignal) {
  const log = await hardwareRequest<{ content: string }>(
    `/api/jobs/${encodeURIComponent(jobId)}/logs?tail_lines=300`, { signal },
  );
  return log.content.split('\n');
}

// The last PROGRESS line of lab.core.checkpoint_sync in the job log.
export async function loadPullProgress(jobId: string, signal?: AbortSignal) {
  let progress: PullProgress | null = null;
  for (const line of await jobLog(jobId, signal)) {
    const match = /^PROGRESS phase=(hash|check|transfer|verify) percent=(\d+)/.exec(line);
    if (match) progress = { phase: match[1] as PullProgress['phase'], percent: Number(match[2]) };
  }
  return progress;
}

export async function loadPullOutcome(jobId: string, signal?: AbortSignal): Promise<PullOutcome> {
  const outcome: PullOutcome = { fingerprint: null, path: null, already: false, error: null };
  for (const line of await jobLog(jobId, signal)) {
    const pulled = /^PULLED fingerprint=(\S+) path=(.*) already=(true|false)$/.exec(line);
    if (pulled) Object.assign(outcome, { fingerprint: pulled[1], path: pulled[2], already: pulled[3] === 'true' });
    if (line.startsWith('error: ')) outcome.error = line.slice('error: '.length);
  }
  return outcome;
}

export function formatBytes(bytes: number | null | undefined) {
  if (bytes === null || bytes === undefined) return '—';
  if (bytes < 1e6) return `${(bytes / 1e3).toFixed(1)} kB`;
  if (bytes < 1e9) return `${(bytes / 1e6).toFixed(1)} MB`;
  return `${(bytes / 1e9).toFixed(2)} GB`;
}

export function jobFor(jobs: PullJob[], run: string, step: number) {
  return jobs.find(j => j.spec.metadata.run === run && j.spec.metadata.step === step) ?? null;
}
