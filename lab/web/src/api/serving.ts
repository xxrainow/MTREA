import { hardwarePost, hardwareRequest } from './hardware';
import type { TrainJob } from '../training/model';

export type ServeRequest = {
  target: 'ssh' | 'local';
  mode: 'real' | 'hold';
  // ssh: the run on the GPU host, whichever machine trained it.
  run: string | null;
  dataset_name: string | null;
};

// The last complete checkpoint of one real run on the GPU host.
export type PolicyCheckpoint = {
  run: string;
  run_dir: string;
  // This machine's training job for the run; null when trained from another machine.
  job_id: string | null;
  // "ended_unknown": its process is gone without result.json; its checkpoints no longer change.
  state: string;
  step: number;
  label: string;
  path: string;
  checkpoint: string;
};

export type PolicyCheckpointsResponse = {
  checkpoints: PolicyCheckpoint[];
  errors: string[];
};

export type PolicySession = {
  job: TrainJob;
  state: string;

  status: {
    fake: boolean;
    checkpoint: string;
    client_connected: boolean;
    counts: Record<string, number>;
    last_error: string | null;
    last_refusal: string | null;
  } | null;

  session: Record<string, unknown> | null;
  unreachable: string | null;
  read_error: string | null;
  tunnel: TrainJob | null;
};

export function policySessionReady(session: PolicySession) {
  return ['ready', 'serving'].includes(session.state)
    && ['running', 'queued'].includes(session.job.status)
    && !session.unreachable && !session.read_error
    && (session.job.spec.executor === 'local' || session.tunnel?.status === 'running');
}

export function startPolicy(body: ServeRequest) {
  return hardwarePost<TrainJob>('/api/serve/start', body);
}

export function loadPolicyCheckpoints(signal?: AbortSignal) {
  return hardwareRequest<PolicyCheckpointsResponse>(
    '/api/serve/checkpoints',
    { signal },
  );
}

export function loadPolicySessions(signal?: AbortSignal) {
  return hardwareRequest<PolicySession[]>(
    '/api/serve/sessions',
    { signal },
  );
}

export function openPolicyTunnel(jobId: string) {
  return hardwarePost<TrainJob>(
    `/api/serve/sessions/${encodeURIComponent(jobId)}/tunnel`,
  );
}
