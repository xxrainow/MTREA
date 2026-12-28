import type { LocalCheckpoint, PullJob, PullProgress } from '../api/checkpoints';
import type { CheckpointEntry, RunSummary } from './model';

const phaseLabels: Record<PullProgress['phase'], string> = {
  hash: 'Hashing on GPU host',
  check: 'Checking free space',
  transfer: 'Downloading',
  verify: 'Verifying on this machine',
};

// Why a checkpoint cannot be downloaded now, or '' when it can. The server checks again.
export function pullBlocked(run: RunSummary, entry: CheckpointEntry, hostUnreachable: string | null,
                            activeJob: PullJob | null): string {
  if (!run.host_run) return 'Only runs on the GPU host can be downloaded.';
  if (run.fake || run.status?.fake) return 'Fake run: its checkpoint files are placeholders.';
  if (hostUnreachable) return `GPU host unreachable: ${hostUnreachable}`;
  if (run.state === 'running' || run.state === 'starting') {
    return 'Still training: pruning may change checkpoints during a copy. Download after it ends.';
  }
  if (!entry.complete) return 'Incomplete checkpoint: still being written or cut off.';
  if (activeJob) return `Another checkpoint download is running (job ${activeJob.id}).`;
  return '';
}

export function progressText(progress: PullProgress | null) {
  return progress ? `${phaseLabels[progress.phase]} · ${progress.percent}%` : 'Starting…';
}

export function localLabel(local: LocalCheckpoint | null, running: boolean) {
  if (running) return 'Downloading…';
  if (!local) return '';
  if (local.state === 'on_this_machine') {
    return `On this machine${local.parts.includes('training_state') ? ' · full' : ' · model'}`
      + (local.staging ? ' · partial extra part' : '');
  }
  return 'Partial · resumable';
}
