import { useEffect, useState } from 'react';
import { errorMessage } from '../api/hardware';
import { formatBytes, loadPullOutcome, pullCheckpoint } from '../api/checkpoints';
import type { CheckpointPart, LocalCheckpoint, PullJob, PullOutcome, PullProgress } from '../api/checkpoints';
import type { CheckpointEntry, RunSummary } from '../training/model';
import { localLabel, progressText, pullBlocked } from '../training/pull';

type Props = {
  run: RunSummary;
  entry: CheckpointEntry;
  local: LocalCheckpoint | null;
  // The newest pull job for this checkpoint, and whichever pull is running now.
  job: PullJob | null;
  activeJob: PullJob | null;
  progress: PullProgress | null;
  hostUnreachable: string | null;
  compact?: boolean;
  onStarted: (job: PullJob) => void;
  onOpenJob?: (jobId: string) => void;
};

export default function CheckpointPullPanel({
  run, entry, local, job, activeJob, progress, hostUnreachable, compact = false, onStarted, onOpenJob,
}: Props) {
  const [part, setPart] = useState<CheckpointPart>('model');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const [outcome, setOutcome] = useState<PullOutcome | null>(null);
  const running = job?.status === 'running';
  const finishedId = job && !running ? job.id : null;

  useEffect(() => {
    if (compact || !finishedId) return;
    const controller = new AbortController();
    loadPullOutcome(finishedId, controller.signal)
      .then(next => { if (!controller.signal.aborted) setOutcome(next); })
      .catch(() => { if (!controller.signal.aborted) setOutcome(null); });
    return () => controller.abort();
  }, [compact, finishedId]);

  const blocked = pullBlocked(run, entry, hostUnreachable, activeJob);
  const fullBlocked = entry.has_training_state ? '' : 'Weights only: its training state was pruned.';
  const effectivePart = fullBlocked ? 'model' : part;
  const disabled = Boolean(blocked) || submitting;

  async function start() {
    setSubmitting(true);
    setError('');
    setOutcome(null);
    try {
      onStarted(await pullCheckpoint(run.host_run!, entry.step, effectivePart));
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setSubmitting(false);
    }
  }

  const controls = <span className="checkpoint-pull-controls">
    <select aria-label={`Part to download for step ${entry.step}`} value={effectivePart} disabled={disabled}
            onChange={e => setPart(e.target.value as CheckpointPart)}>
      <option value="model">Model</option>
      <option value="full" disabled={Boolean(fullBlocked)} title={fullBlocked || undefined}>Full</option>
    </select>
    <button type="button" disabled={disabled} title={blocked || undefined} onClick={() => void start()}
            aria-label={`Download ${run.name} step ${entry.step} to this machine`}>
      {running ? 'Downloading…' : submitting ? 'Starting…' : 'Download to this machine'}
    </button>
  </span>;

  if (compact) {
    return <>{controls}{error && <small className="checkpoint-pull-error" role="alert">{error}</small>}</>;
  }

  const size = local?.total_bytes ?? local?.staging?.expected_bytes ?? null;
  return <section className="checkpoint-pull" aria-label="Download to this machine">
    <div className="train-panel-heading">
      <h3>This machine</h3>
      {localLabel(local, running) && <span className="train-badge">{localLabel(local, running)}</span>}
    </div>
    <dl className="train-details">
      <div><dt>Size</dt><dd>{size !== null ? formatBytes(size) : 'Known after hashing on the GPU host'}</dd></div>
      {local?.state === 'on_this_machine' && <>
        <div><dt>Local path</dt><dd className="train-path">{local.path}</dd></div>
        <div><dt>Fingerprint</dt><dd className="train-path">{local.fingerprint}</dd></div>
        <div><dt>Pulled at</dt><dd>{local.pulled_at ? new Date(local.pulled_at).toLocaleString() : '—'}</dd></div>
      </>}
      {local?.staging && <div><dt>Staged</dt>
        <dd>{formatBytes(local.staging.staged_bytes)}{local.staging.expected_bytes ? ` of ${formatBytes(local.staging.expected_bytes)}` : ''} · resumes on the next download</dd></div>}
      {local?.message && <div><dt>Note</dt><dd>{local.message}</dd></div>}
    </dl>
    {running && <div className="checkpoint-pull-progress" role="status">
      <span>{progressText(progress)}</span>
      <progress max={100} value={progress?.percent ?? 0} />
    </div>}
    {!running && outcome && job?.status === 'done' && <p className="train-note" role="status">
      {outcome.already ? 'Already pulled: the fingerprint matches the GPU host\'s copy.' : 'Downloaded and verified.'}
      {outcome.fingerprint && <> Fingerprint <code>{outcome.fingerprint}</code>.</>}
    </p>}
    {!running && job && job.status !== 'done' && <p className="train-errors" role="alert">
      Last download {job.status}{outcome?.error ? `: ${outcome.error}` : '. See the job log for details.'}
    </p>}
    {error && <p className="train-errors" role="alert">{error}</p>}
    <div className="checkpoint-pull-actions">
      {controls}
      {job && onOpenJob && <button type="button" onClick={() => onOpenJob(job.id)}>Open job {job.id}</button>}
    </div>
    {blocked && !running && <p className="train-note">{blocked}</p>}
    <p className="train-note">Model copies pretrained_model (what serving loads); Full adds training_state, which only the last checkpoint keeps. The copy is verified against a fingerprint computed on the GPU host and never changed afterwards. Nothing on the GPU host is modified.</p>
  </section>;
}

