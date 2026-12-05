import { useEffect, useState } from 'react';
import { errorMessage } from '../api/hardware';
import { loadCheckpoints, loadRunConfig, loadRuns } from '../api/training';
import type { CheckpointsResponse } from '../api/training';
import { checkpointId, findRun, parseCheckpointId, runApiPath, sortCheckpoints, stateLabel } from '../training/model';
import type { CheckpointEntry, RunsResponse } from '../training/model';
import CheckpointTrainingCurves from '../components/CheckpointTrainingCurves';
import CheckpointPullPanel from '../components/CheckpointPullPanel';
import {
  deleteLocalCheckpoint, formatBytes, jobFor, loadLocalCheckpoints, loadPullProgress,
} from '../api/checkpoints';
import type { LocalCheckpoint, LocalCheckpoints, PullJob, PullProgress } from '../api/checkpoints';
import { localLabel, progressText } from '../training/pull';
import './TrainPage.css';
import './CheckpointPage.css';

type Props = {
  // "<run key or job id>:<step>" of a checkpoint to show in detail, e.g. from Train's View final checkpoint.
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  onOpenJob?: (jobId: string) => void;
};

const POLL_MS = 1000;

function hostPath(response: CheckpointsResponse, entry: CheckpointEntry) {
  const sep = response.run_dir.includes('\\') ? '\\' : '/';
  return `${response.run_dir}${sep}${entry.path.replaceAll('/', sep)}`;
}

export default function CheckpointPage({ selectedId, onSelect, onOpenJob }: Props) {
  const [listing, setListing] = useState<RunsResponse | null>(null);
  // Run key ("host:<name>" or "job:<id>"): runs on the GPU host are identified by name.
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [checkpoints, setCheckpoints] = useState<CheckpointsResponse | null>(null);
  const [config, setConfig] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState('');
  const [refresh, setRefresh] = useState(0);
  // Checkpoints pulled to this machine, and checkpoint pull jobs (newest first).
  const [local, setLocal] = useState<LocalCheckpoints | null>(null);
  const [localError, setLocalError] = useState('');
  const [progress, setProgress] = useState<PullProgress | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [notice, setNotice] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    loadLocalCheckpoints(controller.signal)
      .then(next => { setLocal(next); setLocalError(''); })
      .catch(reason => { if (!controller.signal.aborted) setLocalError(errorMessage(reason)); });
    return () => controller.abort();
  }, [refresh]);

  const activeJob = local?.jobs.find(j => j.status === 'running') ?? null;
  const activeJobId = activeJob?.id ?? null;

  // While a pull runs: its progress from the job log, and the local list (which carries the job's end).
  useEffect(() => {
    if (!activeJobId) return;
    const controller = new AbortController();
    const timer = window.setInterval(() => {
      void Promise.all([loadLocalCheckpoints(controller.signal), loadPullProgress(activeJobId, controller.signal)])
        .then(([next, nextProgress]) => {
          if (controller.signal.aborted) return;
          setLocal(next);
          setProgress(nextProgress);
        })
        .catch(() => { /* a missed poll is retried on the next tick */ });
    }, POLL_MS);
    return () => { window.clearInterval(timer); controller.abort(); };
  }, [activeJobId]);

  function pullStarted(job: PullJob) {
    setProgress(null);
    setNotice('');
    setLocal(current => current ? { ...current, jobs: [job, ...current.jobs] } : { checkpoints: [], jobs: [job] });
  }

  async function removeLocal(item: LocalCheckpoint) {
    const which = item.state === 'partial' && item.staging && !item.parts.length ? 'partial' : 'copy';
    const what = which === 'partial' ? 'the partly downloaded copy' : "this machine's copy";
    const confirmed = window.confirm(
      `Delete ${what} of ${item.run} step ${item.step}?\n\n` +
        'It is moved to data/trash/checkpoints on this machine and can be restored by hand.\n' +
        "The GPU host's checkpoint is not touched.",
    );
    if (!confirmed) return;
    const key = `${item.run}:${item.step}`;
    setDeleting(key);
    setLocalError('');
    try {
      const result = await deleteLocalCheckpoint(item.run, item.step, which);
      setNotice(`${item.run} step ${item.step} removed from this machine. Files preserved at ${result.archive_location}.`);
      setLocal(await loadLocalCheckpoints());
    } catch (reason) {
      setLocalError(errorMessage(reason));
    } finally {
      setDeleting(null);
    }
  }

  useEffect(() => {
    const controller = new AbortController();
    loadRuns(controller.signal)
      .then(next => { setListing(next); setError(''); })
      .catch(reason => { if (!controller.signal.aborted) setError(errorMessage(reason)); });
    return () => controller.abort();
  }, [refresh]);

  const runs = listing?.runs ?? null;
  const selected = selectedId ? parseCheckpointId(selectedId) : null;
  // A direct link from Train takes precedence over the last browsed run.
  const run = (runs && findRun(runs, selected?.jobId ?? selectedRunId)) ?? runs?.[0] ?? null;
  const runId = run?.key ?? null;
  const runPath = run ? runApiPath(run) : null;

  useEffect(() => {
    if (!runPath) return;
    const controller = new AbortController();
    Promise.all([loadCheckpoints(runPath, controller.signal), loadRunConfig(runPath, controller.signal)])
      .then(([nextCheckpoints, nextConfig]) => {
        if (controller.signal.aborted) return;
        setCheckpoints(nextCheckpoints);
        setConfig(nextConfig.config);
        setError('');
      })
      .catch(reason => {
        if (controller.signal.aborted) return;
        setCheckpoints(null);
        setError(errorMessage(reason));
      });
    return () => controller.abort();
  }, [runPath, refresh]);

  const entries = checkpoints && checkpoints.run_dir === run?.run_dir
    ? sortCheckpoints(checkpoints.checkpoints?.checkpoints ?? []) : [];
  const detail = selected && run && findRun([run], selected.jobId) ? entries.find(c => c.step === selected.step) ?? null : null;
  const lastCheckpoint = entries.find(c => c.last && c.complete);
  const fake = run?.status?.fake ?? run?.fake ?? false;
  const onHost = run?.location === 'host';
  const elsewhere = run?.origin === 'GPU host';
  const localSteps = new Map((local?.checkpoints ?? []).filter(c => c.run === run?.host_run).map(c => [c.step, c]));
  const hostUnreachable = listing?.unreachable ?? run?.unreachable ?? null;
  const pullProps = (entry: CheckpointEntry) => {
    const job = run?.host_run ? jobFor(local?.jobs ?? [], run.host_run, entry.step) : null;
    return { local: localSteps.get(entry.step) ?? null, job, activeJob, hostUnreachable,
             progress: job && job.id === activeJobId ? progress : null, onStarted: pullStarted, onOpenJob };
  };

  function selectRun(id: string) {
    setSelectedRunId(id);
    onSelect(null);
  }
  function showList() {
    if (runId) setSelectedRunId(runId);
    onSelect(null);
  }

  return <main className="train-page">
    <div className="train-heading">
      <div><h1>Checkpoint</h1><p>Browse checkpoints from each training run, as listed in its checkpoints.json.</p></div>
      <button type="button" onClick={() => setRefresh(k => k + 1)}>Refresh</button>
    </div>
    {error && <p className="train-errors" role="alert">{error}</p>}
    {listing?.unreachable && <p className="train-errors" role="alert">GPU host runs unavailable: {listing.unreachable}. Runs on the GPU host are not shown until it answers; this is not an empty list.</p>}
    <div className="checkpoint-layout">
      <section className="train-panel checkpoint-runs" aria-label="Training runs">
        <div className="checkpoint-runs-heading"><h2>Training runs</h2><span className="train-badge">{runs?.length ?? 0}</span></div>
        <div className="checkpoint-run-list">
          {(runs ?? []).map(item => <button
            key={item.key} type="button" className="checkpoint-run"
            aria-pressed={runId === item.key} onClick={() => selectRun(item.key)}
          ><span>{item.name}</span><small>{stateLabel(item.state, item.status?.failure)}{item.fake ? ' · Fake' : ''} · {item.checkpoint_count ?? 0} checkpoints{item.local_checkpoints ? ` · ${item.local_checkpoints} on this machine` : ''}{item.origin === 'GPU host' ? ' · from another machine' : ''}</small></button>)}
        </div>
        {runs !== null && !runs.length && <p className="train-empty checkpoint-runs-empty">{listing?.unreachable ? 'No runs to show while the GPU host is unreachable.' : 'No training runs yet.'}</p>}
      </section>
      <section className="train-panel checkpoint-content" aria-label="Selected run checkpoints">
        {!run ? <><h2>Saved checkpoints</h2><p className="train-empty">{runs === null ? 'Loading…' : 'Start a training run from Train to create one.'}</p></> : <>
          <div className="train-panel-heading"><h2>{run.name}</h2><span className="train-run-badges">{fake && <span className="train-badge train-badge-fake">Fake</span>}{elsewhere && <span className="train-badge" title="Started from another machine. Stop and the job log are available only on the machine that started it.">Read-only</span>}<span className="train-badge">{stateLabel(run.state, run.status?.failure)}</span></span></div>
          <dl className="checkpoint-summary">
            <div><dt>Method</dt><dd>{run.status?.method ?? '—'}</dd></div>
            <div><dt>Seed</dt><dd>{run.status?.seed ?? '—'}</dd></div>
            <div><dt>Target</dt><dd>{onHost ? `GPU host${listing?.host ? ` · ${listing.host}` : ''}` : 'This machine'}</dd></div>
            <div><dt>Started from</dt><dd>{elsewhere ? 'Another machine · read-only here' : 'This machine'}</dd></div>
            <div><dt>Job</dt><dd>{run.job?.id ?? '—'}</dd></div>
            <div><dt>Last checkpoint</dt><dd>{lastCheckpoint ? `Step ${lastCheckpoint.step.toLocaleString()}` : '—'}</dd></div>
          </dl>
          {run.unreachable && <p className="train-note" role="status">GPU host unreachable: {run.unreachable}</p>}
          {Object.entries(run.errors).map(([file, message]) => <p key={file} className="train-note" role="status">{file}: {message}</p>)}
          {elsewhere && <p className="train-note">This run was started from another machine. Its files are read from the GPU host; stopping it and its job log are available only on the machine that started it.</p>}
          {detail ? <>
            <button type="button" className="checkpoint-back" onClick={showList}>← Checkpoint list</button>
            <h2>Step {detail.step.toLocaleString()} · {detail.last ? 'Last' : 'Kept'}</h2>
            <dl className="train-details">
              <div><dt>Path on {onHost ? 'the GPU host' : 'this machine'}</dt><dd className="train-path">{checkpoints && hostPath(checkpoints, detail)}</dd></div>
              <div><dt>Contents</dt><dd>{detail.has_training_state ? 'Full · weights and training state' : 'Weights only'}</dd></div>
              <div><dt>Complete</dt><dd>{detail.complete ? 'Yes' : 'No · still being written or cut off'}</dd></div>
              <div><dt>Saved at</dt><dd>{new Date(detail.saved_at).toLocaleString()}</dd></div>
              <div><dt>Git commit (run host)</dt><dd>{String(config?.git_commit ?? '—')}{config?.git_dirty ? ' · dirty' : ''}</dd></div>
            </dl>
            {run.host_run && <CheckpointPullPanel run={run} entry={detail} {...pullProps(detail)} />}
            <details key={selectedId}><summary>Run configuration and provenance (config.json)</summary><pre className="train-log">{config ? JSON.stringify(config, null, 2) : 'config.json not written yet.'}</pre></details>
          </> : <>
            <div className="train-panel-heading"><h2>Saved checkpoints</h2><span className="train-badge">{entries.length}</span></div>
            <div className="train-checkpoints-table-wrapper"><table className="train-checkpoints-table checkpoint-table">
              <thead><tr><th scope="col">Checkpoint</th><th scope="col">Contents</th><th scope="col">Saved</th>{run.host_run && <th scope="col">This machine</th>}<th scope="col"><span className="train-sr-only">Actions</span></th></tr></thead>
              <tbody>{entries.map(c => <tr key={c.step}>
                <td>Step {c.step.toLocaleString()} {c.last ? <span className="checkpoint-final">Last</span> : <span className="checkpoint-intermediate">· Kept</span>}{!c.complete && <span className="checkpoint-intermediate"> · incomplete</span>}</td>
                <td>{c.has_training_state ? 'Full' : 'Weights only'}</td>
                <td>{new Date(c.saved_at).toLocaleString()}</td>
                {run.host_run && (() => {
                  const props = pullProps(c);
                  const pulling = props.job?.status === 'running';
                  return <td className="checkpoint-local-cell">
                    <small>{pulling ? progressText(props.progress) : localLabel(props.local, false) || '—'}</small>
                    {c.complete && <CheckpointPullPanel run={run} entry={c} {...props} compact />}
                  </td>;
                })()}
                <td><button type="button" onClick={() => onSelect(checkpointId(run.key, c.step))} aria-label={`View ${run.name} step ${c.step}`}>View details</button></td>
              </tr>)}
              {!entries.length && <tr><td colSpan={run.host_run ? 5 : 4} className="train-empty">{run.state === 'running' || run.state === 'starting' ? 'No checkpoints yet. Waiting for the first save.' : 'This run has no checkpoint on disk.'}</td></tr>}
              </tbody>
            </table></div>
            <p className="train-note">Latest step first. Older checkpoints are pruned unless kept with --keep-checkpoints. Checkpoints stay on the GPU host unless downloaded; a download copies them here and never changes the host.</p>
          </>}
          {runPath && <CheckpointTrainingCurves key={`${run.key}:${refresh}`} runPath={runPath} fake={fake} />}
        </>}
      </section>
    </div>
    <section className="train-panel checkpoint-local" aria-label="Local checkpoints">
      <div className="train-panel-heading"><h2>Local checkpoints</h2><span className="train-badge">{local?.checkpoints.length ?? 0}</span></div>
      {localError && <p className="train-errors" role="alert">{localError}</p>}
      {notice && <p className="train-note" role="status">{notice}</p>}
      {activeJob && <p className="train-note" role="status">
        Downloading {activeJob.spec.metadata.run} step {activeJob.spec.metadata.step} · {progressText(progress)}{' '}
        {onOpenJob && <button type="button" onClick={() => onOpenJob(activeJob.id)}>Open job</button>}
      </p>}
      <div className="train-checkpoints-table-wrapper"><table className="train-checkpoints-table checkpoint-table">
        <thead><tr><th scope="col">Run</th><th scope="col">Step</th><th scope="col">State</th><th scope="col">Size</th><th scope="col">Fingerprint</th><th scope="col">Pulled</th><th scope="col"><span className="train-sr-only">Actions</span></th></tr></thead>
        <tbody>{(local?.checkpoints ?? []).map(item => <tr key={`${item.run}:${item.step}`}>
          <td>{item.run}</td>
          <td>{item.step.toLocaleString()}</td>
          <td title={item.message ?? undefined}>{localLabel(item, false)}</td>
          <td>{formatBytes(item.total_bytes ?? item.staging?.expected_bytes)}</td>
          <td><code title={item.fingerprint ?? undefined}>{item.fingerprint ? item.fingerprint.slice(0, 12) : '—'}</code></td>
          <td>{item.pulled_at ? new Date(item.pulled_at).toLocaleString() : '—'}</td>
          <td><button type="button" disabled={Boolean(activeJob) || deleting !== null}
                      title={activeJob ? 'A checkpoint download is running.' : undefined}
                      onClick={() => void removeLocal(item)}
                      aria-label={`Delete local copy of ${item.run} step ${item.step}`}>
            {deleting === `${item.run}:${item.step}` ? 'Deleting…' : 'Delete'}
          </button></td>
        </tr>)}
        {local !== null && !local.checkpoints.length && <tr><td colSpan={7} className="train-empty">No checkpoints on this machine. Download one from a run above.</td></tr>}
        </tbody>
      </table></div>
      <p className="train-note">Stored under data/checkpoints/&lt;run&gt;/&lt;step&gt; with checkpoint.manifest.json. Delete moves a copy to data/trash/checkpoints; the GPU host is never changed.</p>
    </section>
    <p className="train-note">Only complete checkpoints may be evaluated. Evaluation uses the last checkpoint of every method. Training loss is not task success rate.</p>
  </main>;
}
