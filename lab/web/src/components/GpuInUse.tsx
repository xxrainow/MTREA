import { useEffect, useState } from 'react';
import { loadGpuStatus } from '../api/remote';
import type { GpuHolder, GpuStatus } from '../api/remote';
import './GpuInUse.css';

const kindLabels: Record<GpuHolder['kind'], string> = {
  train: 'Training',
  norm_stats: 'Normalization stats',
  serve_policy: 'Policy server',
  unrecorded: 'GPU process not started by the lab',
};

function when(value: string | null) {
  if (!value) return null;
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function describe(holder: GpuHolder) {
  if (holder.kind === 'unrecorded') {
    return `${kindLabels.unrecorded} · pid ${holder.pid ?? '?'}${holder.cmd ? ` · ${holder.cmd}` : ''}`;
  }
  const name = holder.run_name ?? holder.run ?? holder.label ?? holder.job_id ?? '?';
  const started = when(holder.started_at);
  return [`${kindLabels[holder.kind]} ${name}`, holder.origin && `from ${holder.origin}`,
    started && `started ${started}`].filter(Boolean).join(' · ');
}

// Who holds the GPU on the host, from the catalog (refreshed every few seconds).
// Read-only: stopping another machine's job is not available here.
export default function GpuInUse({ className }: { className: string }) {
  const [status, setStatus] = useState<GpuStatus | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const poll = () => loadGpuStatus(controller.signal)
      .then(next => { if (!controller.signal.aborted) setStatus(next); })
      .catch(() => { if (!controller.signal.aborted) setStatus(null); });
    void poll();
    const timer = window.setInterval(() => void poll(), 5000);
    return () => { controller.abort(); window.clearInterval(timer); };
  }, []);

  if (!status) return null;
  if (!status.known) {
    return <p className={className} role="status">GPU status unknown: {status.error ?? 'the GPU host did not answer'}. A start is checked on the host anyway.</p>;
  }
  if (status.holders.length === 0) return null;
  return <div className={className} role="status">
    <strong>GPU in use</strong>
    <ul>{status.holders.map((holder, index) => <li key={`${holder.job_id ?? holder.pid ?? index}`}>{describe(holder)}</li>)}</ul>
    <small>A new training run or policy server will be refused until it ends. Stopping a job from another machine is not available here.</small>
  </div>;
}
