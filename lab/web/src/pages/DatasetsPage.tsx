import { useEffect, useRef, useState } from 'react';
import { deleteDataset, loadDataset, loadDatasets } from '../api/datasets';
import type { DatasetDetail, DatasetReference, DatasetSummary } from '../api/datasets';
import DatasetEpisodeVideos from '../components/DatasetEpisodeVideos';
import './DatasetsPage.css';
import DatasetEditDialog from '../components/DatasetEditDialog';
import DatasetMergeDialog from '../components/DatasetMergeDialog';
import DatasetJointChart from '../components/DatasetJointChart';
import DatasetRemotePanel from '../components/DatasetRemotePanel';
import { loadGpuHostDatasets } from '../api/remote';
import type { HostDataset, RemoteMarker } from '../api/remote';

type Props = {
  initialDataset?: DatasetReference | null;
  onOpenJob?: (jobId: string) => void;
};

const markerLabels: Record<RemoteMarker, string> = {
  synced: 'Synced',
  different: 'Different copy',
  not_synced: 'Not synced',
  not_sent_fake: 'Not sent: fake',
  on_host: 'On GPU host',
  unknown: 'Unknown',
};

const HOST_ONLY_NOTE = 'Only on the GPU host: usable for training. Browsing, edit, merge and delete need a local copy.';

function DatasetsPage({ initialDataset = null, onOpenJob }: Props) {
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [selected, setSelected] = useState<DatasetReference | null>(initialDataset);
  const [detail, setDetail] = useState<DatasetDetail | null>(null);
  const [episodeIndex, setEpisodeIndex] = useState(0);
  const [revision, setRevision] = useState(0);
  const [loadedRevision, setLoadedRevision] = useState(-1);
  const [error, setError] = useState('');
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState('');
  const [notice, setNotice] = useState('');
  const [markers, setMarkers] = useState<Record<string, RemoteMarker> | null>(null);
  const [hostOnly, setHostOnly] = useState<HostDataset[]>([]);
  const [hostError, setHostError] = useState('');
  const deleteBusy = useRef(false);
  const [mergeOpen, setMergeOpen] = useState(false);
  const [editOpen, setEditOpen] = useState(false);

  useEffect(() => {
    if (selected !== null) return;
    const controller = new AbortController();
    loadDatasets(controller.signal)
      .then((next) => {
        if (!controller.signal.aborted) {
          setDatasets(next);
          setError('');
          setLoadedRevision(revision);
        }
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) {
          setError(
            reason instanceof Error ? reason.message : 'Cannot load datasets.',
          );
          setLoadedRevision(revision);
        }
      });
    // The GPU host's side comes separately; the local list never waits for or fails on it.
    loadGpuHostDatasets(controller.signal)
      .then((next) => {
        if (controller.signal.aborted) return;
        setMarkers(next.reachable ? next.markers : null);
        setHostOnly(next.host_only);
        setHostError(next.reachable ? '' : next.error ?? 'GPU host unreachable');
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setMarkers(null);
          setHostOnly([]);
          setHostError('');
        }
      });
    return () => controller.abort();
  }, [revision, selected]);

  useEffect(() => {
    if (!selected) return;
    const controller = new AbortController();
    loadDataset(selected, controller.signal)
      .then((next) => {
        if (!controller.signal.aborted) {
          setDetail(next);
          setError('');
        }
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) {
          setError(
            reason instanceof Error
              ? reason.message
              : 'Cannot load dataset details.',
          );
        }
      });
    return () => controller.abort();
  }, [selected]);

  function selectDataset(dataset: DatasetSummary) {
    setMergeOpen(false);
    setEditOpen(false);
    setDeleteError('');
    setNotice('');
    setDetail(null);
    setError('');
    setEpisodeIndex(0);
    setSelected(dataset);
  }

  function backToList() {
    setSelected(null);
    setDetail(null);
    setError('');
    setRevision((value) => value + 1);
  }

  async function handleDelete(dataset: DatasetSummary) {
    if (deleteBusy.current || (selected === null && loadedRevision !== revision)) return;

    const confirmed = window.confirm(
      `Delete "${dataset.name}" (${dataset.backend.toUpperCase()})?\n\n` +
        'The dataset and collection records will be moved to an archive.\n' +
        'Files will be preserved. Restoring them currently requires manual steps.',
    );

    if (!confirmed) return;

    deleteBusy.current = true;
    setDeletingId(dataset.id);
    setDeleteError('');
    setNotice('');

    try {
      const result = await deleteDataset(dataset);

      setDatasets((current) => current.filter((item) => item.id !== result.id));

      if (selected !== null) {
        setSelected(null);
        setDetail(null);
        setMergeOpen(false);
        setEditOpen(false);
      }
      setNotice(
        `"${dataset.name}" was removed. Files preserved at ${result.archive_location}.`,
      );
    } catch (reason: unknown) {
      setDeleteError(
        reason instanceof Error ? reason.message : 'Cannot delete dataset.',
      );
    } finally {
      deleteBusy.current = false;
      setDeletingId(null);
      setRevision((value) => value + 1);
    }
  }

  const loading = loadedRevision !== revision;

  if (selected === null) {
    return (
      <main className="datasets-page">
        <div className="datasets-heading">
          <div>
            <h1>Datasets</h1>
            <p>Browse locally collected demonstrations and metadata.</p>
          </div>
          <button
            type="button"
            className="datasets-button"
            disabled={loading || deletingId !== null}
            onClick={() => setRevision((value) => value + 1)}
          >
            {loading ? 'Loading…' : 'Refresh'}
          </button>
        </div>
        {error && (
          <p className="datasets-error" role="alert">
            {error}
          </p>
        )}
        {deleteError && (
          <p className="datasets-error" role="alert">
            {deleteError}
          </p>
        )}

        {notice && (
          <p className="datasets-notice" role="status">
            {notice}
          </p>
        )}
        <section
          className="datasets-panel"
          aria-label="Dataset list"
          aria-busy={loading}
        >
          <div className="datasets-panel-header">
            <h2>Collected datasets</h2>
            <span className="datasets-status">
              {datasets.length} {datasets.length === 1 ? 'dataset' : 'datasets'}
              {hostOnly.length > 0 && ` · ${hostOnly.length} only on GPU host`}
            </span>
          </div>
          <div className="datasets-table-wrapper">
            <table className="datasets-table">
              <thead>
                <tr>
                  <th scope="col">Dataset</th>
                  <th scope="col">Mode</th>
                  <th scope="col">Episodes</th>
                  <th scope="col">Frames</th>
                  <th scope="col">Metadata</th>
                  <th scope="col">GPU server</th>
                  <th scope="col">Actions</th>
                </tr>
              </thead>
              <tbody>
                {datasets.map((dataset) => (
                  <tr key={dataset.id}>
                    <td>
                      <button
                        type="button"
                        className="datasets-name-button"
                        onClick={() => selectDataset(dataset)}
                        disabled={deletingId !== null}
                        aria-label={`Open ${dataset.name} (${dataset.backend})`}
                      >
                        {dataset.name}
                      </button>
                    </td>
                    <td>
                      <span className={`datasets-mode is-${dataset.backend}`}>
                        {dataset.backend.toUpperCase()}
                      </span>
                    </td>
                    <td>{dataset.episodes ?? '—'}</td>
                    <td>{dataset.total_frames ?? '—'}</td>
                    <td>
                      {dataset.issues.length ? 'Needs attention' : 'Available'}
                    </td>
                    <td>
                      <span className={`datasets-remote-marker is-${markers?.[dataset.id] ?? 'unknown'}`}>
                        {markers ? markerLabels[markers[dataset.id] ?? 'unknown'] : '—'}
                      </span>
                    </td>
                    <td>
                      <button
                        type="button"
                        className="datasets-button datasets-delete-button"
                        disabled={loading || deletingId !== null}
                        onClick={() => void handleDelete(dataset)}
                        aria-label={`Delete ${dataset.name} (${dataset.backend})`}
                      >
                        {deletingId === dataset.id ? 'Deleting…' : 'Delete'}
                      </button>
                    </td>
                  </tr>
                ))}
                {hostOnly.map((dataset) => (
                  <tr key={`host/${dataset.name}`} title={HOST_ONLY_NOTE}>
                    <td>
                      <span className="datasets-name-text">{dataset.name}</span>
                      <span className="datasets-host-tasks">
                        {dataset.tasks === null ? 'Tasks unavailable'
                          : dataset.tasks.length === 0 ? 'No tasks'
                            : `${dataset.tasks.length === 1 ? 'Task' : 'Tasks'}: ${dataset.tasks.join(' · ')}`}
                      </span>
                    </td>
                    <td>
                      <span className="datasets-mode is-host">GPU HOST</span>
                    </td>
                    <td>{dataset.episodes ?? '—'}</td>
                    <td>{dataset.frames ?? '—'}</td>
                    <td>{dataset.error ? 'Needs attention' : 'Manifest'}</td>
                    <td>
                      <span className="datasets-remote-marker is-on_host">
                        {markerLabels.on_host}
                      </span>
                    </td>
                    <td>
                      <button
                        type="button"
                        className="datasets-button datasets-delete-button"
                        disabled
                        title={HOST_ONLY_NOTE}
                        aria-label={`Delete ${dataset.name}: not available, only on the GPU host`}
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {hostError && (
            <p className="datasets-note" role="status">
              GPU host datasets unavailable: {hostError}
            </p>
          )}
          {hostOnly.length > 0 && (
            <p className="datasets-note">{HOST_ONLY_NOTE}</p>
          )}
          {!loading && !error && datasets.length === 0 && hostOnly.length === 0 && (
            <p className="datasets-empty">
              No collected datasets yet. Finish a recording in Collect, then
              return here.
            </p>
          )}
        </section>
        <p className="datasets-note datasets-catalog-note">
          Fake datasets contain metadata only. Metadata availability does not
          establish data quality or training compatibility.
        </p>
      </main>
    );
  }

  if (!detail) {
    return (
      <main className="datasets-page">
        <button
          type="button"
          className="datasets-back-button"
          onClick={backToList}
        >
          ← Back to datasets
        </button>
        <div className="datasets-heading">
          <h1>{selected.name}</h1>
          <span className={`datasets-mode is-${selected.backend}`}>
            {selected.backend.toUpperCase()}
          </span>
        </div>
        {error
          ? <p className="datasets-error" role="alert">{error}</p>
          : <p role="status">Loading episode metadata…</p>}
      </main>
    );
  }

  const dataset = detail.dataset;
  const episode = detail.episodes[episodeIndex];

  return (
    <main className="datasets-page">
      <button
        type="button"
        className="datasets-back-button"
        onClick={backToList}
      >
        ← Dataset list
      </button>
      <div className="datasets-heading">
        <div>
          <h1>{dataset.name}</h1>
          <p>Saved recording metadata and episode instructions</p>
        </div>
        <div className="datasets-heading-actions">
          <span className={`datasets-mode is-${dataset.backend}`}>
            {dataset.backend.toUpperCase()}
          </span>
          <button type="button" className="datasets-button" disabled={deletingId !== null || !!dataset.issues.length || !detail.tasks.length} onClick={() => setEditOpen(true)}>
            Edit
          </button>
          <button type="button" className="datasets-button merge-primary" disabled={deletingId !== null || !!dataset.issues.length || !dataset.episodes} onClick={() => setMergeOpen(true)}>
            ⑂ Merge datasets
          </button>
          <button type="button" className="datasets-button datasets-delete-button" disabled={deletingId !== null} onClick={() => void handleDelete(dataset)}>
            {deletingId === dataset.id ? 'Deleting…' : 'Delete'}
          </button>
        </div>
      </div>
      {editOpen && <DatasetEditDialog key={dataset.id} detail={detail} onClose={() => setEditOpen(false)} onOpenDataset={selectDataset} onOpenJob={onOpenJob} />}
      {mergeOpen && <DatasetMergeDialog key={dataset.id} dataset={dataset} onClose={() => setMergeOpen(false)} onOpenDataset={selectDataset} onOpenJob={onOpenJob} />}
      {deleteError && <p className="datasets-error" role="alert">{deleteError}</p>}
      {error && (
        <p className="datasets-error" role="alert">
          {error}
        </p>
      )}
      {dataset.issues.map((issue) => (
        <p className="datasets-error" role="alert" key={issue}>
          {issue}
        </p>
      ))}
      <dl className="datasets-summary">
        <div>
          <dt>Episodes</dt>
          <dd>{dataset.episodes ?? '—'}</dd>
        </div>
        <div>
          <dt>Total frames</dt>
          <dd>{dataset.total_frames ?? '—'}</dd>
        </div>
        <div>
          <dt>FPS</dt>
          <dd>{dataset.fps ?? '—'}</dd>
        </div>
        <div>
          <dt>Robot</dt>
          <dd>{dataset.robot_type ?? 'Not recorded'}</dd>
        </div>
        <div>
          <dt>Cameras</dt>
          <dd>{dataset.cameras.join(', ') || 'Not recorded'}</dd>
        </div>
      </dl>
      <DatasetRemotePanel
        key={dataset.id}
        dataset={dataset}
        onOpenJob={onOpenJob}
      />
      {!detail && !error && <p role="status">Loading episode metadata…</p>}
      {detail && (
        <div className="datasets-browser">
          <section
            className="datasets-panel datasets-episodes"
            aria-label="Episode list"
          >
            <div className="datasets-panel-header">
              <h2>Episodes</h2>
              <span className="datasets-status">{detail.episodes.length}</span>
            </div>
            <ul className="datasets-episode-list">
              {detail.episodes.map((item, index) => (
                <li key={item.index}>
                  <button
                    type="button"
                    className={`datasets-episode-button ${episodeIndex === index ? 'is-active' : ''}`}
                    aria-pressed={episodeIndex === index}
                    onClick={() => setEpisodeIndex(index)}
                  >
                    <span className="datasets-episode-index">{item.index}</span>
                    <span className="datasets-episode-name">
                      Episode {item.index}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
            {detail.episodes.length === 0 && (
              <p className="datasets-empty datasets-inset">
                No saved episode metadata.
              </p>
            )}
          </section>
          <section
            className="datasets-panel datasets-viewer"
            aria-label="Dataset details"
          >
            <div className="datasets-panel-header">
              <h2>
                {episode ? `Episode ${episode.index}` : 'Dataset details'}
              </h2>
            </div>
            {episode && (
              <DatasetEpisodeVideos
                key={`${dataset.id}/${episode.index}`}
                dataset={dataset}
                index={episode.index}
              />
            )}
            {episode && (
              <DatasetJointChart
                key={`joints/${dataset.id}/${episode.index}`}
                dataset={dataset}
                index={episode.index}
              />
            )}
            <dl className="datasets-details">
              <div>
                <dt>Instruction</dt>
                <dd>{episode?.tasks.join(' · ') || 'Not recorded'}</dd>
              </div>
              <div>
                <dt>Dataset instructions</dt>
                <dd>{detail.tasks.join(' · ') || 'Not recorded'}</dd>
              </div>
              <div>
                <dt>Storage location</dt>
                <dd>{dataset.location}</dd>
              </div>
            </dl>
            <p className="datasets-note">
              Episode numbers follow the saved dataset indices. Research roles
              are not inferred from web recordings.
            </p>
          </section>
        </div>
      )}
    </main>
  );
}

export default DatasetsPage;
