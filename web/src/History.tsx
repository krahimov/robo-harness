import { useEffect, useState } from 'react';
import { ArrowRight, FlaskConical, Plus, RefreshCw, Search } from 'lucide-react';
import { Badge, Card, Empty, ErrorMessage, PageActions, Source, Stats, Switch } from './Studio';
import { api, type Experiment } from './types';

type Attempt = {
  id: string;
  index: number;
  seed: number | null;
  phase?: string;
  artifact_id: string;
  evaluation_id: string | null;
  status: string;
};
type HistoryRow = Pick<
  Experiment,
  | 'id'
  | 'name'
  | 'status'
  | 'created_at'
  | 'error'
  | 'adapter'
  | 'episodes'
  | 'completed'
  | 'fault_injection'
  | 'holdout_completed'
  | 'holdout_passes'
> & {
  judge_version: number | null;
  context_count: number;
  attempts: Attempt[];
};
const active = (r: HistoryRow) => ['queued', 'running'].includes(r.status);
const issue = (r: HistoryRow) =>
  !['completed', 'queued', 'running'].includes(r.status) || r.attempts.some((a) => a.status !== 'pass');

export default function History({
  openRun,
  workspace,
}: {
  openRun: (id: string, episodeId?: string) => void;
  workspace: () => void;
}) {
  const [rows, setRows] = useState<HistoryRow[]>();
  const [error, setError] = useState('');
  const [revision, refresh] = useState(0);
  const [term, setTerm] = useState('');
  const [filter, setFilter] = useState<'all' | 'issues' | 'active'>('all');
  useEffect(() => {
    const controller = new AbortController();
    let timer: number | undefined;
    async function load() {
      try {
        const next = await api<HistoryRow[]>('/experiments', undefined, controller.signal);
        if (controller.signal.aborted) return;
        setError('');
        setRows(next);
        if (next.some(active)) timer = window.setTimeout(load, 2500);
      } catch (e) {
        if (!controller.signal.aborted) setError((e as Error).message);
      }
    }
    load();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [revision]);
  const attempts = rows?.flatMap((r) => r.attempts) ?? [];
  const passes = attempts.filter((a) => a.status === 'pass').length;
  const failed = attempts.filter((a) => a.status === 'fail').length;
  const needle = term.trim().toLowerCase();
  const matching = rows?.filter(
    (r) =>
      (filter === 'all' || (filter === 'active' ? active(r) : issue(r))) &&
      [
        r.id,
        r.adapter,
        r.name,
        r.status,
        ...r.attempts.flatMap((a) => [a.id, a.artifact_id, a.seed, a.evaluation_id]),
      ].some((v) => v != null && String(v).toLowerCase().includes(needle)),
  );
  return (
    <>
      <PageActions>
        <button className="button" onClick={() => refresh((i) => i + 1)}>
          <RefreshCw size={14} />
          Refresh
        </button>
        <button className="button primary" onClick={workspace}>
          <Plus size={15} />
          New experiment
        </button>
      </PageActions>
      {error && <ErrorMessage message={error} />}
      {!rows && !error && <div className="loading">Opening run history…</div>}
      {rows && (
        <>
          <Stats
            items={[
              ['Experiments', rows.length, rows.filter(active).length + ' active'],
              ['Recorded attempts', attempts.length, 'All phases'],
              ['Passed', <span className="success">{passes}</span>, 'Original judgments'],
              ['Failed', <span className="failure">{failed}</span>, 'Original judgments'],
              ['Unresolved', attempts.length - passes - failed, 'Unknown, pending or error'],
            ]}
          />
          <Card
            title={
              <>
                <FlaskConical size={16} />
                Run history
              </>
            }
            className="history"
            actions={
              <div className="row">
                <label className="find">
                  <Search size={14} />
                  <input
                    type="search"
                    placeholder="Find a run, seed or ID"
                    value={term}
                    onChange={(e) => setTerm(e.target.value)}
                    aria-label="Find a run, seed or ID"
                  />
                </label>
                <Switch
                  label="Filter experiments"
                  value={filter}
                  onChange={setFilter}
                  options={[
                    ['all', 'All'],
                    ['issues', 'Needs attention'],
                    ['active', 'Active'],
                  ]}
                />
              </div>
            }
          >
            {matching?.length ? (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Experiment</th>
                      <th>Adapter</th>
                      <th>Context</th>
                      <th>State</th>
                      <th>Attempts</th>
                      <th>Original outcomes</th>
                      <th>Created</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {matching.map((r) => (
                      <tr key={r.id}>
                        <td>
                          <button className="table-link" onClick={() => openRun(r.id)}>
                            {r.name}
                          </button>
                          <div className="run-id">
                            <Source href="experiments" id={r.id} label="Run" />
                            {r.judge_version != null && <small>Judge v{r.judge_version}</small>}
                          </div>
                          {r.error && <small className="failure">{r.error}</small>}
                        </td>
                        <td>
                          <code>{r.adapter}</code>
                        </td>
                        <td className="numeric">
                          {r.context_count} {r.context_count === 1 ? 'demo' : 'demos'}
                        </td>
                        <td>
                          <Badge value={r.status} />
                        </td>
                        <td className="numeric">
                          {r.fault_injection
                            ? 'Diagnostic'
                            : r.adapter === 'astra'
                              ? `${r.holdout_passes ?? 0}/${r.holdout_completed ?? 0} final passes`
                              : `${r.completed} / ${r.episodes}`}
                        </td>
                        <td>
                          <div className="attempt-map">
                            {r.attempts.map((a) => {
                              const title = [
                                a.phase,
                                'Attempt ' + a.index,
                                a.seed == null ? null : 'Seed ' + a.seed,
                                a.status,
                              ]
                                .filter(Boolean)
                                .join(' · ');
                              return (
                                <button
                                  key={a.id}
                                  className={a.status}
                                  title={title}
                                  aria-label={title}
                                  onClick={() => openRun(r.id, a.id)}
                                >
                                  {a.status === 'pass' ? '✓' : a.status === 'fail' ? '×' : '?'}
                                </button>
                              );
                            })}
                            {!r.attempts.length && <small>No recordings</small>}
                          </div>
                        </td>
                        <td>
                          <time>
                            {new Date(r.created_at).toLocaleString(undefined, {
                              month: 'short',
                              day: 'numeric',
                              hour: '2-digit',
                              minute: '2-digit',
                            })}
                          </time>
                        </td>
                        <td>
                          <button className="icon-button" aria-label={'Open ' + r.name} onClick={() => openRun(r.id)}>
                            <ArrowRight size={16} />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <Empty>
                {rows.length ? 'No runs match these filters.' : 'Open Workspace to configure your first experiment.'}
              </Empty>
            )}
            <div className="recording-meta">
              <span>Choose an outcome to replay its attempt. Rejudging preserves the original verdict.</span>
              <div className="row">
                <span className="success">✓ Pass</span>
                <span className="failure">× Fail</span>
                <span>? Unresolved</span>
              </div>
            </div>
          </Card>
        </>
      )}
    </>
  );
}
