/** Every experiment, with what it ran, on which task, and what the first verdicts say. Opens in the workspace. */
import { useDeferredValue, useEffect, useMemo, useRef, useState } from 'react';
import { FlaskConical, Plus, SearchX } from 'lucide-react';
import { Badge, Button, Card, Empty, Loading, Notice, SearchInput, Segmented, Stat, Stats, StatusBadge, Table, cx, type Column } from '../../ui';
import { IntervalBar, SeedGrid } from '../../ui/charts';
import { dateTime, duration, percent, plural } from '../../ui/format';
import { useLoad, type RunRow } from '../../studio/records';
import { useRecords, useStudio } from '../../studio/store';
import { Page } from '../../shell/Page';
import { go, to } from '../../shell/router';
import { compilerName, usesCompiler, whoIs, WITHHELD, type Comparison } from '../../studio/comparisons';
import { entriesOf, OUTCOMES, suiteName, type Entry, type Outcome } from './experiments';
import './experiments.css';

type Membership = 'all' | 'alone' | 'compared';
type Filter = { outcome: Outcome | 'all'; method: string; task: string; membership: Membership; text: string };
const NO_FILTER: Filter = { outcome: 'all', method: '', task: '', membership: 'all', text: '' };
// Opening a run leaves this screen. The filters and the place in the list are here again on the way back.
const kept = { filter: NO_FILTER, scroll: 0 };

export default function ExperimentsScreen() {
  const { experiments } = useRecords();
  const { system } = useStudio();
  const runs = useLoad<RunRow[]>('/runs'), comparisons = useLoad<Comparison[]>('/comparisons');
  const [filter, setFilter] = useState(kept.filter);
  kept.filter = filter;
  const set = (patch: Partial<Filter>) => setFilter(current => ({ ...current, ...patch }));

  // Read again while the experiment lane works, and once more when it has emptied.
  const lane = system?.lanes.find(item => item.id === 'experiments');
  const working = !!lane && lane.running.length + lane.waiting.length > 0, worked = useRef(false);
  const { reload: reloadRuns } = runs, { reload: reloadComparisons } = comparisons, { refresh } = useStudio();
  useEffect(() => {
    const read = () => { if (!document.hidden) { reloadRuns(); reloadComparisons(); void refresh().catch(() => {}); } };
    if (!working) { if (worked.current) read(); worked.current = false; return; }
    worked.current = true; read();
    const timer = setInterval(read, 4000);
    return () => clearInterval(timer);
  }, [working, reloadRuns, reloadComparisons, refresh]);

  const ready = runs.value && (comparisons.value || comparisons.error);
  const entries = useMemo(() => (runs.value ? entriesOf(runs.value, experiments, comparisons.value ?? []) : []), [runs.value, experiments, comparisons.value]);
  const words = useDeferredValue(filter.text).trim().toLowerCase().split(/\s+/);
  // Each control counts what it would show together with the others.
  const passing = (skip: keyof Filter) => entries.filter(entry => (skip === 'outcome' || filter.outcome === 'all' || entry.outcome === filter.outcome) && (skip === 'method' || !filter.method || entry.method === filter.method) && (skip === 'task' || !filter.task || entry.task === filter.task)
    && (skip === 'membership' || filter.membership === 'all' || (filter.membership === 'compared') === !!entry.run.parent) && words.every(word => entry.words.includes(word)));
  const rows = passing('text'), byOutcome = passing('outcome'), byMember = passing('membership');
  const count = (outcome: Outcome, list = entries) => list.filter(entry => entry.outcome === outcome).length;
  const listed = (key: 'method' | 'task') => { const pool = passing(key); return [...new Set(entries.map(entry => entry[key]))].sort().map(name => ({ name, count: pool.filter(entry => entry[key] === name).length })); };
  const filtered = rows.length < entries.length;

  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const scroller = root.current?.closest('.page-scroll');
    if (!scroller || !ready) return;
    scroller.scrollTop = kept.scroll;
    const note = () => { kept.scroll = scroller.scrollTop; };
    scroller.addEventListener('scroll', note, { passive: true });
    return () => scroller.removeEventListener('scroll', note);
  }, [ready]);

  return (
    <Page screen="experiments" sub="One experiment is one method on one task, judged attempt by attempt. Each keeps its own copy of the context, the scene settings and the judge version."
      actions={<Button variant="primary" icon={Plus} onClick={() => go('workspace')}>Set up an experiment</Button>}>
      <div className="stack" ref={root}>
        {runs.error && <Notice tone="fail" title="Could not load the experiments." actions={<Button size="sm" onClick={runs.reload}>Try again</Button>}>{runs.error}</Notice>}
        {comparisons.error && <Notice tone="warn" title="Could not load the comparisons." actions={<Button size="sm" onClick={comparisons.reload}>Try again</Button>}>Conditions are listed under their full run names.</Notice>}
        {!ready && !runs.error && <Loading label="Loading experiments…" />}
        {ready && !entries.length && <Card><Empty icon={FlaskConical} title="No experiments yet" action={<Button onClick={() => go('workspace')}>Open the workspace</Button>}>Run a batch from the workspace. Its set-up, recordings and verdicts are then listed here, whether it works or not.</Empty></Card>}
        {ready && entries.length > 0 && <>
          <Stats label="All experiments">
            <Stat label="Experiments" value={entries.length} sub={`${entries.filter(entry => entry.run.parent).length} are conditions of a comparison`} />
            <Stat label="Recordings" value={entries.reduce((sum, entry) => sum + entry.run.cells.length, 0)} sub="one for each attempt" />
            <Stat label="Completed" value={count('completed')} sub="ran to the end" />
            <Stat label="Failed" value={count('failed')} tone={count('failed') ? 'fail' : undefined} sub="stopped with an error" />
            <Stat label="Stopped early" value={count('stopped')} tone={count('stopped') ? 'warn' : undefined} sub="cancelled or interrupted" />
            {count('active') > 0 && <Stat label="Not finished" value={count('active')} tone="run" sub="running or in the queue" />}
          </Stats>
          <div className="ex-filters">
            <Segmented<Outcome | 'all'> label="State" value={filter.outcome} onChange={outcome => set({ outcome })} items={[{ id: 'all', label: 'Any state', count: byOutcome.length }, ...OUTCOMES.filter(item => item.id !== 'active' || count('active') > 0 || filter.outcome === 'active').map(item => ({ ...item, count: count(item.id, byOutcome), disabled: !count(item.id, byOutcome) && filter.outcome !== item.id }))]} />
            <div className="field"><select aria-label="Method" value={filter.method} onChange={event => set({ method: event.target.value })}><option value="">Every method</option>{listed('method').map(item => <option key={item.name} value={item.name}>{item.name} ({item.count})</option>)}</select></div>
            <div className="field"><select aria-label="Task" value={filter.task} onChange={event => set({ task: event.target.value })}><option value="">Every task</option>{listed('task').map(item => <option key={item.name} value={item.name}>{item.name} ({item.count})</option>)}</select></div>
            <div className="field"><select aria-label="Part of a comparison" value={filter.membership} onChange={event => set({ membership: event.target.value as Membership })}><option value="all">Compared or not</option><option value="compared">Conditions of a comparison ({byMember.filter(entry => entry.run.parent).length})</option><option value="alone">On their own ({byMember.filter(entry => !entry.run.parent).length})</option></select></div>
            <SearchInput label="Search experiments" placeholder="Name, context or id" value={filter.text} onChange={text => set({ text })} />
            <span className="small muted" role="status">{filtered ? `${rows.length} of ${plural(entries.length, 'experiment')}` : ''}</span>
            {filtered && <Button size="sm" variant="ghost" onClick={() => setFilter(NO_FILTER)}>Clear filters</Button>}
          </div>
          <Card flush label="Experiments" className="ex-list">
            <Table label="Experiments" columns={COLUMNS} rows={rows} rowKey={entry => entry.run.id} onOpen={entry => go('workspace', entry.run.id)} initialSort={{ key: 'created', down: true }}
              empty={<Empty compact icon={SearchX} title="No experiment matches these filters" action={<Button size="sm" onClick={() => setFilter(NO_FILTER)}>Clear filters</Button>} />} />
          </Card>
          <p className="hint">A pass is the first verdict of an attempt. Judging it again later adds a verdict and does not change this one. Bars show the pass rate of resolved attempts with its 95% interval. Experiments differ in task, starts and judge, so their rates do not compare unless they belong to one comparison.</p>
        </>}
      </div>
    </Page>
  );
}

/** Passes, one square per attempt, and the interval. Practice attempts and diagnostics never enter a rate. */
function Verdicts({ entry }: { entry: Entry }) {
  const { run, record, score, kind, development, outcome } = entry;
  const reason = run.error && <p className={cx('ex-reason', outcome === 'failed' ? 'fail' : 'warn')} title={run.error}>{run.error}</p>;
  if (entry.withheld) return <span className="muted" title={WITHHELD}>Hidden until the confirm phase of its study ends</span>;
  if (kind === 'diagnostic') return <div className="ex-verdicts"><div className="row wrap"><Badge outline>Recovery diagnostic</Badge>{run.cells.length > 0 && <SeedGrid size="sm" label="Diagnostic episode" cells={run.cells} />}</div><p className="hint clamp-2" title={record!.fault_injection}>{record!.fault_injection}</p><p className="hint">One episode with an injected fault. No final evaluation, so no pass rate.</p>{reason}</div>;
  const planned = record?.episodes ?? run.planned ?? 0, missing = planned - score.cells.length, unresolved = score.cells.length - score.resolved;
  return (
    <div className="ex-verdicts">
      {score.resolved > 0 ? <div className="ex-score">
        <span className="ex-count"><b className="num">{score.passes}<span>/{score.resolved}</span></b>{kind === 'final' && <small title="Both the state checks and the judge passed, with the program frozen">final</small>}</span>
        <span className="ex-rate"><IntervalBar rate={score.resolved ? score.passes / score.resolved : null} ci={score.ci} who={whoIs(run.method ?? '')} /><span className="num small muted">{score.ci ? `${Math.round(score.ci[0] * 100)} to ${Math.round(score.ci[1] * 100)}%` : percent(null)}</span></span>
        {score.cells.length > 0 && <SeedGrid size={score.cells.length > 12 ? 'sm' : 'md'} label={kind === 'final' ? 'Final evaluation' : 'Attempts'} cells={score.cells} />}
      </div> : !reason && <span className="muted">{outcome === 'active' ? 'No verdict yet' : kind === 'final' ? 'No final evaluation' : 'No attempt was judged'}</span>}
      {kind === 'final' && <div className="ex-dev hint"><span>Development, not counted:{development.length ? ` ${plural(development.length, 'recording')}` : ' none recorded'}</span>{development.length > 0 && <SeedGrid size="sm" label="Development recordings" cells={development} />}</div>}
      {record?.outcome === 'budget_exhausted' && <p className="hint">No program passed within the budget, so the final evaluation was not run.</p>}
      {kind !== 'final' && unresolved > 0 && <p className="hint">{plural(unresolved, 'attempt')} without a pass or fail verdict, left out of the rate</p>}
      {missing > 0 && score.resolved > 0 && <p className="hint">{outcome === 'active' ? `${score.cells.length} of ${planned} recorded` : `${missing} of ${planned} never recorded`}</p>}
      {reason}
    </div>
  );
}

const COLUMNS: Column<Entry>[] = [
  { key: 'name', header: 'Experiment', width: '28%', sort: entry => (entry.condition ?? entry.run.name).toLowerCase(), render: entry => <div className="ex-name">
    <a className="row-link" href={to('workspace', entry.run.id)} title={`${entry.run.name}. Open in the workspace`}>{entry.condition ?? entry.run.name}</a>
    {entry.within ? <p>Condition of <a href={to('compare', entry.within.id)}>{entry.within.name}</a></p> : entry.run.parent && <p><a href={to('compare', entry.run.parent.id)}>Condition of a comparison</a></p>}
    <p>{entry.task}, {entry.robot}</p>
  </div> },
  { key: 'method', header: 'Method and context', width: 196, sort: entry => entry.method, render: ({ run, record, method }) => <div className="ex-method">
    <span className="row"><i className={'key-dot tone-' + whoIs(run.method ?? '')} />{method}</span>
    {record && <p>{record.context.length ? plural(record.context.length, 'demonstration') : 'No demonstrations'}{usesCompiler(run.method ?? '') && record.context.length > 0 && `, ${compilerName(record.context_strategy ?? 'uniform')}`}</p>}
    {suiteName(record?.stress_suite) && <p>{suiteName(record?.stress_suite)}</p>}
  </div> },
  { key: 'status', header: 'State', width: 124, sort: entry => entry.run.status, render: entry => <StatusBadge status={entry.run.status} /> },
  { key: 'verdicts', header: 'First verdicts, 0 to 100%', sort: entry => (entry.withheld || entry.kind === 'diagnostic' || !entry.score.resolved ? null : entry.score.passes / entry.score.resolved), render: entry => <Verdicts entry={entry} /> },
  { key: 'created', header: 'Created', width: 178, sort: entry => entry.run.created_at, render: ({ run, outcome }) => <div className="ex-when"><span className="num">{dateTime(run.created_at)}</span>
    <p title={run.seconds_include_queue && run.seconds !== null ? 'This run did not store when it left the queue, so the time counts from when it was asked for.' : undefined}>{run.seconds === null ? (outcome === 'active' ? 'not finished' : 'time not recorded') : <>took <span className="num">{run.seconds < 0.1 ? 'under 0.1 s' : duration(run.seconds)}</span>{run.seconds_include_queue && ' incl. queue'}</>}</p><p><a href={to('runs', 'experiment', run.id)} aria-label={`Evidence trail of ${run.name}`}>Evidence trail</a></p></div> },
];
