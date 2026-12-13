/** Every run the studio has made, with the ones that failed listed next to the ones that did not. */
import { memo, useCallback, useDeferredValue, useEffect, useMemo, useRef, type RefObject } from 'react';
import { History as HistoryIcon, SearchX, X } from 'lucide-react';
import { Badge, Button, Card, Empty, Loading, Notice, SearchInput, Segmented, Stat, Stats, Table, Tabs, cx, type Column } from '../../ui';
import { IntervalBar, SeedGrid, type Who } from '../../ui/charts';
import { adapterName, dateTime, plural, shortId } from '../../ui/format';
import { Page } from '../../shell/Page';
import { go, to } from '../../shell/router';
import type { RunKind, RunRow } from '../../studio/records';
import { KINDS, OUTCOMES, dayName, dayOf, firstLines, kindName, methodName, outcomeLabel, outcomeOf, outcomeTone, range, took, verdictName, weekday, type Outcome } from '../../studio/runs';

export type Filter = { kind: RunKind | 'all'; outcome: Outcome | 'all'; day: string | null; text: string };
export const NO_FILTER: Filter = { kind: 'all', outcome: 'all', day: null, text: '' };

type Entry = { run: RunRow; outcome: Outcome; day: string; words: string };
const actor = (method: string | null): Who => (method === 'replay' ? 'replay' : 'neutral');

export function History({ runs, filter, onFilter, place }: { runs: { value?: RunRow[]; error?: string; reload: () => void }; filter: Filter; onFilter: (next: Filter) => void; place: RefObject<number> }) {
  const root = useRef<HTMLDivElement>(null);
  const text = useDeferredValue(filter.text.trim().toLowerCase());
  const entries = useMemo<Entry[]>(() => (runs.value ?? []).map(run => ({
    run, outcome: outcomeOf(run), day: dayOf(run.created_at),
    words: [run.name, run.id, kindName(run.kind), methodName(run), outcomeLabel(run), run.note, run.error, ...(run.arms ?? []).map(arm => arm.name)].join(' ').toLowerCase(),
  })), [runs.value]);
  const names = useMemo(() => new Map(entries.map(({ run }) => [run.id, run.name])), [entries]);

  // Each filter counts what it would show together with the other filters.
  const inText = useMemo(() => entries.filter(entry => (filter.kind === 'all' || entry.run.kind === filter.kind) && text.split(/\s+/).every(word => entry.words.includes(word))), [entries, filter.kind, text]);
  const inDay = useMemo(() => inText.filter(entry => !filter.day || entry.day === filter.day), [inText, filter.day]);
  const shown = useMemo(() => inDay.filter(entry => filter.outcome === 'all' || entry.outcome === filter.outcome), [inDay, filter.outcome]);
  const rows = useMemo(() => shown.map(entry => entry.run), [shown]);
  const lit = useMemo(() => new Set(inText.filter(entry => filter.outcome === 'all' || entry.outcome === filter.outcome).map(entry => entry.run.id)), [inText, filter.outcome]);
  const columns = useMemo(() => columnsFor(names), [names]);
  const set = useCallback((patch: Partial<Filter>) => onFilter({ ...filter, ...patch }), [filter, onFilter]);

  // Typing redraws the search field at once and the list when the browser has time.
  const table = useMemo(() => <Table label="Runs" columns={columns} rows={rows} rowKey={run => run.id} onOpen={run => go('runs', run.kind, run.id)} initialSort={{ key: 'started', down: true }}
    empty={<Empty compact icon={SearchX} title="No run matches these filters" action={<Button size="sm" onClick={() => onFilter(NO_FILTER)}>Clear filters</Button>} />} />, [columns, rows, onFilter]);

  const latest = useRef(filter);
  latest.current = filter;
  const days = useMemo(() => <Days entries={entries} lit={lit} day={filter.day} onDay={day => onFilter({ ...latest.current, day })} />, [entries, lit, filter.day, onFilter]);

  // Come back to the same place in the list after looking at a run.
  const loaded = entries.length > 0;
  useEffect(() => {
    const scroller = root.current?.closest('.page-scroll');
    if (!scroller || !loaded) return;
    scroller.scrollTop = place.current;
    const note = () => { place.current = scroller.scrollTop; };
    scroller.addEventListener('scroll', note, { passive: true });
    return () => scroller.removeEventListener('scroll', note);
  }, [loaded, place]);

  const count = (outcome: Outcome, list = entries) => list.filter(entry => entry.outcome === outcome).length;
  const stamped = entries.filter(entry => entry.run.runtime?.revision).length;
  const kinds = KINDS.map(kind => ({ ...kind, total: entries.filter(entry => entry.run.kind === kind.id).length })).filter(kind => kind.total || kind.id !== 'study');
  const filtered = filter.kind !== 'all' || filter.outcome !== 'all' || !!filter.day || !!text;

  return (
    <Page screen="runs" sub="Every run this studio has made, newest first. Open one to see the records and files its numbers rest on.">
      <div className="stack" ref={root}>
        {runs.error && <Notice tone="fail" title="The run history could not be read." actions={<Button size="sm" onClick={runs.reload}>Try again</Button>}>{runs.error}</Notice>}
        {!runs.value && !runs.error && <Loading label="Reading every stored run…" />}
        {runs.value && !loaded && <Empty icon={HistoryIcon} title="No runs yet">Run an experiment in the <a href={to('workspace')}>Workspace</a>, or build a scene in the <a href={to('build')}>Scene builder</a>. Every run is listed here, whether it works or not.</Empty>}
        {loaded && <>
          <Stats label="All runs">
            <Stat label="Runs" value={entries.length} sub={`${kinds.find(kind => kind.id === 'scene')!.total} of them scene builds`} />
            <Stat label="Completed" value={count('completed')} sub="scenes passed their checks" />
            <Stat label="Checks failed" value={count('checks')} tone={count('checks') ? 'fail' : undefined} sub="scene built, recording rejected" />
            <Stat label="Failed" value={count('failed')} tone={count('failed') ? 'fail' : undefined} sub="stopped with an error" />
            <Stat label="Stopped early" value={count('stopped')} tone={count('stopped') ? 'warn' : undefined} sub="interrupted or cancelled" />
            {count('active') > 0 && <Stat label="Not finished" value={count('active')} tone="run" sub="running or waiting" />}
            <Stat label="Code revision known" value={stamped} unit={`of ${entries.length}`} sub={stamped < entries.length ? 'older runs did not record it' : 'every run recorded it'} />
          </Stats>
          <Card title="Runs by day" sub="One mark per run, in the order they were created. Choose a day to list only its runs." tools={filter.day ? <Button size="sm" icon={X} onClick={() => set({ day: null })}>Show all days</Button> : undefined}>
            {days}
            <p className="rh-key">{OUTCOMES.filter(item => count(item.id) > 0).map(item => <span key={item.id}><Mark outcome={item.id} />{item.label}</span>)}<span className="muted">Completed means the run reached its end. Its pass rate is in the list.</span></p>
          </Card>
          <section className="stack" aria-label="Runs">
            <Tabs label="Kind of run" items={[{ id: 'all', label: 'All', count: entries.length }, ...kinds.map(kind => ({ id: kind.id, label: kind.many, count: kind.total }))]} value={filter.kind} onChange={kind => set({ kind })} />
            <div className="rh-filters">
              <Segmented label="Outcome" value={filter.outcome} onChange={outcome => set({ outcome })} items={[{ id: 'all', label: 'Any outcome', count: inDay.length }, ...OUTCOMES.filter(item => item.id !== 'active' || count('active') > 0 || filter.outcome === 'active').map(item => ({ id: item.id, label: item.label, count: count(item.id, inDay), disabled: !count(item.id, inDay) && filter.outcome !== item.id }))]} />
              <SearchInput label="Search runs" placeholder="Name, model, reason or id" value={filter.text} onChange={value => set({ text: value })} />
              <span className="small muted" role="status">{filtered ? `${rows.length} of ${plural(entries.length, 'run')}${filter.day ? `, ${dayName(filter.day)}` : ''}` : plural(entries.length, 'run')}</span>
              {filtered && <Button size="sm" variant="ghost" onClick={() => onFilter(NO_FILTER)}>Clear filters</Button>}
            </div>
            <div className="card rh-runs">
              {table}
            </div>
          </section>
        </>}
      </div>
    </Page>
  );
}

const Mark = ({ outcome, dim, title }: { outcome: Outcome; dim?: boolean; title?: string }) => <i className={cx('rh-mark', outcome, dim && 'dim')} title={title} aria-hidden />;

function Days({ entries, lit, day: chosen, onDay }: { entries: Entry[]; lit: Set<string>; day: string | null; onDay: (day: string | null) => void }) {
  const days = useMemo(() => {
    const grouped = new Map<string, Entry[]>();
    for (const entry of [...entries].sort((a, b) => (a.run.created_at < b.run.created_at ? -1 : 1))) grouped.set(entry.day, [...(grouped.get(entry.day) ?? []), entry]);
    return [...grouped].sort(([a], [b]) => (a < b ? 1 : -1));
  }, [entries]);
  return (
    <ul className="rh-days">{days.map(([day, list]) => {
      const parts = OUTCOMES.map(item => ({ label: item.label.toLowerCase(), count: list.filter(entry => entry.outcome === item.id).length })).filter(part => part.count);
      return (
        <li key={day}>
          <button type="button" aria-pressed={chosen === day} aria-label={`${dayName(day)}: ${plural(list.length, 'run')}. ${parts.map(part => `${part.count} ${part.label}`).join(', ')}`} onClick={() => onDay(chosen === day ? null : day)}>
            <span className="rh-day"><strong>{dayName(day)}</strong><span className="muted">{weekday(day)}</span></span>
            <span className="num rh-total">{list.length}</span>
            <span className="rh-marks">{list.map(entry => <Mark key={entry.run.id} outcome={entry.outcome} dim={!lit.has(entry.run.id)} title={`${entry.run.name}: ${outcomeLabel(entry.run).toLowerCase()}`} />)}</span>
          </button>
        </li>
      );
    })}</ul>
  );
}

/** Memoised: the list is drawn again for every filter change, its rows are not. */
const Result = memo(function Result({ run }: { run: RunRow }) {
  // A run that was blocked stores why in its message, not as an error.
  const why = run.error ?? (run.status === 'blocked' ? run.note : null);
  const reason = why && <p className={cx('rh-reason', outcomeOf(run) === 'failed' ? 'fail' : 'warn')} title={why}>{firstLines(why)}</p>;
  if (run.withheld) return <span className="muted" title={run.note ?? undefined}>Hidden until the confirm phase of its study ends</span>;
  if (run.kind === 'comparison' || run.kind === 'study') return <>{reason}{run.kind === 'study' && (run.verdict || run.note) && <p className="soft">{run.verdict ?? run.note}</p>}<ul className="rh-arms">{run.arms?.map(arm => <li key={arm.experiment_id}><span className="truncate" title={arm.name}>{arm.name}</span><span className="num">{arm.passes} of {arm.resolved}</span><IntervalBar rate={arm.resolved ? arm.passes / arm.resolved : null} ci={arm.ci95} who={actor(arm.method)} label={arm.name} /></li>)}</ul></>;
  if (run.kind === 'scene') {
    const checks = run.checks ?? [];
    const passed = checks.filter(check => check.status === 'pass').length;
    return <>{reason}{checks.length > 0 && <div className="rh-score"><span><b className="num">{passed} of {checks.length}</b> checks passed</span><SeedGrid size="sm" label="Checks" cells={checks.map((check, index) => ({ key: String(index), status: check.status, title: `${check.label}: ${check.status}` }))} /></div>}{!reason && !checks.length && <span className="muted">No checks recorded</span>}</>;
  }
  // Recordings made while a program was being developed are practice, not results.
  const results = run.cells.some(cell => cell.phase) ? run.cells.filter(cell => cell.phase === 'holdout') : run.cells;
  const judged = run.resolved !== null && run.passes !== null;
  const open = judged && run.planned !== null && run.planned > run.resolved! ? run.planned - run.resolved! : 0;
  return <>
    {judged && <div className="rh-score">
      <span><b className="num">{run.passes} of {run.resolved}</b> {run.kind === 'teacher-student' ? 'held-out starts passed, best student' : results.length < run.cells.length ? 'final evaluations passed' : 'resolved attempts passed'}{open > 0 && <span className="muted">, {open} not resolved</span>}</span>
      {results.length > 0 && <SeedGrid size="sm" label="Attempts" cells={results} />}
      {run.ci95 && <span className="rh-ci"><IntervalBar rate={run.resolved ? run.passes! / run.resolved : null} ci={run.ci95} who={run.kind === 'teacher-student' ? 'student' : actor(run.method)} /><span className="num small muted">{range(run.ci95)}</span></span>}
    </div>}
    {run.verdict && <p className="small soft">{verdictName(run.verdict)}</p>}
    {reason}
    {!judged && !reason && <span className="muted">{outcomeOf(run) === 'active' ? 'No result yet' : 'No result recorded'}</span>}
  </>;
});

const PARENT: Record<string, string> = { comparison: 'Condition of', scene: 'From scene', study: 'Phase of' };
const columnsFor = (names: Map<string, string>): Column<RunRow>[] => [
  { key: 'name', header: 'Run', width: '28%', sort: run => run.name.toLowerCase(), render: run => <div className="rh-name">
    <a className="row-link" href={to('runs', run.kind, run.id)}>{run.name}</a>
    <p>{kindName(run.kind)}{run.kind === 'comparison' && run.arms?.length ? `, ${run.arms?.map(arm => adapterName(arm.method)).filter((name, index, all) => all.indexOf(name) === index).join(' and ')}` : methodName(run) && `, ${methodName(run)}`}</p>
    {run.parent && <p>{run.kind === 'scene' ? 'Revision of' : PARENT[run.parent.kind] ?? 'Part of'} <a href={to('runs', run.parent.kind, run.parent.id)}>{names.get(run.parent.id) ?? shortId(run.parent.id)}</a></p>}
  </div> },
  { key: 'outcome', header: 'Outcome', width: 130, sort: run => outcomeLabel(run), render: run => <Badge tone={outcomeTone(run)} dot>{outcomeLabel(run)}</Badge> },
  { key: 'result', header: 'Result or reason', render: run => <div className="rh-result"><Result run={run} /></div> },
  { key: 'started', header: 'Created', width: 142, num: true, sort: run => run.created_at, render: run => dateTime(run.created_at) },
  { key: 'took', header: 'Took', width: 112, sort: run => run.seconds, render: run => run.seconds === null ? <span className="muted small">{took(run)}</span> : <div className="rh-took"><span className="num">{took(run)}</span>{run.seconds_include_queue && <p title="This run did not store when it left the queue, so the time counts from when it was asked for.">incl. queue</p>}</div> },
  { key: 'code', header: 'Code', width: 106, sort: run => run.runtime?.revision, render: run => run.runtime?.revision ? <div className="rh-took"><span className="num" title={run.runtime.revision}>{shortId(run.runtime.revision)}</span>{run.runtime.dirty && <p>local edits</p>}</div> : <span className="muted small">not recorded</span> },
];
