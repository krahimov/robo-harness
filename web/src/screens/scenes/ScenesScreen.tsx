/** Every scene that was ever authored, the ones that failed included, with the recording of the one that is open. */
import { useCallback, useDeferredValue, useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import { ArrowDown, ArrowUp, Hammer, X } from 'lucide-react';
import { Button, Empty, IconButton, Loading, Notice, SearchInput, Stat, StatusBadge, Stats, Tabs, cx, type Choice } from '../../ui';
import { plural } from '../../ui/format';
import { useLoad, type RunRow } from '../../studio/records';
import { useStudio } from '../../studio/store';
import { Page } from '../../shell/Page';
import { go, to, useRoute } from '../../shell/router';
import { SceneDetail } from './SceneDetail';
import { NoMatch, SceneNav, SceneTable } from './SceneList';
import { SceneOverview } from './SceneOverview';
import { arrange, isOpen, matches, NO_FILTERS, outcomeOf, toRows, type Filters, type SceneRecord, type SceneRow, type Sort } from './records';
import './scenes.css';

const compact = matchMedia('(max-width: 860px)');
const useCompact = () => useSyncExternalStore(notify => { compact.addEventListener('change', notify); return () => compact.removeEventListener('change', notify); }, () => compact.matches);
const STATUS: [string, string][] = [['ready', 'Ready'], ['failed', 'Not generated'], ['interrupted', 'Interrupted'], ['cancelled', 'Cancelled'], ['running', 'Running'], ['queued', 'Queued'], ['draft', 'Drafts']];
const VERDICTS: [Filters['verdict'], string][] = [['pass', 'Every check passed'], ['fail', 'A check failed'], ['review', 'Needs review'], ['none', 'Not checked']];

export default function ScenesScreen() {
  const { parts: [openId] } = useRoute();
  const narrow = useCompact();
  const { data } = useStudio();
  const scenes = useLoad<SceneRecord[]>('/scenes');
  const history = useLoad<RunRow[] | { runs: RunRow[] }>('/runs');
  const [filters, setFilters] = useState(NO_FILTERS);
  const [sort, setSort] = useState<Sort>('newest');
  const filter = useCallback((patch: Partial<Filters>) => setFilters(current => ({ ...current, ...patch })), []);
  const clear = useCallback(() => setFilters(NO_FILTERS), []);

  const rows = useMemo(() => toRows(scenes.value ?? []), [scenes.value]);
  const applied = useDeferredValue(filters);
  const shown = useMemo(() => arrange(rows.filter(row => matches(row, applied)), sort), [rows, applied, sort]);
  const runs = useMemo(() => (Array.isArray(history.value) ? history.value : history.value?.runs ?? []).filter(run => run.kind === 'teacher-student' && run.parent?.kind === 'scene'), [history.value]);
  const used = useMemo(() => { const counts = new Map<string, number>(); for (const run of runs) counts.set(run.parent!.id, (counts.get(run.parent!.id) ?? 0) + 1); return counts; }, [runs]);

  // A scene that is being written changes on the server. The whole list is large, so it is read again only while one is open.
  const working = rows.some(row => isOpen(row.status));
  const { reload } = scenes;
  useEffect(() => { if (!working) return; const timer = setInterval(() => { if (!document.hidden) reload(); }, 6000); return () => clearInterval(timer); }, [working, reload]);

  const open = rows.find(row => row.id === openId);
  const family = useMemo(() => (open ? rows.filter(row => row.root === open.root).sort((a, b) => a.revision - b.revision) : []), [rows, open]);
  const at = shown.findIndex(row => row.id === openId);
  const step = (by: number) => { const next = shown[at < 0 ? 0 : at + by]; if (next) go('scenes', next.id); };

  const tabs = useMemo<Choice<string>[]>(() => {
    const pool = rows.filter(row => matches(row, applied, 'status'));
    return [{ id: 'all', label: 'All', count: pool.length }, ...STATUS.filter(([id]) => rows.some(row => row.status === id)).map(([id, label]) => ({ id, label, count: pool.filter(row => row.status === id).length }))];
  }, [rows, applied]);
  const options = (key: 'model' | 'robot', label: (row: SceneRow) => string) => {
    const found = new Map<string, { label: string; count: number }>();
    for (const row of rows) { const entry = found.get(row[key]) ?? { label: label(row), count: 0 }; if (matches(row, applied, key)) entry.count++; found.set(row[key], entry); }
    return [...found].sort((a, b) => a[1].label.localeCompare(b[1].label));
  };
  const models = useMemo(() => options('model', row => row.modelLabel), [rows, applied]); // eslint-disable-line react-hooks/exhaustive-deps
  const robots = useMemo(() => options('robot', row => row.robot), [rows, applied]); // eslint-disable-line react-hooks/exhaustive-deps
  const verdicts = useMemo(() => { const pool = rows.filter(row => matches(row, applied, 'verdict')); return VERDICTS.filter(([id]) => rows.some(row => row.verdict === id)).map(([id, label]) => [id, { label, count: pool.filter(row => row.verdict === id).length }] as const); }, [rows, applied]);
  const count = (test: (row: SceneRow) => boolean) => rows.filter(test).length;
  const filtered = filters !== NO_FILTERS && JSON.stringify(filters) !== JSON.stringify(NO_FILTERS);

  const selects = <>
    <select className="input" aria-label="Verification" value={filters.verdict} onChange={event => filter({ verdict: event.target.value as Filters['verdict'] })}><option value="any">Any result</option>{verdicts.map(([id, entry]) => <option key={id} value={id}>{entry.label} ({entry.count})</option>)}</select>
    <select className="input" aria-label="Author" value={filters.model} onChange={event => filter({ model: event.target.value })}><option value="any">Any author</option>{models.map(([id, entry]) => <option key={id} value={id}>{entry.label} ({entry.count})</option>)}</select>
    <select className="input" aria-label="Robot" value={filters.robot} onChange={event => filter({ robot: event.target.value })}><option value="any">Any robot</option>{robots.map(([id, entry]) => <option key={id} value={id}>{entry.label} ({entry.count})</option>)}</select>
    <select className="input" aria-label="Order" value={sort} onChange={event => setSort(event.target.value as Sort)}><option value="newest">Newest first</option><option value="oldest">Oldest first</option><option value="name">By name</option></select>
  </>;
  const search = <SearchInput value={filters.text} onChange={text => filter({ text })} placeholder="Name, prompt, error or check" label="Search scenes" />;
  const none = <NoMatch onClear={clear} />;

  let body;
  if (scenes.error) body = <div className="sc-state"><Notice tone="fail" title="The scenes did not load." actions={<Button size="sm" onClick={scenes.reload}>Try again</Button>}>{scenes.error}</Notice></div>;
  else if (!scenes.value) body = <Loading label="Loading every authored scene…" />;
  else if (!rows.length) body = <Empty icon={Hammer} title="No scenes yet" action={<a className="btn" href={to('build')}>Open the scene builder</a>}>Describe an operation in the scene builder. Every attempt is kept here, also the ones that fail.</Empty>;
  else if (openId) body = (
    <div className="sc-split">
      {!narrow && <div className="sc-nav">
        <div className="sc-nav-head">{search}<div className="sc-selects">{selects}</div><div className="row between small muted"><span aria-live="polite">{shown.length} of {plural(rows.length, 'scene')}</span>{filtered && <Button variant="link" size="sm" onClick={clear}>Clear filters</Button>}</div></div>
        <div className="sc-nav-list"><SceneNav rows={shown} selected={openId} empty={none} /></div>
      </div>}
      <div className="sc-pane" key={openId}>{open ? <SceneDetail row={open} family={family} runs={runs.filter(run => run.parent!.id === open.id)} runsError={history.error} /> : <Empty title="This scene is not in the library" action={<a className="btn" href={to('scenes')}>Show every scene</a>}>No record has the id in the address.</Empty>}</div>
    </div>);
  else body = (
    <div className="sc-overview">
      <Stats label="Scene counts">
        <Stat label="Scenes" value={rows.length} sub={`from ${plural(new Set(rows.map(row => row.root)).size, 'separate start')}`} />
        <Stat label="Every check passed" value={count(row => row.verdict === 'pass')} tone="pass" sub="recorded and verified" />
        <Stat label="A check failed" value={count(row => row.verdict === 'fail')} tone="fail" sub="recorded, not verified" />
        <Stat label="Not generated" value={count(row => row.status === 'failed')} tone="fail" sub="the model did not finish" />
        <Stat label="Interrupted or draft" value={count(row => ['interrupted', 'cancelled', 'draft'].includes(row.status))} tone="warn" sub="brief saved, no recording" />
        <Stat label="Taught a student" value={used.size} sub={`in ${plural(runs.length, 'run')}`} />
      </Stats>
      <div className="sc-filters"><Tabs label="Status" items={tabs} value={filters.status} onChange={status => filter({ status })} /><div className="sc-controls">{search}{selects}</div></div>
      <div className="sc-columns">
        <section className={cx('card sc-table', narrow && 'plain')} aria-label="Scenes">
          {narrow ? <SceneNav rows={shown} empty={none} /> : <SceneTable rows={shown} used={used} empty={none} />}
          <footer className="card-foot"><span aria-live="polite" className="grow">{filtered ? `${shown.length} of ${plural(rows.length, 'scene')}` : plural(rows.length, 'scene')}</span>{filtered && <Button variant="link" size="sm" onClick={clear}>Clear filters</Button>}</footer>
        </section>
        <SceneOverview rows={rows} onFilter={patch => setFilters({ ...NO_FILTERS, ...patch })} />
      </div>
    </div>);

  return (
    <Page screen="scenes" fill title={openId ? open?.name ?? 'Scene' : undefined} badge={open && <StatusBadge {...outcomeOf(open)} />}
      actions={openId ? <>
        <IconButton icon={ArrowUp} label="Previous scene in the list" disabled={at <= 0} onClick={() => step(-1)} />
        <IconButton icon={ArrowDown} label="Next scene in the list" disabled={at < 0 || at >= shown.length - 1} onClick={() => step(1)} />
        <Button icon={X} onClick={() => go('scenes')}>Close</Button>
        {open && <a className="btn primary" href={to('build', open.id)}><Hammer size={15} />Open in builder</a>}
      </> : data && <a className="btn" href={to('build')}><Hammer size={15} />New scene</a>}>
      {body}
    </Page>
  );
}
