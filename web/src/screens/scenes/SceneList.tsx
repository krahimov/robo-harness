/** The same scenes as a full table, and as a narrow list beside an open scene. */
import { memo, useEffect, useRef, type KeyboardEvent, type ReactNode } from 'react';
import { CornerDownRight } from 'lucide-react';
import { Button, Empty, StatusBadge, StatusGlyph, Table, cx, type Column } from '../../ui';
import { SeedGrid } from '../../ui/charts';
import { dateTime } from '../../ui/format';
import { go, to } from '../../shell/router';
import { AUDIT, checkLabel, NO_ROBOT, outcomeOf, reason, type SceneRow } from './records';

const Checks = ({ row }: { row: SceneRow }) => !row.checks.length ? <span className="muted">—</span> : <span className="sc-checks"><span className="num">{row.passed}<span className="muted">/{row.checks.length}</span></span><SeedGrid size="sm" label="Checks" cells={row.checks.map(check => ({ key: check.id, status: check.status, title: `${checkLabel(check.id)}: ${check.status}` }))} /></span>;
const line = (row: SceneRow) => row.record.error ? <span className={row.status === 'failed' ? 'sc-error' : 'sc-warn'}>{reason(row.record.error)}</span> : row.record.prompt || 'No prompt';

type Props = { rows: SceneRow[]; used: Map<string, number>; empty: ReactNode };
const columns = (used: Map<string, number>): Column<SceneRow>[] => [
  { key: 'name', header: 'Scene', render: row => (
    <div className={cx('sc-name', row.revision > 1 && 'child')}>
      {row.revision > 1 && <CornerDownRight size={13} aria-hidden />}
      <div className="grow"><span className="row"><a className="row-link truncate" href={to('scenes', row.id)}>{row.name}</a>{row.revisions > 1 && <span className="num muted sc-rev">r{row.revision}{row.revision === 1 && ` of ${row.revisions}`}</span>}</span><p className="truncate" title={row.record.error || row.record.prompt}>{line(row)}</p></div>
    </div>) },
  { key: 'outcome', header: 'Outcome', width: 126, render: row => <StatusBadge {...outcomeOf(row)} /> },
  { key: 'checks', header: 'Checks passed', width: 186, render: row => <Checks row={row} /> },
  { key: 'audit', header: 'Physics audit', width: 108, render: row => row.audit ? <span className="row" style={{ gap: 6 }}><StatusGlyph size={13} status={AUDIT[row.audit].status} />{AUDIT[row.audit].label}</span> : <span className="muted">{row.checks.length ? 'Not audited' : '—'}</span> },
  { key: 'model', header: 'Author and robot', width: 138, render: row => <div className="sc-two"><span className={row.record.model ? undefined : 'soft'}>{row.modelLabel}</span><span className="muted">{row.robot === NO_ROBOT ? 'Robot not recorded' : row.robot}</span></div> },
  { key: 'length', header: 'Length', width: 70, align: 'right', num: true, render: row => row.length ? <>{row.length.seconds.toFixed(1)}<span className="unit">s</span></> : <span className="muted">—</span> },
  { key: 'used', header: 'Runs', width: 50, align: 'right', num: true, render: row => used.get(row.id) ?? <span className="muted">0</span> },
  { key: 'created', header: 'Created', width: 84, render: row => { const [day, time] = dateTime(row.createdAt).split(', '); return <div className="sc-two num"><span className="soft">{day}</span><span className="muted">{time}</span></div>; } },
];

export const SceneTable = memo(function SceneTable({ rows, used, empty }: Props) {
  return <Table dense label="Authored scenes" columns={columns(used)} rows={rows} rowKey={row => row.id} onOpen={row => go('scenes', row.id)} empty={empty} />;
});

export const SceneNav = memo(function SceneNav({ rows, selected, empty }: { rows: SceneRow[]; selected?: string; empty: ReactNode }) {
  const root = useRef<HTMLElement>(null);
  useEffect(() => { root.current?.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest' }); }, [selected]);
  const move = (event: KeyboardEvent) => {
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    const items = [...root.current!.querySelectorAll<HTMLElement>('a')];
    const next = items[items.indexOf(document.activeElement as HTMLElement) + (event.key === 'ArrowDown' ? 1 : -1)];
    if (next) { event.preventDefault(); next.focus(); }
  };
  if (!rows.length) return <>{empty}</>;
  return (
    <nav ref={root} className="list" aria-label="Scenes" onKeyDown={move}>
      {rows.map(row => {
        const outcome = outcomeOf(row);
        return (
          <a key={row.id} className={cx('list-item sc-item', row.revision > 1 && 'child')} href={to('scenes', row.id)} aria-current={row.id === selected || undefined}>
            <span className="row between"><strong className="truncate">{row.name}</strong>{row.revisions > 1 && <span className="num muted small">r{row.revision}</span>}</span>
            <span className="row between small"><span className="muted truncate">{row.record.error ? reason(row.record.error) : `${row.modelLabel}, ${dateTime(row.createdAt).split(', ')[0]}`}</span><span className={cx('sc-word', outcome.status)}>{row.checks.length > 0 && <span className="num">{row.passed}/{row.checks.length}</span>}{outcome.label}</span></span>
          </a>);
      })}
    </nav>);
});

export const NoMatch = ({ onClear }: { onClear: () => void }) => <Empty compact title="No scene matches" action={<Button size="sm" onClick={onClear}>Clear the filters</Button>}>Change the search or the filters.</Empty>;
