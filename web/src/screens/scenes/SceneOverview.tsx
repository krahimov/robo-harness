/** What the whole library says, next to the table: who wrote what, and why some scenes are missing. */
import { useMemo } from 'react';
import { Card } from '../../ui';
import { checkLabel, reason, type Filters, type SceneRow } from './records';

type Tally = { key: string; label: string; count: number };
const tally = (items: { key: string; label: string }[]) => {
  const found = new Map<string, Tally>();
  for (const item of items) { const entry = found.get(item.key) ?? { ...item, count: 0 }; entry.count++; found.set(item.key, entry); }
  return [...found.values()].sort((a, b) => b.count - a.count);
};

const PARTS = [['pass', 'passed'], ['fail', 'check failed'], ['none', 'not generated'], ['open', 'not finished']] as const;
const partOf = (row: SceneRow): (typeof PARTS)[number][0] => row.status === 'failed' ? 'none' : row.status !== 'ready' ? 'open' : row.verdict === 'pass' ? 'pass' : row.verdict === 'fail' ? 'fail' : 'open';

function Breakdown({ rows, onFilter }: { rows: SceneRow[]; onFilter: (patch: Partial<Filters>) => void }) {
  const models = useMemo(() => {
    const groups = new Map<string, { key: string; label: string; total: number; parts: Record<string, number> }>();
    for (const row of rows) { const group = groups.get(row.model) ?? { key: row.model, label: row.modelLabel, total: 0, parts: {} }; group.total++; const part = partOf(row); group.parts[part] = (group.parts[part] ?? 0) + 1; groups.set(row.model, group); }
    return [...groups.values()].sort((a, b) => b.total - a.total);
  }, [rows]);
  const most = Math.max(...models.map(model => model.total));
  return (
    <Card title="Outcome by author" foot="Counts of saved records. The prompts differ between authors, so this is not a benchmark.">
      <ul className="sc-models">{models.map(model => (
        <li key={model.key}>
          <button type="button" onClick={() => onFilter({ model: model.key })} title={`Show the scenes by ${model.label}`}>
            <span className="row between"><strong>{model.label}</strong><span className="num">{model.parts.pass ?? 0}<span className="muted"> of {model.total} passed</span></span></span>
            <span className="sc-bar" style={{ width: Math.max(8, (model.total / most) * 100) + '%' }} role="img" aria-label={PARTS.filter(([id]) => model.parts[id]).map(([id, label]) => `${model.parts[id]} ${label}`).join(', ')}>{PARTS.map(([id, label]) => model.parts[id] ? <i key={id} className={id} style={{ flexGrow: model.parts[id] }} title={`${model.parts[id]} ${label}`} /> : null)}</span>
          </button>
        </li>))}</ul>
      <p className="sc-key">{PARTS.map(([id, label]) => <span key={id}><i className={id} />{label}</span>)}</p>
    </Card>
  );
}

const Reasons = ({ title, sub, items, onPick }: { title: string; sub: string; items: Tally[]; onPick: (item: Tally) => void }) => items.length ? (
  <Card title={title} sub={sub}><ul className="sc-reasons">{items.map(item => <li key={item.key}><button type="button" title="Filter the table to these scenes" onClick={() => onPick(item)}><span className="num">{item.count}</span><span>{item.label}</span></button></li>)}</ul></Card>) : null;

export function SceneOverview({ rows, onFilter }: { rows: SceneRow[]; onFilter: (patch: Partial<Filters>) => void }) {
  const errors = useMemo(() => tally(rows.filter(row => row.record.error).map(row => ({ key: reason(row.record.error!), label: reason(row.record.error!) }))), [rows]);
  const failed = useMemo(() => tally(rows.flatMap(row => row.checks.filter(check => check.status === 'fail').map(check => ({ key: check.id, label: checkLabel(check.id) })))), [rows]);
  const audited = rows.filter(row => row.audit).length;
  const ready = rows.filter(row => row.status === 'ready').length;
  return (
    <aside className="sc-aside" aria-label="Library summary">
      <Breakdown rows={rows} onFilter={onFilter} />
      <Reasons title="Why scenes are missing" sub="Error on the record, first sentence" items={errors} onPick={item => onFilter({ text: `"${item.key}"` })} />
      <Reasons title="Checks that failed" sub={`${audited} of ${ready} ready scenes have a physics audit`} items={failed.slice(0, 7)} onPick={item => onFilter({ text: item.key })} />
    </aside>
  );
}
