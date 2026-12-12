/** The conditions on one axis, the seeds in aligned columns, and what differs, shared by the form, the list and the page. */
import { Check, CircleHelp, Minus, X } from 'lucide-react';
import type { CSSProperties } from 'react';
import { Badge, Notice, cx } from '../../ui';
import { IntervalAxis, IntervalBar, Meter } from '../../ui/charts';
import { percent, plural } from '../../ui/format';
import { to } from '../../shell/router';
import { changes, contextName, methodLine, paradigm, whoIs, type Condition, type Setting } from '../../studio/comparisons';

const points = (delta: number) => `${delta > 0 ? '+' : delta < 0 ? '−' : ''}${Math.abs(Math.round(delta * 100))}`;

/** Every condition on one 0 to 100% axis. The thin line is the first condition's rate. */
export function Results({ conditions, withheld }: { conditions: Condition[]; withheld: boolean }) {
  const first = conditions[0];
  return (
    <div className="table-wrap"><table className="table cc-results" aria-label="Passes by condition">
      <thead><tr><th>Condition</th><th className="right">Passed</th><th>{withheld ? 'Attempts recorded' : <><span>Pass rate with 95% interval</span><IntervalAxis /></>}</th><th>Against the first, same seeds</th></tr></thead>
      <tbody>{conditions.map((item, index) => {
        const open = item.planned - item.recorded, live = item.status === 'running' || item.status === 'queued';
        const waiting = live ? item.counts.pending : 0, unresolved = item.unresolved - waiting;
        return (
          <tr key={item.experiment_id}>
            <th scope="row"><span className="cc-name"><i className={cx('key-dot', 'tone-' + whoIs(item.adapter))} /><span>{item.name}</span>{index === 0 && <Badge title="The other conditions are compared with this one">first</Badge>}</span><small>{methodLine(item)}, {contextName(item.demo_ids.length)}</small><small>{paradigm(item.adapter)}</small></th>
            <td className="right cc-passed">{withheld ? <span className="muted small">hidden</span> : <><strong className="num">{item.counts.pass}<span>/{item.resolved}</span></strong><small className="num">{percent(item.success_rate)}</small></>}</td>
            <td className="cc-bar">
              {withheld ? <Meter label={`${item.name}: attempts recorded`} value={item.recorded} max={item.planned} who="run" /> : <IntervalBar rate={item.success_rate} ci={item.confidence_interval} who={whoIs(item.adapter)} reference={index ? first.success_rate : undefined} label={item.name} />}
              <p className="hint">{!withheld && (item.confidence_interval ? <span className="num">{Math.round(item.confidence_interval[0] * 100)} to {Math.round(item.confidence_interval[1] * 100)}%</span> : <span>No resolved attempt yet</span>)}
                {!withheld && unresolved > 0 && <span className="cc-open">{plural(unresolved, 'attempt')} not resolved{!item.counts.error ? '' : item.counts.error === unresolved ? ': judge error' : `, ${item.counts.error} from judge errors`}</span>}
                {!withheld && waiting > 0 && <span>{waiting} waiting for a verdict</span>}
                {(open > 0 || withheld) && <span className={live || !open ? undefined : 'cc-open'}>{live || !open ? `${item.recorded} of ${item.planned} recorded` : `${open} of ${item.planned} never recorded`}</span>}</p>
            </td>
            <td className="cc-pair">{withheld ? <span className="muted small">hidden</span> : !index ? <span className="muted">—</span> : item.paired.delta === null ? <span className="muted small">no seed resolved in both</span> : <>
              <span className="cc-gain"><span><b className="num">{item.paired.gained}</b> gained</span><span><b className="num">{item.paired.lost}</b> lost</span></span>
              <small><span className="num">{points(item.paired.delta)}</span> {Math.abs(Math.round(item.paired.delta * 100)) === 1 ? 'point' : 'points'} over {plural(item.paired.count, 'paired seed')}</small></>}</td>
          </tr>
        );
      })}</tbody>
    </table></div>
  );
}

const WORDS: Record<string, string> = { pass: 'passed', fail: 'failed', unknown: 'the judge could not tell', error: 'the judge returned an error', pending: 'no verdict yet', missing: 'not recorded', hidden: 'verdict hidden until the phase ends' };
const GLYPHS = { pass: Check, fail: X, unknown: CircleHelp, error: CircleHelp } as Record<string, typeof Check>;
const Cell = ({ status }: { status: string }) => { const Icon = GLYPHS[status] ?? Minus; return <Icon size={13} strokeWidth={2.4} aria-hidden />; };

/** One column per start. A cell opens that recording in the workspace. */
export function SeedMatrix({ conditions, seeds, withheld }: { conditions: Condition[]; seeds: number[]; withheld: boolean }) {
  const bySeed = conditions.map(item => new Map(item.attempts.map(attempt => [attempt.seed, attempt])));
  const width = seeds.length <= 6 ? 112 : seeds.length <= 12 ? 62 : seeds.length <= 16 ? 46 : 31;
  const upright = String(seeds[seeds.length - 1]).length * 6.8 < width - 4;
  return (
    <div className="table-wrap cc-scroll" tabIndex={0} role="group" aria-label="Verdict per seed and condition">
      <table className="cc-matrix" style={{ '--w': width + 'px' } as CSSProperties}>
        <thead><tr><th scope="col">Seed</th>{seeds.map(seed => <th key={seed} scope="col" className={cx('num', !upright && 'turned')}><span>{seed}</span></th>)}</tr></thead>
        <tbody>{conditions.map((item, row) => (
          <tr key={item.experiment_id}>
            <th scope="row" title={item.name}><span className="clamp-2">{item.name}</span></th>
            {seeds.map(seed => {
              const attempt = bySeed[row].get(seed), against = row ? bySeed[0].get(seed)?.status : undefined;
              const status = !attempt ? 'missing' : withheld ? 'hidden' : attempt.status;
              const mark = status === 'pass' && against === 'fail' ? 'gained' : status === 'fail' && against === 'pass' ? 'lost' : '';
              const text = `${item.name}, seed ${seed}: ${WORDS[status] ?? status}${mark && `. ${conditions[0].name} ${WORDS[against!]}, so this seed was ${mark}`}`;
              return <td key={seed}>{attempt && !withheld ? <a className={cx('cc-cell', status)} href={to('workspace', item.experiment_id, attempt.episode_id)} aria-label={text} title={text + '. Open the recording'}><Cell status={status} /></a> : <span className={cx('cc-cell', status)} role="img" aria-label={text} title={text}><Cell status={status} /></span>}{row > 0 && <small aria-hidden className={mark}>{mark && (width >= 60 ? mark : mark === 'gained' ? '+' : '−')}</small>}</td>;
            })}
          </tr>
        ))}</tbody>
        {!withheld && <tfoot><tr><th scope="row">Conditions that passed</th>{seeds.map(seed => { const judged = bySeed.filter(cells => ['pass', 'fail'].includes(cells.get(seed)?.status ?? '')); return <td key={seed} className="num">{judged.length ? `${judged.filter(cells => cells.get(seed)!.status === 'pass').length}/${judged.length}` : '—'}</td>; })}</tr></tfoot>}
      </table>
    </div>
  );
}
export const MatrixKey = ({ words, withheld }: { words: boolean; withheld: boolean }) => withheld ? <p className="hint cc-key">Cells fill in when the phase has ended.</p> : <p className="hint cc-key"><span><i className="cc-cell pass"><Cell status="pass" /></i>passed</span><span><i className="cc-cell fail"><Cell status="fail" /></i>failed</span><span><i className="cc-cell unknown"><Cell status="unknown" /></i>not resolved</span><span><i className="cc-cell missing"><Cell status="missing" /></i>not recorded</span><span><b>{words ? 'gained' : '+'}</b>passed where the first condition failed</span><span><b>{words ? 'lost' : '−'}</b>failed where the first condition passed</span></p>;

/** Says whether a difference in passes can be put down to one thing. */
export function ChangeNote({ conditions }: { conditions: Setting[] }) {
  const mixed = conditions.slice(1).map(item => ({ name: item.name, found: changes(conditions[0], item) })).filter(item => item.found.length > 1);
  return mixed.length ? <Notice tone="warn" title="More than one thing changes.">{mixed.length === 1 ? `“${mixed[0].name}” differs` : `${mixed.map(item => `“${item.name}”`).join(' and ')} differ`} from the first condition in {[...new Set(mixed.flatMap(item => item.found))].join(' and ')}. A difference in passes cannot be put down to one of them.</Notice> : null;
}
