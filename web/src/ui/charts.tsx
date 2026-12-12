/** Small evidence charts. Each one states its counts in text as well, so colour is never the only signal. */
import { useId, useMemo, useRef, useState, type CSSProperties, type PointerEvent } from 'react';
import { cx } from './index';

export type Who = 'teacher' | 'replay' | 'one-demo' | 'student' | 'pass' | 'fail' | 'warn' | 'run' | 'neutral';
export type SeedCell = { key: string; status: string; seed?: number | null; title?: string };

/** One square per attempt: filled = passed, outlined = failed, hatched = not judged. */
export function SeedGrid({ cells, size = 'md', onSelect, selected, label }: { cells: SeedCell[]; size?: 'sm' | 'md' | 'lg'; onSelect?: (cell: SeedCell) => void; selected?: string | null; label: string }) {
  const passed = cells.filter(cell => cell.status === 'pass').length;
  const describe = (cell: SeedCell) => cell.title ?? `${cell.seed === undefined || cell.seed === null ? `Attempt ${cell.key}` : `Seed ${cell.seed}`}: ${cell.status}`;
  return (
    <div className={cx('seeds', size !== 'md' && size)} role={onSelect ? 'group' : 'img'} aria-label={`${label}: ${passed} of ${cells.length} passed`}>
      {cells.map((cell, index) => onSelect
        ? <button key={cell.key} type="button" className={cx('seed', cell.status)} title={describe(cell)} aria-label={describe(cell)} aria-pressed={selected === cell.key} onClick={event => { event.stopPropagation(); onSelect(cell); }}>{size === 'lg' ? index + 1 : null}</button>
        : <span key={cell.key} className={cx('seed', cell.status)} title={describe(cell)}>{size === 'lg' ? index + 1 : null}</span>)}
    </div>
  );
}

/** A pass rate with its 95% interval on a fixed 0–100% scale, so bars in one column can be compared. */
export function IntervalBar({ rate, ci, who = 'neutral', reference, label }: { rate: number | null | undefined; ci: readonly number[] | null | undefined; who?: Who; reference?: number | null; label?: string }) {
  const known = rate !== null && rate !== undefined;
  const text = known ? `${label ? label + ': ' : ''}${Math.round(rate * 100)}%${ci ? `, 95% interval ${Math.round(ci[0] * 100)} to ${Math.round(ci[1] * 100)}%` : ''}` : `${label ?? 'Pass rate'}: no resolved attempts`;
  return <div className={cx('interval', 'tone-' + who)} role="img" aria-label={text} title={text}>{reference !== null && reference !== undefined && <span className="ref" style={{ left: reference * 100 + '%' }} />}{ci && <span className="range" style={{ left: ci[0] * 100 + '%', width: Math.max(0.6, (ci[1] - ci[0]) * 100) + '%' }} />}{known && <span className="point" style={{ left: rate * 100 + '%' }} />}</div>;
}
export const IntervalAxis = () => <div className="interval-axis" aria-hidden><span>0</span><span>25</span><span>50</span><span>75</span><span>100%</span></div>;

export function Meter({ value, max = 1, who = 'neutral', label }: { value: number; max?: number; who?: Who; label: string }) {
  const share = max > 0 ? Math.min(1, Math.max(0, value / max)) : 0;
  return <div className={cx('meter', 'tone-' + who)} role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={max} aria-valuenow={value}><i style={{ width: share * 100 + '%' }} /></div>;
}

export function Sparkline({ values, height = 26, who = 'neutral', label }: { values: number[]; height?: number; who?: Who; label: string }) {
  if (values.length < 2) return null;
  const low = Math.min(...values), span = Math.max(...values) - low || 1;
  const points = values.map((value, index) => `${(index / (values.length - 1)) * 100},${height - 2 - ((value - low) / span) * (height - 4)}`).join(' ');
  return <svg className={cx('spark', 'tone-' + who)} viewBox={`0 0 100 ${height}`} height={height} preserveAspectRatio="none" role="img" aria-label={label}><polyline points={points} fill="none" stroke="var(--tone)" strokeWidth={1.5} vectorEffect="non-scaling-stroke" strokeLinejoin="round" /></svg>;
}

export type Series = { name: string; values: (number | null)[]; color: string };
export type ChartMark = { t: number; color: string; title: string };

const nice = (value: number) => (Math.abs(value) >= 100 ? value.toFixed(0) : Math.abs(value) >= 10 ? value.toFixed(1) : value.toFixed(2));

/**
 * Recorded values over time, sharing the transport's playhead. Click or drag to move through the recording.
 * Values under the pointer are read out per series.
 */
export function TimeChart({ times, series, unit, playhead, onSeek, marks = [], height = 120, label, zero }: { times: number[]; series: Series[]; unit: string; playhead?: number; onSeek?: (index: number) => void; marks?: ChartMark[]; height?: number; label: string; zero?: boolean }) {
  const clip = useId();
  const root = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const end = times[times.length - 1] || 1;
  const { low, high, paths } = useMemo(() => {
    const known = series.flatMap(line => line.values.filter((value): value is number => value !== null && Number.isFinite(value)));
    let low = known.length ? Math.min(...known) : 0, high = known.length ? Math.max(...known) : 1;
    if (zero) { low = Math.min(0, low); high = Math.max(0, high); }
    const pad = (high - low) * 0.08 || Math.max(Math.abs(high) * 0.08, 0.01);
    low = zero && low === 0 ? 0 : low - pad; high += pad;
    const paths = series.map(line => {
      let pen = false;
      return line.values.map((value, index) => {
        if (value === null || !Number.isFinite(value)) { pen = false; return ''; }
        const command = `${pen ? 'L' : 'M'}${((times[index] / end) * 1000).toFixed(1)} ${(100 - ((value - low) / (high - low)) * 100).toFixed(2)}`;
        pen = true;
        return command;
      }).join('');
    });
    return { low, high, paths };
  }, [times, series, end, zero]);
  const indexAt = (event: PointerEvent) => {
    const box = root.current!.getBoundingClientRect();
    const t = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width)) * end;
    let a = 0, b = times.length - 1;
    while (b - a > 1) { const middle = (a + b) >> 1; if (times[middle] <= t) a = middle; else b = middle; }
    return t - times[a] < times[b] - t ? a : b;
  };
  const shown = hover ?? playhead ?? null;
  const x = (index: number) => (times[index] / end) * 100 + '%';
  return (
    <figure className="tchart">
      <figcaption>{series.map(line => <span key={line.name}><i style={{ background: line.color }} />{line.name}<b className="num">{shown === null || line.values[shown] === null || line.values[shown] === undefined ? '—' : nice(line.values[shown]!)}<span className="unit">{unit}</span></b></span>)}{hover !== null && <em className="num">{times[hover].toFixed(2)} s</em>}</figcaption>
      <div className="tchart-plot" style={{ height }}>
        <div className="tchart-y num" aria-hidden><span>{nice(high)}</span><span>{nice((high + low) / 2)}</span><span>{nice(low)}</span></div>
        <div ref={root} className={cx('tchart-area', onSeek && 'seek')} role="img" aria-label={`${label}, in ${unit}, over ${end.toFixed(1)} seconds`}
          onPointerMove={event => { const index = indexAt(event); setHover(index); if (event.buttons & 1) onSeek?.(index); }}
          onPointerDown={event => { event.currentTarget.setPointerCapture(event.pointerId); onSeek?.(indexAt(event)); }}
          onPointerLeave={() => setHover(null)}>
          <svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden><defs><clipPath id={clip}><rect width="1000" height="100" /></clipPath></defs>
            {[0, 50, 100].map(y => <line key={y} x1="0" x2="1000" y1={y} y2={y} stroke="var(--line)" vectorEffect="non-scaling-stroke" />)}
            <g clipPath={`url(#${clip})`}>{paths.map((path, index) => <path key={index} d={path} fill="none" stroke={series[index].color} strokeWidth={1.6} vectorEffect="non-scaling-stroke" strokeLinejoin="round" />)}</g>
          </svg>
          {marks.map((mark, index) => <span key={index} className="tchart-mark" title={mark.title} style={{ left: (mark.t / end) * 100 + '%', '--tone': mark.color } as CSSProperties} />)}
          {playhead !== undefined && <span className="tchart-head" style={{ left: x(playhead) }} />}
          {hover !== null && hover !== playhead && <span className="tchart-head hover" style={{ left: x(hover) }} />}
        </div>
      </div>
    </figure>
  );
}
