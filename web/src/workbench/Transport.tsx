/** Play, step and scrub. Check timestamps sit on the timeline, so evidence is one click away. */
import { ChevronLeft, ChevronRight, Pause, Play, SkipBack } from 'lucide-react';
import { IconButton } from '../ui';
import { SPEEDS } from './usePlayback';
import type { Workbench } from './model';
import './workbench.css';

export function Transport({ wb, name }: { wb: Workbench; name?: string }) {
  const { playback: p, checks, artifact } = wb;
  const marks = checks.flatMap(check => check.timestamps.map(t => ({ t, check })));
  return (
    <div className="transport" onKeyDown={event => {
      if ((event.target as HTMLElement).matches('input, select, textarea')) return;
      if (event.key === 'ArrowRight') { event.preventDefault(); p.step(event.shiftKey ? 10 : 1); }
      if (event.key === 'ArrowLeft') { event.preventDefault(); p.step(event.shiftKey ? -10 : -1); }
    }}>
      <div className="transport-bar">
        <button type="button" className="play" aria-label={p.playing ? 'Pause playback' : 'Play recording'} disabled={!artifact} onClick={p.toggle}>{p.playing ? <Pause size={15} fill="currentColor" strokeWidth={0} /> : <Play size={15} fill="currentColor" strokeWidth={0} />}</button>
        <IconButton size="sm" icon={SkipBack} label="Restart recording" disabled={!artifact} onClick={() => p.seek(0)} />
        <IconButton size="sm" icon={ChevronLeft} label="Previous frame" disabled={!artifact || p.index === 0} onClick={() => p.step(-1)} />
        <IconButton size="sm" icon={ChevronRight} label="Next frame" disabled={!artifact || p.index === p.last} onClick={() => p.step(1)} />
        <div className="timeline">
          <input aria-label="Recording timeline" aria-valuetext={`${p.t.toFixed(2)} of ${p.end.toFixed(2)} seconds`} type="range" min={0} max={Math.max(1, p.last)} value={p.index} disabled={!artifact} onChange={event => p.seek(+event.target.value)} style={{ '--at': (p.last ? (p.index / p.last) * 100 : 0) + '%' } as React.CSSProperties} />
          <div className="timeline-marks">{p.end > 0 && marks.map(({ t, check }, index) => <button type="button" key={index} tabIndex={-1} aria-hidden title={`${check.label}: ${check.status ?? 'not checked'} at ${t.toFixed(2)} s`} className={check.status ?? ''} style={{ left: (t / p.end) * 100 + '%' }} onClick={() => p.seekTime(t)} />)}</div>
        </div>
        <span className="num clock">{p.t.toFixed(2)}<span className="muted"> / {p.end.toFixed(2)} s</span></span>
        <label className="speed"><span className="sr-only">Playback speed</span><select className="num" value={p.speed} onChange={event => p.setSpeed(+event.target.value)}>{SPEEDS.map(speed => <option key={speed} value={speed}>{speed}×</option>)}</select></label>
      </div>
      <div className="transport-meta"><span className="truncate">{name || (artifact ? 'Recording' : 'Scene preview')}</span><span className="num">{artifact ? `frame ${p.index + 1} / ${p.last + 1} · ${artifact.frequency} Hz` : 'single frame'}</span></div>
    </div>
  );
}
