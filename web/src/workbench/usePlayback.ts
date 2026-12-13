/** Playback of a recording in real time, at the rate it was recorded. */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Artifact } from '../types';

export type Playback = ReturnType<typeof usePlayback>;
export const SPEEDS = [0.25, 0.5, 1, 2, 4] as const;

export function usePlayback(artifact: Artifact | undefined) {
  const frames = artifact?.frames;
  const last = Math.max(0, (frames?.length ?? 1) - 1);
  const times = useMemo(() => frames?.map(frame => frame.t) ?? [], [frames]);
  const [state, setState] = useState({ frames, index: 0, playing: false });
  const [speed, setSpeed] = useState<number>(1);
  // A new recording starts at its beginning, paused.
  const index = state.frames === frames ? Math.min(state.index, last) : 0;
  const playing = state.frames === frames && state.playing;
  const live = useRef({ index, times, last });
  live.current = { index, times, last };

  const seek = useCallback((next: number) => setState({ frames, index: Math.max(0, Math.min(live.current.last, Math.round(next))), playing: false }), [frames]);
  const seekTime = useCallback((t: number) => { const { times } = live.current; let best = 0; for (let i = 1; i < times.length; i++) if (Math.abs(times[i] - t) < Math.abs(times[best] - t)) best = i; seek(best); }, [seek]);
  const step = useCallback((by: number) => seek(live.current.index + by), [seek]);
  const toggle = useCallback(() => setState(current => { const here = current.frames === frames ? current : { frames, index: 0, playing: false }; return { frames, index: !here.playing && here.index >= live.current.last ? 0 : here.index, playing: !here.playing }; }), [frames]);

  useEffect(() => {
    if (!playing || times.length < 2) return;
    let animation = 0, before = performance.now(), clock = times[live.current.index];
    const tick = (now: number) => {
      clock += ((now - before) / 1000) * speed; before = now;
      let next = live.current.index;
      while (next < times.length - 1 && times[next + 1] <= clock) next++;
      if (next !== live.current.index) { live.current.index = next; setState({ frames, index: next, playing: next < times.length - 1 }); }
      if (next < times.length - 1) animation = requestAnimationFrame(tick);
    };
    animation = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(animation);
  }, [playing, times, speed, frames]);

  return { frame: frames?.[index], index, last, times, playing, speed, setSpeed, seek, seekTime, step, toggle, t: frames?.[index]?.t ?? 0, end: times[last] ?? 0 };
}
