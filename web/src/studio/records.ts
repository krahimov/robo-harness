/** Shapes of the run history, trace, system and layout endpoints, and hooks that load them. */
import { useCallback, useEffect, useRef, useState } from 'react';
import { api, type Episode, type Runtime } from '../types';

export type { Runtime } from '../types';
export type RunKind = 'experiment' | 'comparison' | 'teacher-student' | 'scene' | 'study';
/** `phase` is set for runs that first develop a program: only their `holdout` cells are results. */
export type RunCell = { phase?: string; eligible?: boolean | null; key: string; seed: number | null; status: string; episode_id?: string; evaluation_id?: string };
export type RunRow = {
  kind: RunKind; id: string; name: string; status: string; created_at: string; started_at: string | null; finished_at: string | null; seconds: number | null; seconds_include_queue: boolean; runtime: Runtime | null; error: string | null;
  method: string | null; passes: number | null; resolved: number | null; planned: number | null; ci95: [number, number] | null; cells: RunCell[]; verdict: string | null; parent: { kind: RunKind; id: string } | null; note: string | null;
  /** A confirm phase of a study that has not ended: the server keeps its verdicts back. */
  withheld: boolean;
  checks?: { label: string; status: string }[]; arms?: { name: string; experiment_id: string; method: string; passes: number; resolved: number; ci95: [number, number] | null; cells: RunCell[] }[];
};
export type TraceInput = { kind: string; id: string; field: string; value: unknown; seed?: number; label?: string };
export type RunTrace = {
  run: RunRow;
  records: { role: string; kind: string; id: string; label: string | null; created_at: string | null }[];
  files: { path: string; role: string; record: { kind: string; id: string } | null; exists: boolean; bytes: number | null; sha256: string | null }[];
  numbers: { label: string; value: number | [number, number] | null; formula: string; inputs: TraceInput[]; reported: number | null; matches: boolean | null }[];
  checks: { label: string; ok: boolean; recorded: string; recomputed: string | null; note: string }[];
};
export type LaneJob = { kind: RunKind; id: string; name: string; status: string; created_at: string; progress: string | null; position?: number; reason?: string };
export type Lane = { id: string; name: string; slots: number; limit: number; running: LaneJob[]; waiting: LaneJob[]; accepting: boolean; when_full: string; configurable: string | null };
export type SystemInfo = {
  version: string; runtime: Runtime; lanes: Lane[]; rollout_workers: { limit: number; setting: string; note: string };
  machine: { system: string; machine: string; cpu_count: number | null; load_average: number[] | null; memory_bytes: number | null; data_disk: { free_bytes: number; total_bytes: number } | null };
};

export type JointInfo = { name: string; type: 'free' | 'ball' | 'slide' | 'hinge'; unit: 'rad' | 'm' | null; qpos: number; size: number; range: [number, number] | null; body: string };
export type ModelLayout = { available: false; reason: string } | { available: true; nq: number; bodies: number; joints: JointInfo[]; geoms: Record<string, { body: string; role: 'mechanism' | 'object' | 'static' }> };

/** Load a path when it changes. Keeps the last value while the same path is loaded again.
 *  `poll` reads again unless an answer is still on its way: on a busy machine a timer would otherwise abort every read. */
export function useLoad<T>(path: string | null) {
  const [state, setState] = useState<{ path: string | null; value?: T; error?: string }>({ path });
  const [turn, setTurn] = useState(0);
  const busy = useRef(false);
  useEffect(() => {
    if (!path) { setState({ path }); return; }
    const controller = new AbortController();
    busy.current = true;
    setState(current => (current.path === path ? current : { path }));
    api<T>(path, undefined, controller.signal).then(value => setState({ path, value })).catch(problem => { if (!controller.signal.aborted) setState({ path, error: (problem as Error).message }); }).finally(() => { if (!controller.signal.aborted) busy.current = false; });
    return () => { controller.abort(); busy.current = false; };
  }, [path, turn]);
  const reload = useCallback(() => setTurn(value => value + 1), []);
  const poll = useCallback(() => { if (!busy.current) reload(); }, [reload]);
  const current = state.path === path;
  return { value: current ? state.value : undefined, error: current ? state.error : undefined, loading: !!path && (!current || (!state.value && !state.error)), reload, poll };
}

const layouts = new Map<string, ModelLayout>();
/** Names for a recording's joints and geoms. Recordings never change, so the answer is kept. */
export function useModelLayout(artifactId: string | undefined): ModelLayout | undefined {
  const [, redraw] = useState(0);
  useEffect(() => {
    if (!artifactId || layouts.has(artifactId)) return;
    let live = true;
    api<ModelLayout>(`/artifacts/${artifactId}/layout`).catch((problem): ModelLayout => ({ available: false, reason: (problem as Error).message })).then(value => { layouts.set(artifactId, value); if (live) redraw(turn => turn + 1); });
    return () => { live = false; };
  }, [artifactId]);
  return artifactId ? layouts.get(artifactId) : undefined;
}

/** Save what an endpoint returns, under a safe file name. */
export function saveBlob(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url; link.download = name; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
export const fileName = (name: string, fallback: string) => name.replaceAll(/[^a-z0-9-_]+/gi, '-').replace(/^-+|-+$/g, '') || fallback;
export async function download(path: string, body: unknown, name: string) {
  const response = await fetch('/api' + path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (!response.ok) { const problem = await response.json().catch(() => ({ detail: 'Export failed' })); throw new Error(typeof problem.detail === 'string' ? problem.detail : JSON.stringify(problem.detail)); }
  saveBlob(await response.blob(), name);
}

/** The verdict reports are built on: the first one. Judging an attempt again adds a verdict and never changes this one. */
export const firstVerdict = (episode: Episode) => episode.evaluations.find(item => item.id === episode.initial_evaluation_id) ?? episode.evaluations[episode.evaluations.length - 1];
