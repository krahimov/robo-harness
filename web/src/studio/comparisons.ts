/** Shapes of /api/comparisons, and the words for what one condition changes against another. */
import { useEffect, useRef } from 'react';
import { useLoad } from './records';
import { adapterName, plural } from '../ui/format';
import type { Runtime, Scene } from '../types';

export type Strategy = 'uniform' | 'contact_aware';
export type Verdict = 'pass' | 'fail' | 'unknown' | 'error' | 'pending';
export type Setting = { name: string; adapter: string; context_strategy: Strategy; demo_ids: string[] };
export type Condition = Setting & {
  experiment_id: string; status: string; error?: string | null; counts: Record<Verdict, number>; recorded: number; planned: number; resolved: number; unresolved: number;
  success_rate: number | null; confidence_interval: [number, number] | null; paired: { baseline: string; count: number; gained: number; lost: number; delta: number | null };
  attempts: { seed: number; status: string; episode_id: string; evaluation_id: string | null }[];
};
export type Comparison = {
  id: string; name: string; status: string; created_at: string; seeds: number[]; episodes: number; horizon_steps: number; instructions: string; judge_id: string; task_id: string | null; scene: Scene;
  conditions: Condition[]; note?: string; error?: string; runtime?: Runtime | null; study_id?: string; study_phase?: string;
};

/** A study does not show the verdicts of its confirm phase before every attempt has finished. Neither does this screen. */
export const isWithheld = (item: Pick<Comparison, 'status' | 'study_phase'>) => item.study_phase === 'confirm' && item.status === 'running';
export const WITHHELD = 'This is the confirm phase of a study. Its verdicts stay hidden until every attempt has finished.';

/** Only these two adapters compile demonstrations into a context; the others ignore the compiler setting. */
export const usesCompiler = (adapter: string) => adapter === 'policy_v2' || adapter === 'hybrid_v2';
export const compilerName = (strategy: Strategy) => (strategy === 'contact_aware' ? 'contact-aware' : 'uniform');
export const whoIs = (adapter: string) => (adapter === 'replay' ? 'replay' as const : 'neutral' as const);
export const contextName = (count: number) => (count ? plural(count, 'demonstration') : 'no demonstrations');
/** What kind of policy ran. Only facts the adapter itself fixes; an external endpoint does not say what it served. */
export const paradigm = (adapter: string) => ({ replay: 'a baseline, not in-context learning', icrt: 'in-context, fixed weights', hybrid_v2: 'a policy with a rule-based supervisor' } as Record<string, string>)[adapter] ?? 'external policy';
export const methodLine = (item: Setting) => [adapterName(item.adapter), usesCompiler(item.adapter) && item.demo_ids.length > 0 && `${compilerName(item.context_strategy)} context`].filter(Boolean).join(', ');

/** What is different in `other`, seen from the first condition. */
export function changes(first: Setting, other: Setting): string[] {
  const found: string[] = [];
  if (first.adapter !== other.adapter) found.push('adapter');
  else if (usesCompiler(first.adapter) && first.context_strategy !== other.context_strategy) found.push('context compiler');
  if (first.demo_ids.join() !== other.demo_ids.join()) found.push([...first.demo_ids].sort().join() === [...other.demo_ids].sort().join() ? 'order of demonstrations' : 'demonstrations');
  return found;
}
/** Everything that differs between any two conditions. */
export const changedAnywhere = (items: Setting[]) => [...new Set(items.flatMap((item, index) => items.slice(index + 1).flatMap(other => changes(item, other))))];

export const seedSpan = (seeds: number[]) => (seeds.length > 1 ? `${seeds[0]} to ${seeds[seeds.length - 1]}` : String(seeds[0] ?? ''));
export const centimetres = (metres: number) => `±${+(metres * 100).toFixed(1)}`;

/** One comparison, read again while it runs. A failed read keeps what was already shown. */
export function useComparison(id: string) {
  const { value, error, reload } = useLoad<Comparison>('/comparisons/' + encodeURIComponent(id));
  const last = useRef<Comparison>(undefined);
  if (value) last.current = value;
  const shown = value ?? (last.current?.id === id ? last.current : undefined);
  const running = shown?.status === 'running';
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => { if (!document.hidden) reload(); }, 1200);
    return () => clearInterval(timer);
  }, [running, reload]);
  return { value: shown, error, reload };
}
