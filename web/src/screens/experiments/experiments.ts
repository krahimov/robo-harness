/** Joins the run history with the stored experiments and the comparisons they belong to. */
import type { Experiment } from '../../types';
import type { RunCell, RunRow } from '../../studio/records';
import { adapterName, embodimentName, humanize } from '../../ui/format';
import { isWithheld, type Comparison } from '../../studio/comparisons';

export type Outcome = 'completed' | 'failed' | 'stopped' | 'active';
export const OUTCOMES: { id: Outcome; label: string }[] = [{ id: 'completed', label: 'Completed' }, { id: 'failed', label: 'Failed' }, { id: 'stopped', label: 'Stopped early' }, { id: 'active', label: 'Not finished' }];
const outcomeOf = (status: string): Outcome => (status === 'completed' ? 'completed' : status === 'queued' || status === 'running' ? 'active' : status === 'interrupted' || status === 'cancelled' ? 'stopped' : 'failed');

export type Score = { passes: number; resolved: number; ci: readonly number[] | null; cells: RunCell[] };
export type Entry = {
  run: RunRow; record?: Experiment; outcome: Outcome; task: string; robot: string; method: string; words: string;
  /** The comparison this experiment is a condition of. */
  within?: Comparison; condition?: string;
  kind: 'attempts' | 'final' | 'diagnostic'; score: Score; development: RunCell[]; withheld: boolean;
};

/** Wilson interval, as the server computes it. The run history gives one over all recordings; a motion-program run needs one over its final cases only. */
function interval(passes: number, count: number): [number, number] | null {
  if (!count) return null;
  const z = 1.959963984540054, p = passes / count, scale = 1 + (z * z) / count;
  const centre = (p + (z * z) / (2 * count)) / scale, half = (z * Math.sqrt((p * (1 - p)) / count + (z * z) / (4 * count * count))) / scale;
  return [Math.max(0, centre - half), Math.min(1, centre + half)];
}

export function entriesOf(runs: RunRow[], records: Experiment[], comparisons: Comparison[]): Entry[] {
  const stored = new Map(records.map(record => [record.id, record]));
  const groups = new Map(comparisons.flatMap(item => item.conditions.map(condition => [condition.experiment_id, { item, name: condition.name }] as const)));
  return runs.filter(run => run.kind === 'experiment').map(run => {
    const record = stored.get(run.id), group = groups.get(run.id);
    const kind = record?.fault_injection ? 'diagnostic' : run.method === 'astra' ? 'final' : 'attempts';
    // Development recordings of a motion program are practice. Only the frozen program on held-out seeds is a result.
    const held = new Set(record?.holdout_seeds);
    const finals = kind === 'final' ? run.cells.filter(cell => cell.seed !== null && held.has(cell.seed)) : run.cells;
    const passes = kind === 'final' ? record?.holdout_passes ?? 0 : run.passes ?? 0, resolved = kind === 'final' ? record?.holdout_completed ?? 0 : run.resolved ?? 0;
    const task = record?.task?.name ?? run.note ?? 'Block to tray', method = adapterName(run.method), robot = embodimentName(record?.scene.embodiment);
    return {
      run, record, outcome: outcomeOf(run.status), task, robot, method, within: group?.item, condition: group?.name, kind, development: kind === 'final' ? run.cells.filter(cell => !finals.includes(cell)) : [],
      score: { passes, resolved, ci: kind === 'final' ? interval(passes, resolved) : run.ci95, cells: finals }, withheld: !!group && isWithheld(group.item),
      words: [run.name, run.id, run.status, run.error, method, task, robot, kind === 'diagnostic' && 'diagnostic', record?.judge.name, record?.stress_suite !== 'none' && record?.stress_suite && 'stress', ...(record?.context ?? []).map(demo => demo.name)].filter(Boolean).join(' ').toLowerCase(),
    };
  });
}

export const suiteName = (suite?: string) => (!suite || suite === 'none' ? null : ({ 'general-v1': 'General stress suite', 'pen-v1': 'Pen stress suite' } as Record<string, string>)[suite] ?? humanize(suite));
