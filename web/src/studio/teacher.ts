/** What a Teacher → Student run record says, in the words and counts the screen prints. */
import type { Bootstrap, CodeSceneOption, TsIteration, TsRandomization, TsRealized, TsRun, TsSplit } from '../types';
import type { Tone } from '../ui';
import type { Who } from '../ui/charts';
import { dateTime, modelName } from '../ui/format';

export { withoutPaths } from '../ui/format';

export type Run = TsRun & { target_dev_pass_rate?: number };
export type Policy = import('../types').TsPolicy;
export const isLive = (run?: Run) => run?.status === 'queued' || run?.status === 'running';
export const isCode = (run: Run) => run.kind === 'code_scene';

export const short = (value: number) => String(Math.round(value * 1000) / 1000);
export const cm = (metres: number) => (metres * 100).toFixed(1);
export const pText = (p: number) => (p < 1e-6 ? 'p < 0.000001' : `p = ${Number(p.toPrecision(3))}`);

function wilson(passes: number, episodes: number): [number, number] {
  if (episodes <= 0) return [0, 1];
  const z = 1.959964, p = passes / episodes, d = 1 + z * z / episodes;
  const centre = (p + z * z / (2 * episodes)) / d, half = z * Math.sqrt(p * (1 - p) / episodes + z * z / (4 * episodes * episodes)) / d;
  return [Math.max(0, centre - half), Math.min(1, centre + half)];
}
/** Code-scene splits carry the backend's interval. Fixture splits and the disturbance check do not, so it is computed from the same counts. */
export const interval = (split: { passes: number; episodes: number; ci95?: [number, number] }) => split.ci95 ?? wilson(split.passes, split.episodes);
export const rate = (split: { passes: number; episodes: number }) => (split.episodes ? split.passes / split.episodes : null);

export function failedChecks(split?: TsSplit | null): [string, number][] {
  const counts = new Map<string, number>();
  const add = (check: string) => counts.set(check, (counts.get(check) ?? 0) + 1);
  for (const failure of split?.failures ?? []) {
    failure.failed_checks?.forEach(add);
    if (failure.shadow_error) add('scripted controller raised');
  }
  return [...counts];
}

export function rangeText(range: TsRandomization) {
  const [low, high] = range.friction_scale;
  return `position ±${short(range.pos_xy_m * 100)} cm, yaw ±${short(range.yaw_deg)}°, ` + (low === 1 && high === 1 ? 'friction unchanged' : `friction ×${short(low)} to ×${short(high)}`);
}
export function realizedText(range: TsRealized) {
  const [low, high] = range.friction_scale;
  return `up to ${cm(range.max_abs_dx_m)} cm in x and ${cm(range.max_abs_dy_m)} cm in y` + (range.max_abs_dyaw_deg > 0 ? `, ${short(range.max_abs_dyaw_deg)}° yaw` : '') + (low === 1 && high === 1 ? '' : `, friction ×${short(low)} to ×${short(high)}`);
}
export const planOf = (run: Run) => (run.planner === 'default' || run.teacher_model === 'default-plan' ? 'Default plan (no LLM)' : `${modelName(run.teacher_model)}, ${run.teacher_effort} effort`);

/** A revision keeps its parent's name, so the line under it says which revision it is. */
export const revisionOf = (scene: CodeSceneOption) => (scene.revision ? (scene.revision.index > 0 ? `revision ${scene.revision.index} of ${scene.revision.of}` : 'original') : '');
export const ownChecksFailed = (scene: CodeSceneOption) => !!scene.verification_status && scene.verification_status !== 'pass';
export const sceneDate = (scene: CodeSceneOption) => (scene.created_at ? dateTime(scene.created_at) : '');

export const bestOf = (run: Run): TsIteration | undefined => run.iterations?.find(item => item.policy_id === run.best_policy_id) ?? run.iterations?.at(-1);

const VERDICTS = { student_better: ['Student better than replay', 'pass'], no_difference: ['Difference from replay not established', 'warn'], replay_better: ['Replay better than the student', 'fail'] } as const;
const ENDED: Partial<Record<Run['status'], [string, Tone]>> = {
  failed: ['Run failed', 'fail'], blocked: ['Blocked: this scene cannot be the teacher yet', 'fail'], interrupted: ['Interrupted', 'warn'], cancelled: ['Cancelled', 'warn'], queued: ['Waiting to start', 'run'], running: ['Running', 'run'],
};
/** The one line that says how the run ended. */
export function verdictOf(run: Run): { text: string; tone: Tone } {
  if (run.result) { const [text, tone] = VERDICTS[run.result.verdict]; return { text, tone }; }
  const ended = ENDED[run.status];
  if (ended) return { text: ended[0], tone: ended[1] };
  const best = bestOf(run)?.holdout, replay = run.baselines?.replay.holdout;
  return { text: best && replay ? `Best student passed ${best.passes} of ${best.episodes} held-out starts, replay ${replay.passes} of ${replay.episodes}` : 'No verdict recorded', tone: 'neutral' };
}
/** The verdict only compares the student with replay, so it also has to be said when the teacher is still ahead. */
export const belowTeacher = (run: Run) => isCode(run) && run.result?.verdict === 'student_better' && run.result.holdout.best.passes < run.result.holdout.teacher.passes;

export type Row = { who: Who; name: string; note: string; holdout?: TsSplit | null; dev?: TsSplit | null; stress?: TsSplit | null };
/** Who is compared, in the same order and colours everywhere. */
export function rowsOf(run: Run): Row[] {
  const { baselines } = run, best = bestOf(run);
  const rows: Row[] = [];
  if (!baselines) return rows;
  if (baselines.teacher_reference) rows.push({ who: 'teacher', name: 'Scripted teacher', note: 'Reference, not learned', ...baselines.teacher_reference });
  rows.push({ who: 'replay', name: isCode(run) ? 'Open-loop replay' : '1-demo replay', note: 'Baseline, not learned', ...baselines.replay });
  rows.push({ who: 'one-demo', name: '1-demo student', note: 'Baseline, iteration 0', dev: baselines.student_iter0.dev, holdout: baselines.student_iter0.holdout, stress: baselines.student_iter0.stress });
  if (best && best.iteration > 0) rows.push({ who: 'student', name: 'Best student', note: `Iteration ${best.iteration}, ${demosOf(best)}`, dev: best.dev, holdout: best.holdout, stress: best.stress });
  return rows;
}
export function demosOf(item: TsIteration) {
  const demos = item.dataset?.demos ?? item.dataset_episodes, relabelled = item.dataset?.relabelled_episodes ?? 0;
  return `${demos} ${demos === 1 ? 'demonstration' : 'demonstrations'}${relabelled ? ` and ${relabelled} relabelled rollouts` : ''}`;
}
export const seedRange = (seeds: number[]) => { if (!seeds?.length) return 'not recorded'; const low = Math.min(...seeds), high = Math.max(...seeds); return seeds.length > 1 && high - low === seeds.length - 1 ? `${low} to ${high}` : seeds.join(', '); };
/** Progress messages count episodes, for example `Baselines: 12 of 40 episodes`. */
export function progressOf(message: string) { const found = /(\d+) of (\d+) episodes/.exec(message); return found ? { done: +found[1], total: +found[2] } : null; }

export type Serving = { kind: 'serving' | 'mismatch' | 'selected' | 'servable' | 'never'; badge: string };
/** Selecting a checkpoint writes which one the student server should load. Whether one answers is a separate fact. */
export function servingOf(policy: Pick<Policy, 'servable' | 'active' | 'name'>, adapters: Bootstrap['adapters']): Serving {
  if (policy.servable === false) return { kind: 'never', badge: 'Not servable' };
  if (!policy.active) return { kind: 'servable', badge: 'Can be served' };
  const adapter = adapters.find(item => item.id === 'policy_v2');
  if (!adapter?.ready) return { kind: 'selected', badge: 'Selected, server off' };
  return adapter.details?.model === policy.name ? { kind: 'serving', badge: 'Served as Policy v2' } : { kind: 'mismatch', badge: 'Selected, another model answers' };
}
export const servingTone = (kind: Serving['kind']) => (kind === 'serving' ? 'pass' : kind === 'selected' || kind === 'mismatch' ? 'warn' : 'neutral') as 'pass' | 'warn' | 'neutral';
