/** What a run is called, how it ended, and how long it took, in the same words on the list and the trail. */
import type { Tone } from '../ui';
import { adapterName, duration, humanize, modelName } from '../ui/format';
import type { RunKind, RunRow } from './records';

/** `checks`: a scene was built and recorded, but the recording failed its own task or physics checks. */
export type Outcome = 'completed' | 'checks' | 'failed' | 'stopped' | 'active';
export const OUTCOMES: { id: Outcome; label: string; tone: Tone }[] = [
  { id: 'completed', label: 'Completed', tone: 'pass' },
  { id: 'checks', label: 'Checks failed', tone: 'fail' },
  { id: 'failed', label: 'Failed', tone: 'fail' },
  { id: 'stopped', label: 'Stopped early', tone: 'warn' },
  { id: 'active', label: 'Not finished', tone: 'run' },
];
/** A study also waits for a person between its phases; that is `open`. */
const STATES: Record<string, Outcome> = { queued: 'active', running: 'active', open: 'active', interrupted: 'stopped', cancelled: 'stopped', stopped: 'stopped', inconclusive: 'stopped', failed: 'failed', blocked: 'failed', error: 'failed', altered: 'failed' };
export const isWorking = (run: RunRow) => run.status === 'queued' || run.status === 'running';
export function outcomeOf(run: RunRow): Outcome {
  if (STATES[run.status]) return STATES[run.status];
  return run.kind === 'scene' && run.verdict && run.verdict !== 'pass' ? 'checks' : 'completed';
}
export function outcomeLabel(run: RunRow) {
  const outcome = outcomeOf(run);
  if (outcome === 'stopped' || outcome === 'active' || run.kind === 'study' || run.status === 'blocked') return humanize(run.status);
  if (outcome === 'completed' && run.kind === 'scene') return run.verdict ? 'Checks passed' : 'Ready, not checked';
  return OUTCOMES.find(item => item.id === outcome)!.label;
}
export const outcomeTone = (run: RunRow) => OUTCOMES.find(item => item.id === outcomeOf(run))!.tone;

export const KINDS: { id: RunKind; one: string; many: string }[] = [
  { id: 'experiment', one: 'Experiment', many: 'Experiments' },
  { id: 'comparison', one: 'Comparison', many: 'Comparisons' },
  { id: 'teacher-student', one: 'Teacher → Student', many: 'Teacher → Student' },
  { id: 'study', one: 'Study', many: 'Studies' },
  { id: 'scene', one: 'Scene build', many: 'Scene builds' },
];
export const kindName = (kind: RunKind) => KINDS.find(item => item.id === kind)?.one ?? humanize(kind);
export const methodName = (run: RunRow) => (!run.method ? null : run.kind === 'experiment' ? adapterName(run.method) : run.kind === 'scene' ? modelName(run.method) : humanize(run.method));

const VERDICTS: Record<string, string> = { student_better: 'Student better than replay', replay_better: 'Replay better than student', no_difference: 'No difference shown from replay' };
export const verdictName = (verdict: string) => VERDICTS[verdict] ?? humanize(verdict);

/** The time between two phases of a study is a person deciding, not work, so it is not timed. */
export const took = (run: RunRow) => (run.kind === 'study' ? 'not timed' : run.seconds !== null ? duration(run.seconds) : outcomeOf(run) === 'active' ? 'not finished' : 'not recorded');
export const range = (ci: readonly number[]) => `${Math.round(ci[0] * 100)} to ${Math.round(ci[1] * 100)}%`;
/** The message first, then the rest: validation errors arrive as several lines. */
export const firstLines = (text: string) => text.split('\n').map(line => line.trim()).filter(line => line && !line.startsWith('For further information')).join(' ');
export const dayOf = (value: string) => { const date = new Date(value); return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`; };
export const dayName = (day: string) => new Date(day + 'T12:00').toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
export const weekday = (day: string) => new Date(day + 'T12:00').toLocaleDateString(undefined, { weekday: 'short' });
