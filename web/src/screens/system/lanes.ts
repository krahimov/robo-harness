/** Words for the job lanes. Every count comes from `/api/system`; past jobs come from `/api/runs`. */
import type { Lane, LaneJob, RunKind, RunRow } from '../../studio/records';
import { plural } from '../../ui/format';

/** What one job in a lane is called, and the kind of past run that went through it. */
const LANES: Record<string, { kind: RunKind; job: string; start: string; screen: 'workspace' | 'teach' | 'build' }> = {
  experiments: { kind: 'experiment', job: 'experiment', start: 'Set up an experiment', screen: 'workspace' },
  'teacher-student': { kind: 'teacher-student', job: 'run', start: 'Set up a run', screen: 'teach' },
  'scene-author': { kind: 'scene', job: 'scene job', start: 'Build a scene', screen: 'build' },
};
export const laneInfo = (lane: Lane) => LANES[lane.id] ?? { kind: 'experiment' as RunKind, job: 'job', start: '', screen: 'workspace' as const };

/** Finished work of one lane, newest first. A scene from a template or an import never went through the authoring lane. */
export function pastJobs(lane: Lane, runs: RunRow[] | undefined) {
  const { kind } = laneInfo(lane);
  return (runs ?? []).filter(run => run.kind === kind && run.status !== 'queued' && run.status !== 'running' && (kind !== 'scene' || !['template', 'manual', 'imported', null].includes(run.method)))
    .sort((a, b) => ((a.finished_at ?? a.created_at) < (b.finished_at ?? b.created_at) ? 1 : -1));
}
export const jobsIn = (lane: Lane) => lane.running.length + lane.waiting.length;
export function laneState(lane: Lane): { text: string; tone: 'run' | 'warn' | 'neutral' } {
  if (!lane.accepting) return { text: 'Full', tone: 'warn' };
  if (lane.running.length) return { text: lane.waiting.length ? `Running, ${lane.waiting.length} waiting` : 'Running', tone: 'run' };
  return lane.waiting.length ? { text: `${lane.waiting.length} waiting`, tone: 'run' } : { text: 'Idle', tone: 'neutral' };
}
export function placesText(lane: Lane) {
  const free = lane.limit - jobsIn(lane), { job } = laneInfo(lane);
  if (!lane.accepting) return `All ${lane.limit} places are taken. The next ${job} is refused.`;
  if (!jobsIn(lane)) return `Nothing is running. The next ${job} starts at once.`;
  return `${plural(free, 'place')} free. The next ${job} waits behind ${jobsIn(lane) === 1 ? 'one job' : plural(jobsIn(lane), 'job')}.`;
}
/** Progress lines count something, for example `3 of 8 episodes`. */
export function countOf(job: LaneJob) { const found = /(\d+) of (\d+)/.exec(job.progress ?? ''); return found && +found[2] ? { done: +found[1], total: +found[2] } : null; }
