/** What a stored student policy says about itself, in the words the Checkpoints screens print. */
import { useCallback, useEffect } from 'react';
import type { TsMetrics, TsPolicy, TsRandomization, TsSplit, TsStatus } from '../../types';
import { useLoad } from '../../studio/records';
import { useStudio } from '../../studio/store';
import { isCode, type Run } from '../../studio/teacher';

export { servingOf, servingTone, type Serving } from '../../studio/teacher';

type StressCase = { id: string; label: string; passed: boolean; failed_checks?: string[]; tray_dist_cm?: number };
export type Checkpoint = Omit<TsPolicy, 'stress_eval'> & {
  run_id: string; created_at: string; teacher_effort?: string; hypothesis?: string; metrics: TsMetrics; dev_eval?: TsSplit | null; stress_eval?: (Omit<TsSplit, 'cases'> & { cases?: StressCase[] }) | null;
  initialization?: string; physics?: string; privileged_state?: boolean; state_input?: 'current' | 'start'; source_scene_id?: string; program_sha256?: string; randomization?: TsRandomization | null;
  obs_dim?: number; act_dim?: number; obs_layout?: { name: string; start: number; size: number }[];
};
export type TrainConfig = { hidden_dim?: number; num_blocks?: number; chunk_size?: number; execute_steps?: number; epochs?: number; batch_size?: number; learning_rate?: number; weight_decay?: number; obs_noise_std?: number; seed?: number; action_space?: string; command_table?: boolean };

export function useCheckpoints() {
  const { system } = useStudio();
  const policies = useLoad<Checkpoint[]>('/teacher-student/policies'), runs = useLoad<Run[]>('/teacher-student/runs'), status = useLoad<TsStatus>('/teacher-student/status');
  const reload = useCallback(() => { policies.reload(); runs.reload(); status.reload(); }, [policies.reload, runs.reload, status.reload]);
  // A running Teacher → Student run adds checkpoints, so its progress message is the signal to read them again.
  const lane = system?.lanes.find(item => item.id === 'teacher-student');
  const signal = lane && [...lane.running, ...lane.waiting].map(job => job.id + job.status + (/^Iteration \d+/.exec(job.progress ?? '')?.[0] ?? '')).join();
  useEffect(() => { if (signal !== undefined) reload(); }, [signal, reload]);
  return { policies: policies.value, runs: runs.value, status: status.value, error: policies.error ?? runs.error, reload };
}

export const isBaseline = (policy: Checkpoint) => policy.iteration === 0;
export const whoOf = (policy: Checkpoint) => (isBaseline(policy) ? 'one-demo' : 'student') as 'one-demo' | 'student';
export const stepName = (iteration: number) => (iteration === 0 ? '1-demo student' : `Iteration ${iteration}`);
/** The stored name repeats the run and the iteration; the run is shown next to it. */
export const runNameOf = (policy: Checkpoint, run?: Run) => run?.name ?? policy.name.replace(/ · iter \d+.*$/, '');
export const isKept = (policy: Checkpoint, run?: Run) => !!run && run.best_policy_id === policy.id && !isBaseline(policy);
export const isFixture = (policy: Checkpoint) => policy.kind !== 'code_scene';

export function observes(policy: Checkpoint): { short: string; note: string; text: string; privileged: boolean } {
  const startOnly = policy.state_input === 'start';
  if (policy.observation === 'robot_view') return { short: 'Robot camera', note: 'ideal detector, not pixels', privileged: false, text: 'Its own joints and what the robot_view camera reports about the objects: seen or not, and where in the frame. This is an ideal detector, not pixels. No object pose comes from the simulator.' };
  return { short: 'Simulator state', note: startOnly ? 'privileged, start only' : 'privileged', privileged: true,
    text: isFixture(policy) ? 'Privileged simulator state, not camera images.' : `Privileged simulator state, no cameras: joint positions and the exact pose of every free object.${startOnly ? '' : ' It reads them again while it runs.'}` };
}

export type Contender = { key: string; who: 'teacher' | 'replay' | 'one-demo' | 'student'; name: string; note: string; split?: TsSplit | null; policyId?: string };
/** Everything the run measured on the same held-out starts, including every checkpoint it saved. */
export function contendersOf(run: Run): Contender[] {
  const { baselines } = run;
  return [
    ...(baselines?.teacher_reference ? [{ key: 'teacher', who: 'teacher' as const, name: 'Scripted teacher', note: 'Reference, not learned', split: baselines.teacher_reference.holdout }] : []),
    ...(baselines?.replay ? [{ key: 'replay', who: 'replay' as const, name: isCode(run) ? 'Open-loop replay' : '1-demo replay', note: 'Baseline, not learned', split: baselines.replay.holdout }] : []),
    ...(run.iterations ?? []).map(item => ({ key: item.policy_id, who: item.iteration === 0 ? 'one-demo' as const : 'student' as const, name: stepName(item.iteration), note: item.policy_id === run.best_policy_id && item.iteration > 0 ? 'Kept by the run' : item.iteration === 0 ? 'Baseline, trained on one episode' : 'Not kept', split: item.holdout, policyId: item.policy_id })),
  ];
}
