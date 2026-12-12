/** Shapes of /api/studies and the words the screen uses for their states. */
import type { Runtime, Scene, TaskSpec } from '../../types';
import type { Tone } from '../../ui';

export type PhaseId = 'qualify' | 'pilot' | 'confirm';
export const PHASES: PhaseId[] = ['qualify', 'pilot', 'confirm'];
export const PHASE_NAMES: Record<PhaseId, string> = { qualify: 'Qualify', pilot: 'Pilot', confirm: 'Confirm' };
export const FURTHER_ATTEMPTS: Record<PhaseId, number> = { qualify: 3, pilot: 3, confirm: 1 };
export const PHASE_PURPOSE: Record<PhaseId | 'lock', string> = {
  qualify: 'A few attempts per arm, to show that the task can be done and that the judge gives a verdict every time.',
  pilot: 'A first look at the size of the effect, for planning. Never added to the result.',
  confirm: 'The registered test on fresh seeds. Runs once, and shows nothing until every attempt has finished.',
  lock: 'Freezes the confirm result with the evidence, the seeds and the code revision under it.',
};

export type Arm = { name: string; adapter: string; context_strategy: 'uniform' | 'contact_aware'; baseline: boolean; demonstrations: { id: string; name: string; seed: number; recording_sha256: string }[] };
export type Protocol = {
  format: string; name: string; question: string; arms: Arm[]; reference_arm: string; task: TaskSpec; task_id: string | null; scene: Omit<Scene, 'seed'>; horizon_steps: number; instructions: string;
  judge: { id: string; name: string; version: number; kind: string; model: string; provider: string; rubric: string };
  phases: Record<PhaseId, { episodes_per_arm: number; seeds_by_attempt: number[][]; gate: string }>;
  decision: { source: string; test: string; alpha: number; comparisons: number; threshold: number; correction: string; better: string; worse: string; no_difference_shown: string; inconclusive: string };
};
export type Cell = { seed: number; status: string; episode_id: string | null; evaluation_id: string | null };
export type ArmRun = { name: string; adapter: string; baseline: boolean; experiment_id: string; status: string; cells: Cell[]; passes: number; resolved: number; unresolved: number; rate: number | null; ci95: [number, number] | null };
export type Attempt = {
  phase: PhaseId; attempt: number; seeds: number[]; comparison_id: string | null; status: string; started_at: string; finished_at: string | null; planned: number; recorded: number; runtime: Runtime | null;
  errors: string[]; withheld: boolean; arms: ArmRun[] | null; gate: { met: boolean; reason: string };
};
export type Phase = { id: PhaseId; title: string; state: 'waiting' | 'running' | 'passed' | 'failed' | 'cancelled' | 'interrupted'; can_start: boolean; reason: string; gate: string; episodes_per_arm: number; attempts_allowed: number; next_seeds: number[] | null; attempts: Attempt[] };
export type Decision = 'better' | 'worse' | 'no_difference_shown' | 'inconclusive';
export type ResultArm = { name: string; adapter: string; baseline: boolean; attempts: number; passes: number; resolved: number; unresolved: number; rate: number | null; ci95: [number, number] | null; reference: boolean; decision: Decision | null; sentence?: string;
  paired: { pairs: number; arm_only: number; reference_only: number; both: number; neither: number; unresolved: number; p_two_sided: number } | null };
export type Result = { reference_arm: string; alpha: number; threshold: number; arms: ResultArm[] };
export type Snapshot = { locked_at: string; protocol_sha256: string; phases: { phase: PhaseId; attempt: number; comparison_id: string; status: string; runtime: Runtime | null }[]; result: Result; evidence: { arm: string; seed: number; status: string; evaluation_id: string; episode_id: string; recording_sha256: string }[] };
export type StudyStatus = 'open' | 'running' | 'awaiting_lock' | 'locked' | 'inconclusive' | 'stopped' | 'altered';
export type Note = { tone: 'warn' | 'neutral'; text: string };
export type Study = {
  id: string; name: string; question: string; created_at: string; runtime: Runtime | null; status: StudyStatus; ended_because: string | null; protocol: Protocol; protocol_sha256: string; protocol_matches: boolean;
  phases: Phase[]; next_phase: PhaseId | null; result: Result | null; notes?: Note[];
  lock: { can_lock: boolean; reason: string; locked_at: string | null; sha256: string | null; matches: boolean | null; snapshot: Snapshot | null };
};
export type Preview = { protocol: Protocol; protocol_text: string; protocol_sha256: string; notes: Note[] };

export const STUDY_STATUS: Record<StudyStatus, [Tone, string]> = {
  open: ['neutral', 'Open'], running: ['run', 'Running'], awaiting_lock: ['accent', 'Ready to lock'], locked: ['pass', 'Locked'], inconclusive: ['warn', 'Inconclusive'], stopped: ['warn', 'Stopped'], altered: ['fail', 'Protocol altered'],
};
export function phaseState(phase: Phase): [Tone, string] {
  switch (phase.state) {
    case 'running': return ['run', 'Running'];
    case 'passed': return ['pass', phase.id === 'confirm' ? 'Finished' : 'Gate met'];
    case 'failed': return ['fail', phase.id === 'confirm' ? 'Not usable' : 'Gate not met'];
    case 'cancelled': return ['warn', 'Cancelled'];
    case 'interrupted': return ['warn', 'Interrupted'];
    default: return phase.can_start ? ['accent', 'Can start'] : ['neutral', 'Waiting'];
  }
}
export const DECISIONS: Record<Decision, [Tone, string]> = { better: ['pass', 'Better than reference'], worse: ['fail', 'Worse than reference'], no_difference_shown: ['neutral', 'No difference shown'], inconclusive: ['warn', 'Inconclusive'] };

/** Replay keeps its colour everywhere. Other adapters have no fixed colour in the studio. */
export const whoIs = (adapter: string) => (adapter === 'replay' ? 'replay' as const : 'neutral' as const);
export const seedSpan = (seeds: number[]) => (seeds.length > 1 ? `${seeds[0]}–${seeds[seeds.length - 1]}` : String(seeds[0]));
export const pValue = (value: number) => (value < 0.001 ? '< 0.001' : value.toFixed(3));
