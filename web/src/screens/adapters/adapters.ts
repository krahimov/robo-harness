/** What each connection accepts and how to set it up. The status, names and descriptions come from the backend. */
import type { Bootstrap } from '../../types';

export type Adapter = Bootstrap['adapters'][number] & { supports_language?: boolean };
export type Fact = { label: string; value: string; state: 'yes' | 'no' | 'open' };
export type Setting = { name: string; note: string };

/** Facts the status answer does not carry: which variables the backend reads, how it decides the adapter is ready, and what it refuses. */
const GUIDE: Record<string, { env?: Setting[]; ready?: string; steps?: string; context?: string; language?: Fact; sees?: string; limits?: string[] }> = {
  astra: { ready: 'A saved Codex login was found on the backend machine. Model calls count toward that subscription.', context: 'none to 4', language: { label: 'Instruction', value: 'read', state: 'yes' }, sees: 'First camera image and simulator state', limits: ['Franka Panda scenes only.', 'It writes a motion program from simulator state. It is not a learned policy.'] },
  replay: { ready: 'Built in. Nothing to connect.', context: 'at least 1', language: { label: 'Instruction', value: 'ignored', state: 'no' }, sees: 'Start position only', limits: ['A baseline: it plays recorded commands back. It is not learning and not in-context learning.'] },
  policy_v2: { env: [{ name: 'STUDIO_POLICY_V2_ENDPOINT', note: 'address of your server' }, { name: 'STUDIO_POLICY_V2_TOKEN', note: 'optional' }], ready: 'The server answers GET /capabilities with the robot-harness-v2 protocol.' },
  hybrid_v2: { env: [{ name: 'STUDIO_POLICY_V2_ENDPOINT', note: 'shared with Policy v2' }], ready: 'Ready whenever Policy v2 is.', limits: ['The supervisor follows fixed rules. It is not a learned planner, and it changes no weights.'] },
  http: { env: [{ name: 'STUDIO_ROBOT_ENDPOINT', note: 'address of your server' }, { name: 'STUDIO_ROBOT_TOKEN', note: 'optional' }], steps: 'Run a server that implements the robot-harness-v1 contract and set its address.', ready: 'The address is set. The server is not contacted until a run starts.', language: { label: 'Instruction', value: 'sent', state: 'yes' }, sees: 'Simulator state, no cameras', limits: ['It moves the gripper position and opens or closes it. It cannot rotate it.', 'The model cannot end an episode early.'] },
  icrt: { env: [{ name: 'STUDIO_ICRT_ENDPOINT', note: 'only for a worker at another address' }, { name: 'STUDIO_ICRT_TOKEN', note: 'for a worker on another machine' }], ready: 'The worker answers GET /health and has its weights loaded.', context: 'none to 4', sees: 'Side and wrist cameras, joint readings', limits: ['Demonstrations need a wrist camera recording and the same robot as the run.'] },
  mujoco: { ready: 'Runs inside the studio. Nothing to connect.', limits: ['The Cartesian gripper is an idealised grasp: an object sticks when it is close. Franka Panda scenes use simulated finger contact instead.'] },
  vlm: { env: [{ name: 'STUDIO_JUDGE_ENDPOINT', note: 'full address of a chat-completions API' }, { name: 'STUDIO_JUDGE_TOKEN', note: 'optional' }], limits: ['A model judge can be wrong. Its evidence may be sampled, and a person can correct every verdict.'] },
};
export const guideOf = (adapter: Adapter) => GUIDE[adapter.id] ?? {};

type Details = Record<string, unknown>;
/** The hybrid reports the policy it wraps one level down. */
export const reported = (adapter: Adapter): Details => (adapter.details && 'system1' in adapter.details ? (adapter.details.system1 as Details | null) ?? {} : adapter.details ?? {});
export const supervisorOf = (adapter: Adapter) => adapter.details?.supervisor as { detectors: string[]; max_interventions: number } | undefined;

const list = (value: unknown) => (Array.isArray(value) && value.length ? value.map(item => String(item).replaceAll('_', ' ')).join(', ') : null);

export function factsOf(adapter: Adapter): Fact[] {
  if (adapter.type !== 'model') return [];
  const guide = guideOf(adapter), said = reported(adapter);
  const language = said.supports_language ?? adapter.supports_language;
  const cameras = list(said.cameras), sees = guide.sees ?? (cameras ? `Cameras: ${cameras}` : list(said.modalities));
  const most = typeof said.max_demos === 'number' ? said.max_demos : null;
  return [
    { label: 'Demonstrations', value: guide.context ?? (adapter.supports_zero_demo ? `none${most !== null ? ` to ${most}` : ' or more'}` : 'at least 1'), state: adapter.supports_zero_demo || guide.context ? 'yes' : 'open' },
    guide.language ?? { label: 'Instruction', value: language === undefined ? 'depends on the server' : language ? 'read' : 'ignored', state: language === undefined ? 'open' : language ? 'yes' : 'no' },
    { label: 'Observes', value: sees ?? 'depends on the server', state: sees ? 'yes' : 'open' },
    { label: 'Compare context', value: adapter.supports_comparisons === false ? 'not available' : 'available', state: adapter.supports_comparisons === false ? 'no' : 'yes' },
  ];
}

const PARADIGMS: Record<string, string> = { 'zero-shot': 'Zero-shot', 'in-context': 'In-context', 'fine-tuned': 'Fine-tuned', hybrid: 'Hybrid', 'agent-program': 'Agent-written program' };
const paradigmName = (value: unknown) => (typeof value === 'string' ? PARADIGMS[value] ?? value : null);
const SPACES: Record<string, string> = { eef_abs: 'Absolute gripper pose', eef_delta: 'Gripper pose change per step' };
/** A run through the hybrid is recorded as hybrid, whatever policy it wraps. */
export const paradigmOf = (adapter: Adapter) => (adapter.ready && supervisorOf(adapter) ? 'Hybrid' : paradigmName(reported(adapter).paradigm));
/** Only what the connected server reported about itself. */
export function reportedRows(adapter: Adapter): [string, string, boolean?][] {
  const wraps = !!supervisorOf(adapter), said = reported(adapter), rows: [string, unknown, boolean?][] = [
    [wraps ? 'Wrapped model' : 'Model', said.model], [wraps ? 'Wrapped paradigm' : 'Paradigm', paradigmName(said.paradigm)], ['Weights', said.fixed_weights === undefined || said.fixed_weights === null ? null : said.fixed_weights ? 'fixed' : 'changed by training'],
    ['Action space', typeof said.action_space === 'string' ? SPACES[said.action_space] ?? said.action_space : null],
    ['Action chunk', said.action_chunk_size ? `${said.action_chunk_size} steps${said.execute_steps ? `, ${said.execute_steps} sent before planning again` : ''}` : null],
    ['Rate', said.frequency ? `${said.frequency} Hz` : null], ['Context frames', said.max_context_frames], ['Can end an episode', said.supports_termination === undefined ? null : said.supports_termination ? 'yes' : 'no'],
    ['Device', said.device], ['Parameters', typeof said.parameters === 'number' ? said.parameters.toLocaleString('en-US') : null], ['Weight hash', said.policy_sha256, true],
  ];
  return rows.filter((row): row is [string, string, boolean?] => row[1] !== null && row[1] !== undefined && row[1] !== '').map(([label, value, hash]) => [label, String(value), hash]);
}
