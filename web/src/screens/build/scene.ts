/** What an authored scene record says about itself, in the words the builder uses. */
import type { AuthoredScene, AuthorProvider, AuthorStatus, SceneConfig, SceneEmbodiment } from '../../types';
import { statusLabel, statusTone, type Tone } from '../../ui';
import { embodimentName, humanize, modelName } from '../../ui/format';

export type PhysicsReport = {
  writes?: { ok: boolean; error?: string; steps?: number; total_steps?: number; first_t?: number | null; bodies?: string[]; joints?: string[]; model_mutated?: boolean };
  penetration?: {
    ok: boolean; error?: string; limit_m?: number; sustain_s?: number; pairs?: number; frames?: number; frames_checked?: number; max_excess_m?: number; max_brief_m?: number; violation_count?: number;
    violations?: { a: string; b: string; depth_m: number; t: number; longest_s: number }[];
  };
};
/** Fields the server stores that the shared type does not list yet. */
export type SceneRecord = AuthoredScene & {
  demo_id?: string; started_at?: string; finished_at?: string; builds?: number | null; usage?: { input_tokens?: number; output_tokens?: number } | null;
  verification?: { summary?: string; physics?: PhysicsReport };
};

export const activeScene = (scene?: SceneRecord) => !!scene && ['queued', 'running'].includes(scene.status);
export const stoppedScene = (scene?: SceneRecord) => !!scene && ['failed', 'interrupted', 'cancelled'].includes(scene.status);

const CODE_WORLDS = new Set<string>(['code-world-v1', 'unitree-g1-humanoid-v1', 'unitree-go2-quadruped-v1', 'franka-freeform-v1', 'general-world-v1']);
/** Robots that only exist in free-form worlds. The other two belong to the tabletop schema. */
export const isGeneralEmbodiment = (embodiment?: string) => CODE_WORLDS.has(embodiment ?? '');

const ROBOTS: Record<'code' | 'tabletop', SceneEmbodiment[]> = {
  code: ['code-world-v1', 'franka-freeform-v1', 'unitree-g1-humanoid-v1', 'unitree-go2-quadruped-v1'],
  tabletop: ['franka-panda-v1', 'cartesian-gripper-v1'],
};
const ROBOT_LABEL: Partial<Record<SceneEmbodiment, string>> = {
  'code-world-v1': 'Any robot', 'general-world-v1': 'General world', 'franka-freeform-v1': 'Franka Panda', 'unitree-g1-humanoid-v1': 'Unitree G1', 'unitree-go2-quadruped-v1': 'Unitree Go2',
  'franka-panda-v1': 'Franka Panda', 'cartesian-gripper-v1': 'Cartesian gripper',
};
/** What choosing this robot means, where the name does not say it. */
export const ROBOT_NOTE: Partial<Record<SceneEmbodiment, string>> = {
  'code-world-v1': 'The model picks or builds the robot or mechanism that the request describes.', 'general-world-v1': 'The model picks or builds the robot that the request describes.',
  'franka-panda-v1': 'Seven joints, simulated two-finger contact.', 'cartesian-gripper-v1': 'An idealised grasp: an object sticks when the gripper closes near it.',
};
/** The robots a builder can simulate, and always the one that is chosen now. */
export function robotChoices(config: SceneConfig): { id: SceneEmbodiment; label: string }[] {
  const ids = ROBOTS[config.builder === 'code' ? 'code' : 'tabletop'];
  return [...ids, ...(ids.includes(config.embodiment) ? [] : [config.embodiment])].map(id => ({ id, label: ROBOT_LABEL[id] ?? embodimentName(id) }));
}
/** A robot belongs to one kind of builder, so changing the builder may have to change the robot. */
export function withBuilder(config: SceneConfig, builder: SceneConfig['builder']): Partial<SceneConfig> {
  const ids = ROBOTS[builder === 'code' ? 'code' : 'tabletop'];
  if (ids.includes(config.embodiment) || (builder === 'code' && isGeneralEmbodiment(config.embodiment))) return { builder };
  const franka = config.embodiment.startsWith('franka');
  return { builder, embodiment: builder === 'code' ? (franka ? 'franka-freeform-v1' : 'code-world-v1') : 'franka-panda-v1' };
}

export const builderName = (scene: SceneRecord) => (scene.builder === 'code' ? 'Python and MJCF' : scene.builder === 'blender' ? 'Blender and MuJoCo' : 'Tabletop schema');

export const providerModel = (status: AuthorStatus | undefined, id: AuthorProvider) => modelName(status?.providers.find(item => item.id === id)?.model ?? (id === 'claude' ? 'claude-opus-5-5' : status?.model ?? 'gpt-6-astra'));
const CONNECTION: Record<AuthorProvider, string> = { claude: 'Claude Code', codex: 'Codex', openai: 'OpenAI API' };
export const connectionName = (id: AuthorProvider) => CONNECTION[id];
export const PROVIDERS: AuthorProvider[] = ['claude', 'codex', 'openai'];

/** Short enough to stay readable in the composer. */
export const authorOption = (status: AuthorStatus | undefined, id: AuthorProvider) => providerModel(status, id) + (id === 'openai' ? ', API' : '');

/** Who answered a request: the model the server recorded, or the studio when no model was called. */
export const authorName = (scene: SceneRecord) => (scene.model && (scene.source === 'claude' || scene.source === 'astra') ? modelName(scene.model) : scene.source === 'claude' ? 'Claude' : scene.source === 'astra' ? 'GPT Astra' : 'Studio');
export const requestName = (scene: SceneRecord) => (scene.source === 'manual' ? 'Your edit' : scene.source === 'template' ? 'Built-in example' : scene.source === 'imported' ? 'Imported package' : 'You');

/** Where the checks of a scene come from, apart from the physics checks the studio adds to all of them. */
export const originOf = (scene: SceneRecord) => (scene.builder === 'code' ? (scene.source === 'template' ? 'part of the example' : 'written by the scene’s author') : scene.task_id ? 'from the saved task' : 'built into the studio');

/** One badge for a scene: what it is doing, or how its checks ended. `ready` alone would hide a failed check. */
export function sceneState(scene: SceneRecord): { tone: Tone; label: string } {
  if (scene.status === 'running') return { tone: 'run', label: 'Building' };
  if (scene.status !== 'ready') return { tone: statusTone(scene.status), label: statusLabel(scene.status) };
  const verdict = scene.verification?.status;
  if (verdict === 'pass') return { tone: 'pass', label: 'Checks passed' };
  if (verdict === 'fail') return { tone: 'fail', label: 'Checks failed' };
  return verdict ? { tone: 'warn', label: 'Checks need review' } : { tone: 'neutral', label: 'Not checked' };
}

/** The server labels some checks with capitals on every word. The studio writes them as sentences. */
export const checkLabel = (id: string, label: string) => (label.toLowerCase() === id.replaceAll('_', ' ').toLowerCase() ? humanize(id.toLowerCase()) : label[0].toUpperCase() + label.slice(1));

/** Every built revision that shares a root, oldest first. Drafts are not revisions until they are sent. */
export function familyOf(scene: SceneRecord, scenes: SceneRecord[]): SceneRecord[] {
  const root = scene.root_id ?? scene.id;
  const members = scenes.filter(item => (item.root_id ?? item.id) === root && item.status !== 'draft');
  return (members.some(item => item.id === scene.id) || scene.status === 'draft' ? members : [...members, scene]).sort((a, b) => a.created_at.localeCompare(b.created_at));
}

export type Step = { message: string; seconds?: number };
const HEARTBEAT = /^(.*?)…?\s*\((\d+)\s?s\)$/;
/** The server repeats a line every 15 seconds while a model writes. Those repeats become one step with its last duration. */
export function stepsOf(progress: { message: string }[]): Step[] {
  const steps: Step[] = [];
  for (const { message } of progress) {
    const beat = message.match(HEARTBEAT);
    const last = steps[steps.length - 1];
    if (!beat) { steps.push({ message }); continue; }
    const seconds = Number(beat[2]);
    if (last?.seconds !== undefined && last.message === beat[1] && seconds > last.seconds) last.seconds = seconds; else steps.push({ message: beat[1], seconds });
  }
  return steps;
}
/** `attempt 2/5` as the server last reported it. */
export function attemptOf(progress: { message: string }[]): { at: number; of: number } | null {
  for (let index = progress.length - 1; index >= 0; index--) { const found = progress[index].message.match(/attempt (\d+)\/(\d+)/i); if (found) return { at: +found[1], of: +found[2] }; }
  return null;
}

export const EXAMPLES: { embodiment: SceneEmbodiment; name: string; note: string }[] = [
  { embodiment: 'franka-freeform-v1', name: 'Franka pick and place', note: 'Grasps a cube by finger contact and places it in a bin' },
  { embodiment: 'unitree-g1-humanoid-v1', name: 'Unitree G1 humanoid', note: 'Waves, then pushes a crate along a bench' },
  { embodiment: 'unitree-go2-quadruped-v1', name: 'Unitree Go2 quadruped', note: 'Torque-controlled bow and trot' },
];
