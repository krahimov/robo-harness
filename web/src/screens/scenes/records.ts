/** Scene records as the library reads them: one light row per scene, grouped by the scene it was revised from. */
import type { AuthoredScene } from '../../types';
import { embodimentName, humanize, modelName } from '../../ui/format';
import { distinct } from '../../workbench/model';

type Writes = { ok: boolean; error?: string; detected?: boolean; steps?: number; total_steps?: number; channels?: string[]; bodies?: string[]; model_mutated?: boolean; stopped_early?: string | null };
type Penetration = { ok: boolean; error?: string; limit_m?: number; sustain_s?: number; pairs?: number; frames_checked?: number; checked_until_t?: number; complete?: boolean; max_excess_m?: number; max_brief_m?: number; violation_count?: number };
export type SceneRecord = AuthoredScene & { builds?: number; usage?: { input_tokens?: number; output_tokens?: number }; verification?: AuthoredScene['verification'] & { summary?: string; physics?: { writes?: Writes; penetration?: Penetration } } };

export type Verdict = 'pass' | 'fail' | 'review' | 'none';
export type Audit = 'clean' | 'overlap' | 'writes' | 'unknown' | null;
export type SceneRow = {
  id: string; record: SceneRecord; name: string; createdAt: string; status: AuthoredScene['status']; verdict: Verdict;
  model: string; modelLabel: string; robot: string; checks: { id: string; status: string }[]; passed: number; audit: Audit;
  length: { frames: number; seconds: number } | null; root: string; revision: number; revisions: number; search: string;
};

export const PHYSICS = ['physics_actuators_only', 'physics_no_penetration'];
/** Checks the studio measures on every scene. `originOf` says where the others come from. */
export const HARNESS = ['simulation_stable', 'motion_executed', ...PHYSICS];

const ROBOTS: Record<string, string> = { franka_emika_panda: 'Franka Panda', unitree_g1: 'Unitree G1', unitree_go2: 'Unitree Go2' };
const NAMED = new Set(['cartesian-gripper-v1', 'franka-panda-v1', 'franka-freeform-v1', 'unitree-g1-humanoid-v1', 'unitree-go2-quadruped-v1']);
export const OWN_ROBOT = 'Built in the scene', NO_ROBOT = 'Not recorded';
/** Most scenes share one open world kind, so the robot is read from the model the scene's code loads. */
function robotOf(scene: SceneRecord): string {
  const code = scene.spec?.code;
  const loaded = [...new Set([...(code ?? '').matchAll(/load_robot_xml\(\s*['"]([\w-]+)['"]/g)].map(match => ROBOTS[match[1]] ?? humanize(match[1])))];
  if (loaded.length) return loaded.join(' + ');
  if (scene.embodiment && NAMED.has(scene.embodiment)) return embodimentName(scene.embodiment).replace(', code world', '');
  return code ? OWN_ROBOT : NO_ROBOT;
}

const STUDIO_CHECKS: Record<string, string> = { simulation_stable: 'Simulation stays stable', motion_executed: 'Something moves', physics_actuators_only: 'Only actuators cause motion', physics_no_penetration: 'No shape passes into another' };
export const checkLabel = (id: string) => STUDIO_CHECKS[id] ?? humanize(id.replace(/#(\d+)$/, ' ($1)'));

function auditOf(checks: { id: string; status: string }[]): Audit {
  const found = PHYSICS.map(id => checks.find(check => check.id === id)?.status);
  if (!found[0] && !found[1]) return null;
  return found[0] === 'fail' ? 'writes' : found[1] === 'fail' ? 'overlap' : found.every(status => status === 'pass') ? 'clean' : 'unknown';
}

/** The runner's own summary names the frames and seconds it simulated. Scenes measured another way show their length once opened. */
function lengthOf(scene: SceneRecord) {
  const match = scene.verification?.summary?.match(/(\d+) frames[ ,(]+([\d.]+) ?s/);
  return match ? { frames: +match[1], seconds: +match[2] } : null;
}

/** Scenes that no model wrote, by how they were made. */
const MADE: Record<string, string> = { template: 'Built-in template', manual: 'Edited by hand', imported: 'Imported' };
export function toRows(scenes: SceneRecord[]): SceneRow[] {
  const groups = new Map<string, SceneRecord[]>();
  for (const scene of scenes) { const root = scene.root_id || scene.id; groups.set(root, [...(groups.get(root) ?? []), scene]); }
  for (const group of groups.values()) group.sort((a, b) => a.created_at.localeCompare(b.created_at));
  return scenes.map(record => {
    const root = record.root_id || record.id, group = groups.get(root)!;
    const checks = distinct(record.verification?.outcomes ?? []).map(({ id, status }) => ({ id, status }));
    const status = record.verification?.status;
    const modelLabel = record.model ? modelName(record.model) : MADE[record.source ?? ''] ?? 'Not recorded';
    const robot = robotOf(record);
    return {
      id: record.id, record, name: record.name, createdAt: record.created_at, status: record.status, verdict: !status ? 'none' : status === 'pass' || status === 'fail' ? status : 'review',
      model: record.model ?? record.source ?? 'unknown', modelLabel, robot, checks, passed: checks.filter(check => check.status === 'pass').length, audit: auditOf(checks), length: lengthOf(record),
      root, revision: group.indexOf(record) + 1, revisions: group.length,
      search: [record.name, record.prompt, record.error, modelLabel, robot, record.id, ...checks.filter(check => check.status !== 'pass').map(check => `${check.id} ${checkLabel(check.id)}`)].join('\n').toLowerCase(),
    };
  });
}

export type Filters = { text: string; status: string; verdict: Verdict | 'any'; model: string; robot: string };
export const NO_FILTERS: Filters = { text: '', status: 'all', verdict: 'any', model: 'any', robot: 'any' };
/** Every word has to occur; words in double quotes stay together. */
const wordsOf = (text: string) => [...text.toLowerCase().matchAll(/"([^"]+)"|[^\s"]+/g)].map(match => match[1] ?? match[0]);
export const matches = (row: SceneRow, filters: Filters, ignore?: keyof Filters) =>
  (ignore === 'status' || filters.status === 'all' || row.status === filters.status) && (ignore === 'verdict' || filters.verdict === 'any' || row.verdict === filters.verdict)
  && (ignore === 'model' || filters.model === 'any' || row.model === filters.model) && (ignore === 'robot' || filters.robot === 'any' || row.robot === filters.robot)
  && (ignore === 'text' || wordsOf(filters.text).every(word => row.search.includes(word)));

export type Sort = 'newest' | 'oldest' | 'name';
/** Groups in the chosen order; inside a group the first scene leads and its revisions follow. */
export function arrange(rows: SceneRow[], sort: Sort): SceneRow[] {
  const groups = new Map<string, SceneRow[]>();
  for (const row of rows) groups.set(row.root, [...(groups.get(row.root) ?? []), row]);
  const newest = (group: SceneRow[]) => group.reduce((last, row) => (row.createdAt > last ? row.createdAt : last), '');
  const ordered = [...groups.values()].map(group => ({ rows: group.sort((a, b) => a.revision - b.revision), at: newest(group) }));
  ordered.sort((a, b) => sort === 'name' ? a.rows[0].name.localeCompare(b.rows[0].name) || b.at.localeCompare(a.at) : sort === 'oldest' ? a.at.localeCompare(b.at) : b.at.localeCompare(a.at));
  return ordered.flatMap(group => group.rows);
}

export const isOpen = (status: string) => status === 'queued' || status === 'running';
/** One word for the row: what happened to the scene, then what the checks said. */
export function outcomeOf(row: SceneRow): { status: string; label: string } {
  if (row.status === 'failed') return { status: 'failed', label: 'Failed' };
  if (row.status !== 'ready') return { status: row.status, label: ({ draft: 'Draft', queued: 'Queued', running: 'Building', interrupted: 'Interrupted', cancelled: 'Cancelled' } as Record<string, string>)[row.status] ?? humanize(row.status) };
  return row.verdict === 'pass' ? { status: 'pass', label: 'Checks passed' } : row.verdict === 'fail' ? { status: 'fail', label: 'Checks failed' } : row.verdict === 'review' ? { status: 'unknown', label: 'Checks need review' } : { status: 'pending', label: 'Not checked' };
}
export const AUDIT: Record<Exclude<Audit, null>, { label: string; status: string }> = {
  clean: { label: 'Clean', status: 'pass' }, overlap: { label: 'Overlap', status: 'fail' }, writes: { label: 'State writes', status: 'fail' }, unknown: { label: 'Unknown', status: 'unknown' },
};
/** `Claude Opus 5.5 session timed out. Try a shorter prompt…` -> its first sentence. A dot inside a version number does not end it. */
export const reason = (error: string) => error.split(/\.(?:\s|$)/)[0];
