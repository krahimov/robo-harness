/** Demonstration records, their labels, and reading the two file kinds the library accepts. */
import { api, type Artifact, type Demo } from '../../types';
import { humanize } from '../../ui/format';
import { hasGripper } from '../../workbench/model';

/** Where a demonstration came from decides which of these the server stored. */
export type DemoRecord = Demo & { source_scene_id?: string; source_episode_id?: string; author_model?: string | null };

const SOURCES: Record<string, string> = { scripted: 'Scripted', keyframes: 'Keyframes', imported: 'Imported', rollout: 'Accepted attempt', scene_author: 'Authored scene', template: 'Template scene' };
export const sourceName = (source: string) => SOURCES[source] ?? humanize(source);

/** The stored profile is the speed of the gripper pose, which only the studio's own simulators measure. */
export const profileOf = (demo: Demo) => (demo.motion_profile && hasGripper({ embodiment: demo.embodiment } as Parameters<typeof hasGripper>[0]) ? demo.motion_profile : undefined);

export type Moment = { t: number; text: string };
/** Events that are in the recorded states: gripper commands, grasps, and when an object starts to move or is highest. */
export function momentsOf({ frames }: Artifact): Moment[] {
  const found: Moment[] = [], ids = Object.keys(frames[0]?.objects ?? {}), gripper = hasGripper(frames[0]);
  if (gripper) for (let index = 1; index < frames.length; index++) {
    const before = frames[index - 1], now = frames[index];
    if (now.closed !== before.closed) found.push({ t: now.t, text: now.closed ? 'Gripper told to close' : 'Gripper told to open' });
    for (const id of ids) { const held = now.objects?.[id]?.attached; if (held !== before.objects?.[id]?.attached) found.push({ t: now.t, text: `${humanize(id)} ${held ? 'is held' : 'is let go'}` }); }
  }
  for (const id of ids) {
    const start = frames[0].objects![id].position;
    const moving = frames.find(frame => { const at = frame.objects?.[id]?.position; return at && Math.hypot(at[0] - start[0], at[1] - start[1], at[2] - start[2]) > 0.005; });
    if (!moving) continue;
    if (!gripper) found.push({ t: moving.t, text: `${humanize(id)} starts to move` });
    const top = frames.reduce((best, frame) => ((frame.objects?.[id]?.position[2] ?? -Infinity) > best.objects![id].position[2] ? frame : best), frames[0]);
    const rise = (top.objects![id].position[2] - start[2]) * 1000;
    if (rise > 10) found.push({ t: top.t, text: `${humanize(id)} is highest, ${Math.round(rise)} mm above its start` });
  }
  return found.sort((a, b) => a.t - b.t);
}

export async function importDemo(file: File): Promise<string> {
  if (file.size > 5_000_000) throw new Error('A demonstration JSON must be smaller than 5 MB.');
  let body: unknown;
  try { body = JSON.parse(await file.text()); } catch { throw new Error(`${file.name} is not valid JSON.`); }
  return (await api<Demo>('/demos/import', body)).id;
}

export async function importSkillPack(file: File): Promise<string | undefined> {
  if (file.size > 32_000_000) throw new Error('A Skill Pack ZIP must be smaller than 32 MB.');
  const bytes = new Uint8Array(await file.arrayBuffer());
  let text = '';
  for (let index = 0; index < bytes.length; index += 0x8000) text += String.fromCharCode(...bytes.subarray(index, index + 0x8000));
  return (await api<{ demo_ids: string[] }>('/skill-packs/import', { data_base64: btoa(text) })).demo_ids[0];
}
