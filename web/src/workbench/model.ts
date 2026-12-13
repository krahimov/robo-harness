/**
 * What a recording can honestly show. Recordings of different scene kinds store different things, and some fields are
 * placeholders in some of them: code-native scenes write `ee` as the first body's position and never set `attached`,
 * `closed` or a measured `extent`. Those are left out here, once, so that no panel can print them.
 */
import { useMemo } from 'react';
import type { Artifact, Frame, TaskSpec } from '../types';
import { useModelLayout, type JointInfo, type ModelLayout } from '../studio/records';
import { humanize, tidyNumbers } from '../ui/format';
import { usePlayback, type Playback } from './usePlayback';

/** The scenes whose gripper pose, grasp state and commanded targets are measured by the studio's own simulators. */
const MEASURED_GRIPPER = new Set(['cartesian-gripper-v1', 'franka-panda-v1']);
export const hasGripper = (frame?: Frame) => !!frame && MEASURED_GRIPPER.has(frame.embodiment ?? 'cartesian-gripper-v1');

export const SERIES_COLORS = ['#93b8ff', '#dc9d66', '#6cbdb5', '#d59bd8', '#e5d16f', '#86caa1', '#f08a7e', '#b4bbb3'];
/** Use the objects' own colours when they can be told apart on a dark chart; otherwise a fixed palette. */
function trackColors(ids: string[], frame?: Frame): string[] {
  const own = ids.map(id => frame?.geoms.find(geom => geom.name === id || geom.name === `${id}_geom` || geom.name === `object_${id}_geom` || geom.name === `object_${id}` || (id === 'cube' && geom.name === 'block'))?.color.slice(0, 3));
  const bright = (color?: number[]) => !!color && 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2] > 0.22;
  const apart = own.every((a, i) => own.every((b, j) => i >= j || (!!a && !!b && Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) > 0.3)));
  return own.every(bright) && apart ? own.map(color => `rgb(${color!.map(part => Math.round(Math.min(1, part * 0.78 + 0.22) * 255)).join(' ')})`) : ids.map((_, index) => SERIES_COLORS[index % SERIES_COLORS.length]);
}
export type ObjectTrack = { id: string; label: string; color: string; points: number[][] };
/** Some older scene records store checks without timestamps. */
export type Outcome = { id: string; status: string; explanation: string; timestamps?: number[] };
export type Check = { id: string; label: string; status: string | null; explanation: string; definition?: string; required: boolean; timestamps: number[] };

/** Some older scenes name two checks alike (`motion_executed` twice). Later ones become `id#2`, as the runner does now, so that neither hides the other. */
export function distinct<T extends { id: string }>(items: T[]): T[] {
  const seen = new Set<string>();
  return items.map(item => { let id = item.id; for (let n = 2; seen.has(id); n++) id = `${item.id}#${n}`; seen.add(id); return id === item.id ? item : { ...item, id }; });
}

export type Workbench = {
  artifact?: Artifact; artifactId?: string; frame?: Frame; playback: Playback; layout?: ModelLayout;
  objects: ObjectTrack[]; gripper: { path: number[][]; commanded: number[][] } | null;
  joints: JointInfo[]; cameras: string[]; task?: TaskSpec; checks: Check[]; zones: { id: string; label: string; bounds: number[] }[];
};

/**
 * Everything the workbench panels read, derived once from a recording.
 * `preview` is a single frame to show when there is no recording, such as a scene variation.
 */
export function useWorkbench({ artifact, artifactId, preview, task, outcomes }: { artifact?: Artifact; artifactId?: string; preview?: Frame; task?: TaskSpec; outcomes?: Outcome[] }): Workbench {
  const playback = usePlayback(artifact);
  const layout = useModelLayout(artifact ? artifactId : undefined);
  const frames = artifact?.frames;
  const spec = artifact?.task ?? task;
  const objects = useMemo<ObjectTrack[]>(() => Object.keys(frames?.[0]?.objects ?? {}).map((id, index, ids) => ({ id, label: humanize(id), color: trackColors(ids, frames![0])[index], points: frames!.map(frame => frame.objects?.[id]?.position ?? []).filter(point => point.length === 3) })), [frames]);
  const gripper = useMemo(() => {
    if (!frames || !hasGripper(frames[0])) return null;
    const commanded = (artifact?.actions ?? []).filter(action => Number.isFinite(action.x) && Number.isFinite(action.y) && Number.isFinite(action.z)).map(action => [action.x!, action.y!, action.z!]);
    return { path: frames.map(frame => frame.ee), commanded };
  }, [frames, artifact]);
  const joints = useMemo(() => (layout?.available ? layout.joints.filter(joint => joint.type === 'hinge' || joint.type === 'slide') : []), [layout]);
  const frame = playback.frame ?? preview;
  const cameras = useMemo(() => Object.keys(frame?.cameras ?? {}), [Object.keys(frame?.cameras ?? {}).join()]); // eslint-disable-line react-hooks/exhaustive-deps
  const checks = useMemo<Check[]>(() => {
    const requirements = distinct(spec?.requirements ?? []);
    const found = new Map(distinct(outcomes ?? []).map(outcome => [outcome.id, outcome]));
    const known = requirements.map(requirement => { const outcome = found.get(requirement.id); found.delete(requirement.id); return { id: requirement.id, label: requirement.label, definition: requirement.definition, required: requirement.required, status: outcome?.status ?? null, explanation: tidyNumbers(outcome?.explanation ?? ''), timestamps: outcome?.timestamps ?? [] }; });
    return [...known, ...[...found.values()].map(outcome => ({ ...outcome, timestamps: outcome.timestamps ?? [], explanation: tidyNumbers(outcome.explanation), label: humanize(outcome.id.replace(/#(\d+)$/, ' ($1)')), required: true }))];
  }, [spec, outcomes]);
  const zones = useMemo(() => {
    const seen = new Map<string, { id: string; label: string; bounds: number[] }>();
    for (const requirement of spec?.requirements ?? []) if (requirement.bounds?.length === 6 && !seen.has(requirement.bounds.join())) seen.set(requirement.bounds.join(), { id: requirement.id, label: requirement.region ? humanize(requirement.region) : 'Placement zone', bounds: requirement.bounds });
    return [...seen.values()];
  }, [spec]);
  return { artifact, artifactId, frame, playback, layout, objects, gripper, joints, cameras, task: spec, checks, zones };
}

export const cameraName = (id: string) => (id === 'robot_view' ? 'Robot camera' : id === 'overview' ? 'Overview camera' : humanize(id));
export const mm = (value: number) => Math.round(value * 1000);
export const jointName = (name: string) => humanize(name.replace(/_joint$/, ''));
