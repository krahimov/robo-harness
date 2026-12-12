/** What was verified on this recording, by whom, and where the scene came from. */
import { useState, type ReactNode } from 'react';
import { Download } from 'lucide-react';
import { Button, Card, Empty, Hash, More, Notice, Segmented, StatusGlyph } from '../../ui';
import { dateTime, duration, embodimentName, integer, modelName, tidyNumbers } from '../../ui/format';
import { to } from '../../shell/router';
import type { Workbench } from '../../workbench/model';
import { ChecksCard } from '../../workbench/Readouts';
import { activeScene, builderName, type SceneRecord } from './scene';
import type { RenderPreset, SceneStudio } from './useSceneStudio';

const PHYSICS = 'physics_';
const Line = ({ label, children }: { label: ReactNode; children: ReactNode }) => <div className="line"><dt>{label}</dt><dd>{children}</dd></div>;

export function ChecksPanel({ studio: s, wb, onCode }: { studio: SceneStudio; wb: Workbench; onCode: () => void }) {
  const scene = s.current;
  if (!scene) return <Empty compact title="Nothing to check yet">Build a scene or open an example. Its measured checks appear here.</Empty>;
  if (!scene.verification) return <Empty compact title={activeScene(scene) ? 'Checks run after the build' : 'No checks on this record'}>{activeScene(scene) ? 'Every attempt is simulated and checked before the next one starts.' : 'This request has no recording, so nothing was measured.'}</Empty>;
  const physics = wb.checks.filter(check => check.id.startsWith(PHYSICS));
  const task = wb.checks.filter(check => !check.id.startsWith(PHYSICS));
  const passed = task.filter(check => check.status === 'pass').length;
  const origin = scene.builder === 'code' ? (scene.source === 'template' ? 'part of the example' : 'written with the scene by its author') : isSavedTask(scene) ? 'from the saved task' : 'built into the studio';
  return <>
    <ChecksCard wb={{ ...wb, checks: task }} sub={`${passed} of ${task.length} passed, ${origin}`} />
    <PhysicsCard scene={scene} checks={physics} wb={wb} />
    <Receipt scene={scene} onCode={onCode} studio={s} />
    <BlenderCard studio={s} scene={scene} />
    {scene.package_source?.attachments && <Card className="readout" title="Imported source files" sub={scene.package_source.note}><ul className="stack tight">{Object.entries(scene.package_source.attachments).map(([name, url]) => <li key={name}><a className="row small" href={url} download><Download size={13} /><span className="truncate">{name}</span></a></li>)}</ul></Card>}
  </>;
}
const isSavedTask = (scene: SceneRecord) => !!scene.task_id;

/** Shown only when the audit ran on this recording. */
function PhysicsCard({ scene, checks, wb }: { scene: SceneRecord; checks: Workbench['checks']; wb: Workbench }) {
  const report = scene.verification?.physics;
  if (!report && !checks.length) return null;
  const { writes, penetration: overlap } = report ?? {};
  const status = (id: string) => checks.find(check => check.id === PHYSICS + id)?.status ?? null;
  const problems = checks.filter(check => check.status !== 'pass');
  const millimetres = (value?: number) => (value === undefined ? 'not recorded' : <span className="num">{(value * 1000).toFixed(1)}<span className="unit">mm</span></span>);
  const edge = problems.some(check => check.status === 'fail') ? 'fail' : problems.length ? 'warn' : 'pass';
  return (
    <Card className="readout" title="Physics audit" sub="Measured by the studio. The scene’s author cannot change it." edge={edge}>
      {writes?.ok && <div className="bl-audit"><h4>{status('actuators_only') && <StatusGlyph status={status('actuators_only')!} size={14} />}Moves only through actuators</h4><dl><Line label="Steps that wrote state"><span className="num">{integer(writes.steps)} of {integer(writes.total_steps)}</span></Line></dl></div>}
      {overlap?.ok && <div className="bl-audit"><h4>{status('no_penetration') && <StatusGlyph status={status('no_penetration')!} size={14} />}Shapes stay out of each other</h4><dl>
        {/* Pairs under the limit are not measured further, so zero means "none above the limit", not "touching exactly". */}
        <Line label="Deepest overlap">{overlap.max_excess_m === 0 && overlap.limit_m ? <>below {millimetres(overlap.limit_m)}</> : millimetres(overlap.max_excess_m)}</Line>
        <Line label={`Limit when held ${overlap.sustain_s ?? 0.1} s`}>{millimetres(overlap.limit_m)}</Line>
        <Line label="Shape pairs checked"><span className="num">{integer(overlap.pairs)}</span></Line>
        <Line label="Frames checked"><span className="num">{integer(overlap.frames_checked)} of {integer(overlap.frames)}</span></Line>
      </dl>
        {!!overlap.max_brief_m && !overlap.violation_count && <p className="hint">That overlap was a brief impact, which the audit allows.</p>}
        {!!overlap.violations?.length && <ul className="bl-hits">{overlap.violations.map((hit, index) => <li key={index}><span className="grow">{hit.a} into {hit.b}</span><span className="num">{(hit.depth_m * 1000).toFixed(1)}<span className="unit">mm</span></span><button type="button" className="stamp num" aria-label={`Go to ${hit.t.toFixed(2)} seconds`} onClick={() => wb.playback.seekTime(hit.t)}>{hit.t.toFixed(2)} s</button></li>)}</ul>}
      </div>}
      {problems.map(check => <p key={check.id} className="hint">{tidyNumbers(check.explanation)}</p>)}
    </Card>
  );
}

function Receipt({ scene, studio: s, onCode }: { scene: SceneRecord; studio: SceneStudio; onCode: () => void }) {
  const spent = scene.started_at && scene.finished_at ? (Date.parse(scene.finished_at) - Date.parse(scene.started_at)) / 1000 : null;
  const modelled = scene.source === 'claude' || scene.source === 'astra';
  return (
    <Card className="readout" title="Scene record">
      {scene.spec?.description && <p className="bl-text">{scene.spec.description}</p>}
      <dl>
        <Line label="Robot">{embodimentName(scene.embodiment)}</Line>
        <Line label="Built with">{builderName(scene)}</Line>
        <Line label="Author">{modelled ? (scene.model ? modelName(scene.model) : 'not recorded') : 'No model called'}</Line>
        {!!scene.builds && <Line label="Build attempts"><span className="num">{scene.builds}</span></Line>}
        {spent !== null && <Line label="Build time"><span className="num">{duration(spent)}</span></Line>}
        {scene.usage?.output_tokens !== undefined && <Line label="Output tokens"><span className="num">{integer(scene.usage.output_tokens)}</span></Line>}
        {!scene.verification?.physics && <Line label="Physics audit">not recorded</Line>}
        <Line label="Created"><span className="num">{dateTime(scene.created_at)}</span></Line>
        <Line label="Scene ID"><Hash value={scene.id} /></Line>
      </dl>
      {!!scene.spec?.assumptions.length && <More summary={`Assumptions (${scene.spec.assumptions.length})`}><ul className="bl-notes">{scene.spec.assumptions.map((item, index) => <li key={index}>{item}</li>)}</ul></More>}
      <div className="bl-links">
        {scene.builder === 'code' && s.ready && <a href={to('teach', 'new', scene.id)}>Use as teacher for a student</a>}
        {scene.builder === 'code' && scene.spec?.code && <button type="button" onClick={onCode}>Read the code</button>}
        <a href={to('runs', 'scene', scene.id)}>Evidence trail</a>
      </div>
    </Card>
  );
}

const PRESETS: { id: RenderPreset; label: string }[] = [{ id: 'studio', label: 'Studio' }, { id: 'warm_factory', label: 'Warm' }, { id: 'cool_lab', label: 'Cool' }, { id: 'randomized', label: 'Random' }];
/** The Blender build of a scene, and photo-like frames of its recording when Blender is installed. */
function BlenderCard({ studio: s, scene }: { studio: SceneStudio; scene: SceneRecord }) {
  const [preset, setPreset] = useState<RenderPreset>('studio');
  const build = scene.blender, worker = s.author?.blender, frames = s.trajectoryRender;
  if (!build && !worker?.configured) return null;
  return (
    <Card className="readout" title="Blender" sub={build ? 'A still of the layout. Motion is in the recording.' : 'Renders of this recording. They do not change its physics.'}>
      {build && <>
        <a href={build.preview_url} target="_blank" rel="noreferrer"><img className="bl-render" src={build.preview_url} alt="Blender render of the layout at the start of the recording" loading="lazy" /></a>
        <dl><Line label="Version"><span className="num">{build.version}</span></Line><Line label="Visual meshes"><span className="num">{build.visual_meshes}</span></Line><Line label="Collision shapes"><span className="num">{build.collision_shapes}</span></Line></dl>
        <div className="bl-links"><a href={build.blend_url} download><Download size={13} />Blender file</a><a href={build.bundle_url} download><Download size={13} />Build bundle</a></div>
      </>}
      {worker?.configured && scene.artifact_id && <div className="stack tight bl-frames">
        <Segmented block size="sm" label="Lighting" items={PRESETS} value={preset} onChange={setPreset} />
        <Button size="sm" busy={s.busy === 'trajectory'} disabled={s.blocked} onClick={() => void s.renderTrajectory(preset)}>Render six frames</Button>
        {frames && <><div className="bl-shots">{frames.frames.flatMap(frame => frames.cameras.map(camera => frame.images[camera] && <img key={frame.index + camera} src={frame.images[camera]} alt={`Recording at ${frame.t.toFixed(2)} seconds, rendered in Blender`} loading="lazy" />))}</div><a className="small" href={frames.bundle_url} download>Download the {frames.frame_count} frames</a></>}
      </div>}
      {build && worker && !worker.configured && <Notice>Blender is not installed on this machine, so new renders cannot be made.</Notice>}
    </Card>
  );
}
