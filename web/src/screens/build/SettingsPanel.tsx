/** Settings of the next request. They never change a scene that is already built. */
import { useRef, useState, type ReactNode } from 'react';
import { Camera, FileUp, Pencil, Play, Plus, RefreshCw, Save, X } from 'lucide-react';
import { Badge, Button, Checkbox, Field, IconButton, More } from '../../ui';
import { plural } from '../../ui/format';
import type { AuthorProvider, SceneConfig, SceneEmbodiment, TaskSpec } from '../../types';
import { connectionName, isGeneralEmbodiment, PROVIDERS, providerModel, robotChoices, ROBOT_NOTE, withBuilder } from './scene';
import { Examples } from './Conversation';
import { TaskEditor } from './TaskEditor';
import type { SceneStudio } from './useSceneStudio';

const BUILDER_NOTE: Record<SceneConfig['builder'], string> = {
  code: 'The model writes a self-contained Python and MJCF program with closed-loop control, and its own checks. The studio adds a physics audit that the model cannot change.',
  mujoco: 'The model fills in a fixed tabletop schema: boxes, a tray, props and a conveyor. Checks come from a saved task that the model cannot change.',
  blender: 'The tabletop schema, with meshes generated in Blender and separate collision shapes for MuJoCo.',
};
const Section = ({ title, aside, children }: { title: string; aside?: ReactNode; children: ReactNode }) => <section className="bl-section"><header><h3>{title}</h3>{aside}</header>{children}</section>;

export function SettingsPanel({ studio: s, onCamera, onBuilt }: { studio: SceneStudio; onCamera: () => void; onBuilt: () => void }) {
  const mesh = useRef<HTMLInputElement>(null);
  const [editing, setEditing] = useState<TaskSpec>();
  const { config, patchConfig, blocked } = s;
  const blender = s.author?.blender;
  const measure = (index: number, patch: Partial<SceneConfig['measurements'][number]>) => patchConfig({ measurements: config.measurements.map((item, other) => (other === index ? { ...item, ...patch } : item)) });
  const chooseTask = (id: string) => { const task = s.tasks.find(item => item.id === id); const builder = task?.suggested_builder === 'blender' && !blender?.configured ? undefined : task?.suggested_builder; patchConfig({ taskId: id, ...(builder && { builder }), ...(task?.suggested_scene?.embodiment && { embodiment: task.suggested_scene.embodiment }) }); };
  return (
    <div className="bl-settings">
      <Section title="Next request">
        <p className="hint">These settings go with the next request. A scene that is already built keeps its own.</p>
        <Field label="Scene name"><input value={config.name} disabled={blocked} maxLength={100} onChange={event => patchConfig({ name: event.target.value })} /></Field>
        <Field label="Builder" hint={config.builder === 'mujoco' && isGeneralEmbodiment(config.embodiment) ? 'This scene was made in an older world format. A follow-up is written as Python and MJCF.' : BUILDER_NOTE[config.builder]}>
          <select value={config.builder} disabled={blocked} onChange={event => patchConfig(withBuilder(config, event.target.value as SceneConfig['builder']))}>
            <option value="code">Code scene, Python and MJCF</option><option value="mujoco">Tabletop scene, fixed schema</option><option value="blender" disabled={!blender?.configured}>Tabletop scene with Blender{blender?.configured ? '' : ' (not installed)'}</option>
          </select>
        </Field>
        <Field label="Robot" hint={ROBOT_NOTE[config.embodiment]}><select value={config.embodiment} disabled={blocked} onChange={event => patchConfig({ embodiment: event.target.value as SceneEmbodiment })}>{robotChoices(config).map(robot => <option key={robot.id} value={robot.id}>{robot.label}</option>)}</select></Field>
      </Section>

      <Section title="Author model" aside={<Button size="sm" icon={RefreshCw} busy={s.busy === 'connection'} disabled={blocked} onClick={() => void s.refreshConnection()}>Check</Button>}>
        <ul className="bl-authors" role="radiogroup" aria-label="Author model">{PROVIDERS.map((id: AuthorProvider) => {
          const provider = s.author?.providers.find(item => item.id === id);
          return <li key={id}><label><input type="radio" name="author-model" value={id} checked={config.provider === id} disabled={blocked} onChange={() => patchConfig({ provider: id })} /><span className="grow"><strong>{providerModel(s.author, id)}</strong><small>{connectionName(id)}</small></span><Badge tone={provider?.configured ? 'pass' : 'neutral'} dot={provider?.configured}>{!s.author ? 'Checking' : provider?.configured ? 'Connected' : 'Not connected'}</Badge></label></li>;
        })}</ul>
        {s.connection && <p className="hint">{s.connection.message}</p>}
      </Section>

      <Section title="Task requirements">
        {s.usesCode ? <p className="hint">A code scene brings its own checks, written together with the scene. Choose a tabletop builder to hold the scene to a saved task.</p> : <>
          <Field label="Task"><select value={config.taskId} disabled={blocked} onChange={event => chooseTask(event.target.value)}><option value="">Original block to tray</option>{s.tasks.map(task => <option key={task.id} value={task.id}>{task.name}, v{task.version}</option>)}</select></Field>
          {s.task && <More summary={plural(s.task.requirements.length, 'outcome check')}><div className="stack tight"><p className="hint">{s.task.description}</p><ul className="bl-needs">{s.task.requirements.map(item => <li key={item.id}><strong>{item.label}</strong>{!item.required && <span className="muted"> optional</span>}<p className="hint">{item.definition}</p></li>)}</ul></div></More>}
          <div className="row wrap">{s.task && <Button size="sm" icon={Pencil} disabled={blocked} onClick={() => setEditing(s.task)}>Edit as a new version</Button>}<Button size="sm" icon={Play} busy={s.busy === 'template'} disabled={blocked} title="Simulates the task's supplied motion. No model is called." onClick={async () => { if (await s.template(false)) onBuilt(); }}>Run task example</Button></div>
        </>}
      </Section>

      <Section title="Measurements" aside={<span className="num muted">{config.measurements.length} of 8</span>}>
        <p className="hint">Known sizes from the real workspace give the model a scale.</p>
        {config.measurements.map((item, index) => <div className="bl-measure" key={index}>
          <input className="input" aria-label={`Measurement ${index + 1} name`} placeholder="What it measures" value={item.label} maxLength={120} disabled={blocked} onChange={event => measure(index, { label: event.target.value })} />
          <input className="input" aria-label={`Measurement ${index + 1} value`} type="number" min={0.001} step="any" value={item.value} disabled={blocked} onChange={event => measure(index, { value: Number(event.target.value) })} />
          <select className="input" aria-label={`Measurement ${index + 1} unit`} value={item.unit} disabled={blocked} onChange={event => measure(index, { unit: event.target.value })}><option>cm</option><option>mm</option><option>m</option></select>
          <IconButton size="sm" icon={X} label={`Remove measurement ${index + 1}`} disabled={blocked} onClick={() => patchConfig({ measurements: config.measurements.filter((_, other) => other !== index) })} />
        </div>)}
        <div><Button size="sm" icon={Plus} disabled={blocked || config.measurements.length >= 8} onClick={() => patchConfig({ measurements: [...config.measurements, { label: 'Conveyor width', value: 40, unit: 'cm' }] })}>Add measurement</Button></div>
      </Section>

      <Section title="Meshes" aside={<span className="num muted">{config.assetIds.length} of 4</span>}>
        <p className="hint">Geometry-only OBJ files, up to 256 KiB, 400 vertices and 800 triangles. A mesh becomes a static prop with a convex collision hull.</p>
        {s.assets.map(asset => <Checkbox key={asset.id} checked={config.assetIds.includes(asset.id)} disabled={blocked || (!config.assetIds.includes(asset.id) && config.assetIds.length >= 4)} onChange={on => patchConfig({ assetIds: on ? [...config.assetIds, asset.id] : config.assetIds.filter(id => id !== asset.id) })}>{asset.name}<small className="bl-sub num">{asset.vertex_count} vertices, {asset.face_count} triangles</small></Checkbox>)}
        <div><Button size="sm" icon={FileUp} busy={s.busy === 'mesh'} disabled={blocked} onClick={() => mesh.current?.click()}>Import OBJ</Button></div>
        <input type="file" ref={mesh} accept=".obj" hidden onChange={event => { const file = event.target.files?.[0]; if (file) void s.uploadMesh(file); event.target.value = ''; }} />
      </Section>

      <Section title="Reference photos" aside={<span className="num muted">{config.imageIds.length} of {s.author?.max_images ?? 4}</span>}>
        {s.references.length > 0 && <ul className="bl-library">{s.references.map(photo => { const attached = config.imageIds.includes(photo.id); return <li key={photo.id}><button type="button" aria-pressed={attached} aria-label={(attached ? 'Remove ' : 'Attach ') + photo.name} title={photo.name} disabled={blocked || (!attached && config.imageIds.length >= (s.author?.max_images ?? 4))} onClick={() => patchConfig({ imageIds: attached ? config.imageIds.filter(id => id !== photo.id) : [...config.imageIds, photo.id] })}><img src={photo.url} alt="" loading="lazy" /></button></li>; })}</ul>}
        <div><Button size="sm" icon={Camera} disabled={blocked || config.imageIds.length >= (s.author?.max_images ?? 4)} onClick={onCamera}>Take a photo</Button></div>
        <p className="hint">Photos are stored on this machine. Sending a request shares the attached photos with the chosen author model.</p>
      </Section>

      <Section title="Save for later">
        <p className="hint">Keeps the typed request with these settings, without sending it.</p>
        <div><Button size="sm" icon={Save} busy={s.busy === 'draft'} disabled={blocked || s.prompt.trim().length < 3} title={s.prompt.trim().length < 3 ? 'Type a request first' : undefined} onClick={() => void s.perform('draft', async () => { await s.saveDraft(); s.notify('Draft saved.'); })}>Save request as draft</Button></div>
      </Section>

      {s.current && <Section title="Code examples"><Examples studio={s} onRun={onBuilt} /></Section>}
      {editing && <TaskEditor task={editing} onClose={() => setEditing(undefined)} onSave={task => { s.addTask(task); setEditing(undefined); }} />}
    </div>
  );
}
