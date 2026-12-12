/** Everything a run needs, in the order it is decided: task, context, model, scene, evaluation. */
import { useMemo, useState, type ReactNode } from 'react';
import { ArrowDown, ArrowUp, Plus, Settings2, X } from 'lucide-react';
import { Badge, Button, Checkbox, Empty, Field, IconButton, Notice } from '../../ui';
import { Sparkline } from '../../ui/charts';
import { adapterName, humanize } from '../../ui/format';
import { api, type Frame } from '../../types';
import { judgeOf, MAX_CONTEXT, useContextDemos, useRecords, useStudio, type StressSuite } from '../../studio/store';
import { AuthorDemoDialog } from '../../dialogs/AuthorDemoDialog';
import { JudgeDialog } from '../../dialogs/JudgeDialog';
import { to } from '../../shell/router';

const NOTES: Record<string, string> = {
  replay: 'Replays one selected trajectory. It does not learn, and it ignores the instruction.',
  astra: 'Reads the first cameras, simulator state and up to 16 state/action samples per demonstration, and revises a motion program between attempts. Franka only. Uses your Codex subscription.',
  hybrid_v2: 'A supervisor watches the policy for stalls, slips and clipping, and steps in with bounded recovery moves.',
  policy_v2: 'A policy behind the robot-harness-v2 protocol, with negotiated capabilities, chunked actions and cameras.',
};
const Section = ({ title, aside, children }: { title: string; aside?: ReactNode; children: ReactNode }) => <section className="ws-section"><header><h2>{title}</h2>{aside}</header>{children}</section>;

export function SetupPanel({ onPreview }: { onPreview: () => void }) {
  const data = useRecords();
  const { setup, change, busy, perform, openRecording, showPreview } = useStudio();
  const demos = useContextDemos();
  const [authoring, setAuthoring] = useState(false);
  const [judging, setJudging] = useState(false);
  const { scene, adapter } = setup;
  const astra = adapter === 'astra';
  const judge = judgeOf(data, setup.judgeId);
  const unused = useMemo(() => data.demos.filter(demo => !setup.demoIds.includes(demo.id)), [data.demos, setup.demoIds]);
  const move = (index: number, by: number) => { const next = [...setup.demoIds]; [next[index], next[index + by]] = [next[index + by], next[index]]; change({ demoIds: next }); };
  const suite = (next: StressSuite) => change({ stressSuite: next, episodes: next === 'pen-v1' ? 8 : next === 'general-v1' ? 6 : setup.episodes === 6 ? (astra ? 3 : 4) : setup.episodes });
  return (
    <div className="ws-setup">
      <Section title="Task">
        <Field label="Requirements"><select value={setup.taskId} onChange={event => { const task = data.tasks?.find(item => item.id === event.target.value); change({ taskId: event.target.value, ...(task && { instructions: task.description, name: task.name, ...(task.suggested_scene && { scene: { ...task.suggested_scene, seed: scene.seed } }) }) }); }}><option value="">Original block to tray</option>{data.tasks?.map(task => <option key={task.id} value={task.id}>{task.name}, v{task.version}</option>)}</select></Field>
        <Field label="Instruction for the model"><textarea value={setup.instructions} rows={3} maxLength={4000} onChange={event => change({ instructions: event.target.value })} /></Field>
      </Section>

      <Section title="Demonstrations in context" aside={<span className="num muted">{demos.length} of {MAX_CONTEXT}{demos.length > 0 && ` · ${demos.reduce((sum, demo) => sum + demo.duration, 0).toFixed(1)} s`}</span>}>
        {demos.length ? <ol className="ws-context">{demos.map((demo, index) => (
          <li key={demo.id}>
            <div className="row"><span className="num muted">{index + 1}</span><button type="button" className="truncate grow" title="Show this recording" onClick={() => perform(() => openRecording(demo.artifact_id, demo.name))}>{demo.name}</button>
              <IconButton size="sm" icon={ArrowUp} label="Move demonstration up" disabled={index === 0} onClick={() => move(index, -1)} /><IconButton size="sm" icon={ArrowDown} label="Move demonstration down" disabled={index === demos.length - 1} onClick={() => move(index, 1)} /><IconButton size="sm" icon={X} label="Remove from context" onClick={() => change({ demoIds: setup.demoIds.filter(id => id !== demo.id) })} /></div>
            {demo.motion_profile && <Sparkline values={demo.motion_profile} height={22} who="student" label="Gripper speed over the recording" />}
            <div className="row between small muted"><span>{humanize(demo.source)}, v{demo.version}</span><span className="num">{demo.frames} frames · {demo.duration.toFixed(1)} s</span></div>
          </li>))}</ol>
          : <Empty compact title="No context">{adapter === 'replay' ? 'Trajectory replay needs a demonstration.' : 'The model gets no examples: a zero-demonstration condition.'}</Empty>}
        <div className="row wrap">
          {unused.length > 0 && demos.length < MAX_CONTEXT && <label className="field grow"><span className="sr-only">Add a demonstration</span><select value="" onChange={event => change({ demoIds: [...setup.demoIds, event.target.value] })}><option value="" disabled>Add from the library…</option>{unused.map(demo => <option key={demo.id} value={demo.id}>{demo.name}</option>)}</select></label>}
          <Button size="sm" icon={Plus} onClick={() => setAuthoring(true)}>Author one</Button>
          <a className="small" href={to('demonstrations')}>Open library</a>
        </div>
      </Section>

      <Section title="Model" aside={adapter !== 'replay' && <Badge outline title="Weights do not change during or between these attempts">fixed weights</Badge>}>
        <Field label="Adapter" hint={NOTES[adapter] ?? 'The external model receives the selected demonstrations and the current state.'}><select value={adapter} onChange={event => change({ adapter: event.target.value, ...(event.target.value === 'astra' && { episodes: 3 }) })}>{data.adapters.filter(item => item.type === 'model').map(item => <option key={item.id} value={item.id} disabled={!item.ready}>{item.name}{!item.ready && ' (not connected)'}</option>)}</select></Field>
        {(adapter === 'policy_v2' || adapter === 'hybrid_v2') && <Field label="Context compiler"><select value={setup.contextStrategy} onChange={event => change({ contextStrategy: event.target.value as 'uniform' | 'contact_aware' })}><option value="uniform">Uniform frame sampling</option><option value="contact_aware">Contact-aware keyframes</option></select></Field>}
        {astra && scene.embodiment !== 'franka-panda-v1' && <Notice tone="warn">{adapterName(adapter)} needs a Franka scene.</Notice>}
      </Section>

      <Section title="Scene variation">
        <Field label="Primary box position" value={`±${Math.round(scene.variation * 100)} cm`}><input type="range" min={0} max={0.12} step={0.005} value={scene.variation} onChange={event => change({ scene: { ...scene, variation: +event.target.value } })} /></Field>
        <div className="form-grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
          {scene.objects?.map((object, index) => <Field key={object.id} label={`${humanize(object.id)} ± mm`}><input type="number" min={0} max={20} step={1} value={Math.round((object.variation || 0) * 1000)} onChange={event => change({ scene: { ...scene, objects: scene.objects?.map((item, other) => (other === index ? { ...item, variation: +event.target.value / 1000 } : item)) } })} /></Field>)}
          <Field label={astra ? 'Development seed' : 'First seed'}><input type="number" min={0} max={2147483548} value={scene.seed} onChange={event => change({ scene: { ...scene, seed: +event.target.value } })} /></Field>
          <Field label="Friction"><input type="number" min={0.1} max={2} step={0.1} value={scene.friction} onChange={event => change({ scene: { ...scene, friction: +event.target.value } })} /></Field>
        </div>
        <Button size="sm" disabled={busy} onClick={() => perform(async () => { const preview = await api<{ frame: Frame }>('/scene/preview', scene); showPreview(preview.frame, `Scene preview, seed ${scene.seed}`); onPreview(); })}>Preview this variation</Button>
      </Section>

      <Section title="Evaluation">
        <Field label="Judge" hint={judge ? `${judge.kind === 'vlm' ? 'VLM judge' : 'Fixed numerical state checks'}. ${judge.require_review ? 'Every attempt asks for human review.' : 'Uncertain outcomes ask for review.'}` : undefined}><select value={setup.judgeId} onChange={event => change({ judgeId: event.target.value })}>{data.judges.map(item => <option key={item.id} value={item.id}>{item.name}, v{item.version}</option>)}</select></Field>
        {judge && <Button variant="link" icon={Settings2} onClick={() => setJudging(true)}>Configure this judge</Button>}
        <Field label="Stress suite"><select value={setup.stressSuite} onChange={event => suite(event.target.value as StressSuite)}><option value="none">{astra ? 'None, fresh position seeds' : 'None, sequential seeds'}</option><option value="general-v1">General physics and sensing, 6 cases</option>{astra && <option value="pen-v1" disabled={setup.taskId !== 'pen-into-open-pouch'}>Pen stress v1, 8 cases</option>}</select></Field>
        <Field label={astra ? 'Final evaluation episodes' : 'Attempts'}><select disabled={setup.stressSuite !== 'none'} value={setup.episodes} onChange={event => change({ episodes: +event.target.value })}>{setup.stressSuite !== 'none' ? <option value={setup.episodes}>{setup.episodes} stress cases, fixed by the suite</option> : [...new Set([...(astra ? [1, 3, 5, 8] : [1, 4, 8, 16, 24]), setup.episodes])].sort((a, b) => a - b).map(count => <option key={count} value={count}>{count} {astra ? (count === 1 ? 'fresh holdout scene' : 'fresh holdout scenes') : count === 1 ? 'attempt' : 'attempts, one seed each'}</option>)}</select></Field>
        {astra && <>
          <Field label="Development proposals" hint="Stops at the first program that passes state and judge checks, then freezes it for the final evaluation. The actor cannot revise the scene or the task."><select value={setup.maxAttempts} onChange={event => change({ maxAttempts: +event.target.value })}>{[1, 2, 3, 4, 5, 6].map(count => <option key={count} value={count}>{count} at most</option>)}</select></Field>
          <Checkbox checked={setup.feedbackMode === 'checkpoints'} onChange={on => change({ feedbackMode: on ? 'checkpoints' : 'none' })}>Inspect cameras and replan during an episode</Checkbox>
          {setup.feedbackMode === 'checkpoints' && <Field label="Camera checkpoints" hint="Camera calls pause simulated time. Each final episode starts with no history from the others."><select value={setup.maxCheckpoints} onChange={event => change({ maxCheckpoints: +event.target.value })}>{[1, 2, 3].map(count => <option key={count} value={count}>{count} calls per episode at most</option>)}</select></Field>}
        </>}
        <Field label="Run name"><input value={setup.name} maxLength={100} onChange={event => change({ name: event.target.value })} /></Field>
        <p className="hint">A run keeps its own copy of the context, the scene settings and the judge version.</p>
      </Section>
      {authoring && <AuthorDemoDialog onClose={() => setAuthoring(false)} onSaved={() => setAuthoring(false)} />}
      {judging && judge && <JudgeDialog judge={judge} onClose={() => setJudging(false)} onSaved={saved => { change({ judgeId: saved.id }); setJudging(false); }} />}
    </div>
  );
}
