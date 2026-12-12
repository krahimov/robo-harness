/** Write a protocol. The right side shows what will be hashed, from the server, before anything is saved. */
import { useEffect, useMemo, useState } from 'react';
import { Microscope, Plus, X } from 'lucide-react';
import { Button, Card, Field, IconButton, Loading, More, Notice, useToast } from '../../ui';
import { embodimentName } from '../../ui/format';
import { api, type Demo, type Scene } from '../../types';
import { MAX_CONTEXT, useRecords, useStudio } from '../../studio/store';
import { AuthorDemoDialog } from '../../dialogs/AuthorDemoDialog';
import { Page } from '../../shell/Page';
import { go, to } from '../../shell/router';
import { Limits, ProtocolReceipt, Spans, Warnings } from './parts';
import { FURTHER_ATTEMPTS, PHASE_NAMES, PHASE_PURPOSE, PHASES, seedSpan, type PhaseId, type Preview, type Study } from './studies';

type ArmDraft = { key: number; name: string; adapter: string; context_strategy: 'uniform' | 'contact_aware'; demo_ids: string[] };
const MAX_ARMS = 4;
const HIGHEST_SEED = 2 ** 31 - 100;
const COMPILED = new Set(['policy_v2', 'hybrid_v2']);
const robotOf = (scene: Scene) => scene.embodiment || 'cartesian-gripper-v1';

/** The first round thousand above every seed this studio has recorded with, so the starts are new. */
function unusedSeed(used: number[]) { const top = Math.max(0, ...used.filter(seed => seed < HIGHEST_SEED - 10_000)); return (Math.floor(top / 1000) + 1) * 1000; }

export function NewStudy() {
  const data = useRecords();
  const { setup, busy, perform } = useStudio();
  const toast = useToast();
  const [name, setName] = useState('');
  const [question, setQuestion] = useState('');
  const [source, setSource] = useState('');
  const [taskId, setTaskId] = useState(setup.taskId);
  const [instructions, setInstructions] = useState(setup.instructions);
  const [variation, setVariation] = useState(Math.max(0.04, setup.scene.variation));
  const from = data.demos.find(demo => demo.id === source);
  const base = from?.scene ?? setup.scene;
  const usable = data.demos.filter(demo => robotOf(demo.scene) === robotOf(base));
  const [arms, setArms] = useState<ArmDraft[]>(() => {
    const ids = [...new Set([...setup.demoIds, ...usable.map(demo => demo.id)])].filter(id => usable.some(demo => demo.id === id));
    return [{ key: 1, name: 'One demonstration', adapter: 'replay', context_strategy: 'uniform', demo_ids: ids.slice(0, 1) }, { key: 2, name: 'Two demonstrations', adapter: 'replay', context_strategy: 'uniform', demo_ids: ids.slice(0, 2) }];
  });
  const [reference, setReference] = useState(1);
  const [horizon, setHorizon] = useState(() => Math.min(1200, Math.max(180, ...usable.filter(demo => setup.demoIds.includes(demo.id)).map(demo => demo.frames - 1))));
  const [judgeId, setJudgeId] = useState(setup.judgeId || data.judges[0]?.id || '');
  const [sizes, setSizes] = useState<Record<PhaseId, number>>({ qualify: 2, pilot: 4, confirm: 16 });
  const [starts, setStarts] = useState<Partial<Record<PhaseId, number>>>({});
  const [alpha, setAlpha] = useState(0.05);
  const [authoring, setAuthoring] = useState(false);
  const [checked, setChecked] = useState<{ body: string; preview?: Preview; problem?: string }>();

  const free = useMemo(() => unusedSeed([...data.demos.map(demo => demo.scene.seed), ...data.experiments.map(run => run.scene.seed + run.episodes)]), [data]);
  const first = PHASES.reduce((all, phase, index) => { const before = PHASES[index - 1]; return { ...all, [phase]: starts[phase] ?? (before ? all[before] + sizes[before] * FURTHER_ATTEMPTS[before] : free) }; }, {} as Record<PhaseId, number>);
  const models = data.adapters.filter(adapter => adapter.type === 'model' && adapter.supports_comparisons !== false);
  const edit = (key: number, patch: Partial<ArmDraft>) => setArms(current => current.map(arm => (arm.key === key ? { ...arm, ...patch } : arm)));
  const useScene = (id: string) => {
    const demo = data.demos.find(item => item.id === id);
    const scene = demo?.scene ?? setup.scene;
    setSource(id); setTaskId(demo ? demo.task_id || '' : setup.taskId); setVariation(Math.max(0.04, scene.variation));
    if (demo) { setHorizon(Math.min(1200, Math.max(1, demo.frames - 1))); if (demo.task?.description) setInstructions(demo.task.description); }
    if (robotOf(scene) !== robotOf(base)) setArms(current => current.map(arm => ({ ...arm, demo_ids: [] })));
  };

  const body = JSON.stringify({
    name, question, judge_id: judgeId, task_id: taskId || null, scene: { ...base, seed: first.qualify, variation }, horizon_steps: horizon, instructions, alpha,
    arms: arms.map(({ key: _, ...arm }) => arm), reference_arm: arms.find(arm => arm.key === reference)?.name ?? null,
    phases: Object.fromEntries(PHASES.map(phase => [phase, { episodes: sizes[phase], first_seed: first[phase] }])),
  });
  const started = !!name.trim() && !!question.trim();
  useEffect(() => {
    if (!started) { setChecked(undefined); return; }
    const controller = new AbortController();
    const timer = setTimeout(() => {
      api<Preview>('/studies/preview', JSON.parse(body), controller.signal).then(preview => setChecked({ body, preview })).catch(problem => { if (!controller.signal.aborted) setChecked({ body, problem: (problem as Error).message }); });
    }, 350);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [body, started]);
  const current = checked?.body === body ? checked : undefined;
  const preview = current?.preview;
  const register = () => perform(async () => {
    const study = await api<Study>('/studies', { ...JSON.parse(body), expected_sha256: preview!.protocol_sha256 });
    toast('Protocol registered. It cannot be changed from here on.');
    go('studies', study.id);
  });
  const toggle = (arm: ArmDraft, demo: Demo) => edit(arm.key, { demo_ids: arm.demo_ids.includes(demo.id) ? arm.demo_ids.filter(id => id !== demo.id) : [...arm.demo_ids, demo.id] });

  return (
    <Page screen="studies" title="New study" sub="Decide everything now: the arms, the judge version, the seeds of every phase and the rule that turns counts into an answer. Registering writes the protocol and its hash, and starts nothing."
      actions={<><Button onClick={() => go('studies')}>Cancel</Button><Button variant="primary" icon={Microscope} busy={busy} disabled={!preview} title={preview ? undefined : 'Finish the protocol first'} onClick={register}>Register protocol</Button></>}>
      <div className="st-new">
        <div className="stack">
          <Card title="What this study asks">
            <div className="stack">
              <Field label="Question" hint="One question that counting passes can answer."><textarea autoFocus rows={2} maxLength={500} value={question} placeholder="Does a second demonstration let replay reach more block starts?" onChange={event => setQuestion(event.target.value)} /></Field>
              <Field label="Name"><input maxLength={80} value={name} placeholder="Second demonstration" onChange={event => setName(event.target.value)} /></Field>
            </div>
          </Card>

          <Card title="Task, scene and judge" sub="The same for every arm and every phase.">
            <div className="form-grid">
              <Field label="Scene from"><select value={source} onChange={event => useScene(event.target.value)}><option value="">Current workspace set-up</option>{data.demos.map(demo => <option key={demo.id} value={demo.id}>{demo.name}</option>)}</select></Field>
              <Field label="Task"><select value={taskId} onChange={event => setTaskId(event.target.value)}><option value="">Original block to tray</option>{data.tasks?.map(task => <option key={task.id} value={task.id}>{task.name}, v{task.version}</option>)}</select></Field>
              <Field label="Judge version"><select value={judgeId} onChange={event => setJudgeId(event.target.value)}>{data.judges.map(judge => <option key={judge.id} value={judge.id}>{judge.name}, v{judge.version}</option>)}</select></Field>
              <Field label="Position variation (± cm)"><input type="number" min={0.5} max={15} step={0.5} value={Math.round(variation * 1000) / 10} onChange={event => setVariation(+event.target.value / 100)} /></Field>
              <Field label="Control steps per attempt"><input type="number" min={1} max={1200} value={horizon} onChange={event => setHorizon(+event.target.value)} /></Field>
            </div>
            <p className="hint" style={{ marginTop: 10 }}>{embodimentName(robotOf(base))}. Each seed moves the block to a different start within the variation, and every arm meets the same starts.</p>
            <More summary="Instruction for models"><Field label="Sent to every arm. Replay ignores it."><textarea rows={2} maxLength={4000} value={instructions} onChange={event => setInstructions(event.target.value)} /></Field></More>
          </Card>

          <Card className="st-armcard" title="Arms" sub={`${arms.length} of ${MAX_ARMS}. Every other arm is compared with the reference arm on the same seeds.`} tools={<><Button size="sm" onClick={() => setAuthoring(true)}>Author a demonstration</Button><Button size="sm" icon={Plus} disabled={arms.length >= MAX_ARMS} onClick={() => setArms(list => [...list, { key: Math.max(...list.map(arm => arm.key)) + 1, name: `Arm ${list.length + 1}`, adapter: 'replay', context_strategy: 'uniform', demo_ids: [] }])}>Add arm</Button></>}>
            <div className="st-armforms">{arms.map((arm, index) => {
              const limit = arm.adapter === 'icrt' ? 4 : MAX_CONTEXT;
              return (
                <fieldset key={arm.key}>
                  <legend className="sr-only">Arm {index + 1}</legend>
                  <div className="row"><input className="input" aria-label={`Name of arm ${index + 1}`} maxLength={60} value={arm.name} onChange={event => edit(arm.key, { name: event.target.value })} />{arms.length > 2 && <IconButton icon={X} label={`Remove arm ${index + 1}`} onClick={() => { const left = arms.filter(item => item.key !== arm.key); setArms(left); if (reference === arm.key) setReference(left[0].key); }} />}</div>
                  <label className="check"><input type="radio" name="reference" checked={reference === arm.key} onChange={() => setReference(arm.key)} /><span>Reference arm</span></label>
                  <Field label="Adapter" hint={arm.adapter === 'replay' ? 'Repeats the demonstration that starts nearest. A baseline, not learning.' : undefined}><select value={arm.adapter} onChange={event => edit(arm.key, { adapter: event.target.value })}>{models.map(model => <option key={model.id} value={model.id} disabled={!model.ready}>{model.name}{!model.ready && ' (not connected)'}</option>)}</select></Field>
                  {COMPILED.has(arm.adapter) && <Field label="Context compiler"><select value={arm.context_strategy} onChange={event => edit(arm.key, { context_strategy: event.target.value as ArmDraft['context_strategy'] })}><option value="uniform">Uniform frame sampling</option><option value="contact_aware">Contact-aware keyframes</option></select></Field>}
                  <div className="st-pick" role="group" aria-label={`Demonstrations in context of arm ${index + 1}`}>
                    <span className="field-label">Demonstrations in context<span className="num">{arm.demo_ids.length}</span></span>
                    {usable.length ? usable.map(demo => { const at = arm.demo_ids.indexOf(demo.id); return <label key={demo.id} className="check"><input type="checkbox" checked={at >= 0} disabled={at < 0 && arm.demo_ids.length >= limit} onChange={() => toggle(arm, demo)} /><span className="grow truncate" title={demo.name}>{demo.name}</span><span className="num muted">{at >= 0 ? `#${at + 1}` : `seed ${demo.scene.seed}`}</span></label>; })
                      : <p className="hint">No demonstration was recorded with this robot. <a href={to('demonstrations')}>Open the library</a>.</p>}
                  </div>
                </fieldset>
              );
            })}</div>
          </Card>

          <Card title="Phases and seeds" sub="Each phase is one matched comparison. Seeds for further attempts are reserved now, so a repeat cannot pick its starts." flush>
            <div className="table-wrap"><table className="table st-plan" aria-label="Phases">
              <thead><tr><th>Phase</th><th>Attempts per arm</th><th>First seed</th><th>Seeds</th></tr></thead>
              <tbody>{PHASES.map(phase => {
                const blocks = Array.from({ length: FURTHER_ATTEMPTS[phase] }, (_, turn) => seedSpan([first[phase] + turn * sizes[phase], first[phase] + (turn + 1) * sizes[phase] - 1].slice(0, sizes[phase] > 1 ? 2 : 1)));
                return (
                  <tr key={phase}>
                    <td><strong>{PHASE_NAMES[phase]}</strong><p className="hint">{PHASE_PURPOSE[phase]}</p></td>
                    <td><input className="input" type="number" min={1} max={24} aria-label={`${PHASE_NAMES[phase]}: attempts per arm`} value={sizes[phase]} onChange={event => setSizes({ ...sizes, [phase]: +event.target.value })} /></td>
                    <td><input className="input" type="number" min={0} max={HIGHEST_SEED} aria-label={`${PHASE_NAMES[phase]}: first seed`} value={first[phase]} onChange={event => setStarts({ ...starts, [phase]: +event.target.value })} /></td>
                    <td><Spans blocks={[blocks[0]]} />{blocks.length > 1 && <p className="hint">reserved <Spans blocks={blocks.slice(1)} /></p>}</td>
                  </tr>
                );
              })}</tbody>
            </table></div>
            <div className="st-alpha">
              <Field label="Significance level"><select value={alpha} onChange={event => setAlpha(+event.target.value)}>{[0.01, 0.05, 0.1].map(value => <option key={value} value={value}>{value}</option>)}</select></Field>
              <p className="hint">The rule counts the confirm seeds on which an arm and the reference disagree, and applies an exact two-sided sign test. With more than two arms the level is divided between the comparisons.{Object.keys(starts).length > 0 && <> <Button variant="link" onClick={() => setStarts({})}>Lay the seeds out again</Button></>}</p>
            </div>
          </Card>
        </div>

        <Card className="st-receipt" title="Protocol" sub="Computed by the server from what you entered. This is what gets hashed.">
          {!started ? <p className="hint">Write down the question and a name, and the protocol appears here with its hash.</p>
            : !current && !checked?.preview ? <Loading compact label="Building the protocol…" />
            : <div className="stack">
              {current?.problem && <Notice tone="fail" title="This protocol cannot be registered yet.">{current.problem}</Notice>}
              {checked?.preview && !current?.problem && <div className="stack" aria-busy={!current} style={{ opacity: current ? 1 : 0.55 }}>
                <Warnings notes={checked.preview.notes} />
                <ProtocolReceipt protocol={checked.preview.protocol} sha256={checked.preview.protocol_sha256} />
                <Limits notes={checked.preview.notes} />
                <More summary="Exact text that is hashed"><pre className="st-text" tabIndex={0}>{checked.preview.protocol_text}</pre></More>
                <p className="hint">After registering, the first phase waits for you to start it.</p>
              </div>}
            </div>}
        </Card>
      </div>
      {authoring && <AuthorDemoDialog onClose={() => setAuthoring(false)} onSaved={() => setAuthoring(false)} />}
    </Page>
  );
}
