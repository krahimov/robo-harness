/** Set up a comparison. The right side shows what would run, and why it cannot yet. */
import { useMemo, useState } from 'react';
import { GitCompareArrows, Plus, X } from 'lucide-react';
import { Button, Card, Field, IconButton, KeyValues, Loading, Notice, useToast } from '../../ui';
import { SeedGrid } from '../../ui/charts';
import { embodimentName, plural } from '../../ui/format';
import { api, type Demo, type Scene } from '../../types';
import { useLoad } from '../../studio/records';
import { judgeOf, MAX_CONTEXT, useRecords, useStudio } from '../../studio/store';
import { AuthorDemoDialog } from '../../dialogs/AuthorDemoDialog';
import { Page } from '../../shell/Page';
import { go, to } from '../../shell/router';
import { centimetres, changes, seedSpan, usesCompiler, whoIs, type Comparison, type Setting, type Strategy } from '../../studio/comparisons';
import { ChangeNote } from './parts';

type Draft = Setting & { key: number };
const MAX_CONDITIONS = 5, MAX_ATTEMPTS = 24, MAX_STEPS = 1200, MAX_VARIATION = 0.15, HIGHEST_SEED = 2147483500;
const robotOf = (scene: Scene) => scene.embodiment || 'cartesian-gripper-v1';
const whole = (value: number, low: number, high: number) => Number.isInteger(value) && value >= low && value <= high;
const stepsFor = (demos: Demo[]) => Math.min(MAX_STEPS, Math.max(180, ...demos.map(demo => demo.frames - 1)));

export function NewComparison({ from }: { from?: string }) {
  const data = useRecords();
  const { setup } = useStudio();
  const source = useLoad<Comparison>(from ? '/comparisons/' + encodeURIComponent(from) : null);
  if (from && source.loading) return <Page screen="compare" title="New comparison"><Loading label="Reading the comparison to repeat…" /></Page>;
  // The studio fills in the starting set-up just after the records arrive. The form copies it once, so it waits for that.
  if (!setup.judgeId && data.judges.length) return <Page screen="compare" title="New comparison"><Loading label="Reading the workspace set-up…" /></Page>;
  return <Form repeat={source.value} problem={from ? source.error : undefined} />;
}

function Form({ repeat, problem }: { repeat?: Comparison; problem?: string }) {
  const data = useRecords();
  const { setup, system, busy, perform, refresh, refreshSystem } = useStudio();
  const toast = useToast();
  const [base, setBase] = useState<Scene>(repeat?.scene ?? setup.scene);
  const [origin, setOrigin] = useState(repeat ? 'repeat' : '');
  const usable = data.demos.filter(demo => robotOf(demo.scene) === robotOf(base));
  const [name, setName] = useState(repeat ? `${repeat.name}, repeated`.slice(0, 100) : 'Demonstration context comparison');
  const [judgeId, setJudgeId] = useState((repeat && judgeOf(data, repeat.judge_id)?.id) || setup.judgeId || data.judges[0]?.id || '');
  const [taskId, setTaskId] = useState(repeat ? repeat.task_id ?? '' : setup.taskId);
  const [instructions, setInstructions] = useState(repeat?.instructions ?? setup.instructions);
  const [variation, setVariation] = useState(repeat?.scene.variation ?? Math.max(0.04, setup.scene.variation));
  const [attempts, setAttempts] = useState(repeat?.episodes ?? 8);
  const [steps, setSteps] = useState(() => repeat?.horizon_steps ?? stepsFor(usable.filter(demo => setup.demoIds.includes(demo.id))));
  const [authoring, setAuthoring] = useState(false);
  const [items, setItems] = useState<Draft[]>(() => {
    if (repeat) return repeat.conditions.map((condition, key) => ({ key, name: condition.name, adapter: condition.adapter, context_strategy: condition.context_strategy, demo_ids: condition.demo_ids.filter(id => usable.some(demo => demo.id === id)) }));
    const ids = [...new Set([...setup.demoIds, ...usable.map(demo => demo.id)])].filter(id => usable.some(demo => demo.id === id));
    return [{ key: 0, name: 'One demonstration', adapter: 'replay', context_strategy: 'uniform', demo_ids: ids.slice(0, 1) }, { key: 1, name: 'Several demonstrations', adapter: 'replay', context_strategy: 'uniform', demo_ids: ids.slice(0, 3) }];
  });
  // The first round thousand above every seed this studio has recorded with, so the starts are new.
  const unused = useMemo(() => (Math.floor(Math.max(0, ...[...data.demos.map(demo => demo.scene.seed), ...data.experiments.map(run => run.scene.seed + run.episodes)].filter(seed => seed < HIGHEST_SEED - 10_000)) / 1000) + 1) * 1000, [data]);
  const [chosenSeed, setSeed] = useState<number>();
  const seed = chosenSeed ?? unused;

  const models = data.adapters.filter(adapter => adapter.type === 'model' && adapter.supports_comparisons !== false);
  const judge = judgeOf(data, judgeId);
  const edit = (key: number, patch: Partial<Draft>) => setItems(current => current.map(item => (item.key === key ? { ...item, ...patch } : item)));
  const toggle = (item: Draft, id: string) => edit(item.key, { demo_ids: item.demo_ids.includes(id) ? item.demo_ids.filter(other => other !== id) : [...item.demo_ids, id] });
  const take = (id: string) => {
    const demo = data.demos.find(demo => demo.id === id);
    const scene = demo?.scene ?? (id === 'repeat' ? repeat!.scene : setup.scene);
    setOrigin(id); setBase(scene); setVariation(id === 'repeat' ? scene.variation : Math.max(0.04, scene.variation));
    setTaskId(demo ? demo.task_id ?? '' : id === 'repeat' ? repeat!.task_id ?? '' : setup.taskId);
    setInstructions(demo?.task?.description || (id === 'repeat' ? repeat!.instructions : setup.instructions));
    if (demo) setSteps(stepsFor([demo]));
    if (robotOf(scene) !== robotOf(base)) setItems(current => current.map(item => ({ ...item, demo_ids: [] })));
  };

  const counted = whole(attempts, 1, MAX_ATTEMPTS), seeded = whole(seed, 0, HIGHEST_SEED);
  const seeds = counted && seeded ? Array.from({ length: attempts }, (_, index) => seed + index) : [];
  const overlapping = usable.filter(demo => seeds.includes(demo.scene.seed) && items.some(item => item.demo_ids.includes(demo.id)));
  const lane = system?.lanes.find(lane => lane.id === 'experiments');
  const free = lane ? lane.limit - lane.running.length - lane.waiting.length : undefined;

  const problems: string[] = [];
  if (!name.trim()) problems.push('Give the comparison a name.');
  if (!judge) problems.push('Choose a judge.');
  if (!counted) problems.push(`Attempts per condition must be a whole number from 1 to ${MAX_ATTEMPTS}.`);
  if (!seeded) problems.push(`The first seed must be a whole number from 0 to ${HIGHEST_SEED}.`);
  if (!(variation >= 0 && variation <= MAX_VARIATION)) problems.push(`Position variation must be between 0 and ${MAX_VARIATION * 100} cm.`);
  if (!whole(steps, 1, MAX_STEPS)) problems.push(`Control steps must be a whole number from 1 to ${MAX_STEPS}.`);
  if (items.some(item => !item.name.trim())) problems.push('Give every condition a name.');
  else if (new Set(items.map(item => item.name.trim())).size < items.length) problems.push('Give every condition a different name.');
  for (const item of items) {
    const model = models.find(model => model.id === item.adapter);
    if (!model?.ready) problems.push(`“${item.name}” uses ${model?.name ?? item.adapter}, which is not connected. Connect it in Adapters.`);
    else if (!item.demo_ids.length && (item.adapter === 'replay' || model.supports_zero_demo === false)) problems.push(`“${item.name}” needs a demonstration. ${item.adapter === 'replay' ? 'Replay has nothing to repeat without one.' : 'This adapter does not run without one.'}`);
  }
  items.forEach((item, index) => { if (item.adapter === 'replay' && !item.demo_ids.length) return; const twin = items.slice(0, index).find(other => !changes(other, item).length); if (twin) problems.push(`“${twin.name}” and “${item.name}” are the same. Change the adapter, the compiler or the demonstrations of one.`); });
  if (overlapping.length) problems.push(`Seed ${overlapping.map(demo => demo.scene.seed).join(', ')} is the start of ${overlapping.length === 1 ? `the demonstration “${overlapping[0].name}”` : 'selected demonstrations'}. Choose seeds no condition has seen.`);
  if (free !== undefined && items.length > free) problems.push(`The experiment queue has ${plural(Math.max(0, free), 'free place')}, and this needs ${items.length}. Wait for a run to finish.`);

  const start = async () => {
    const queued = await perform(async () => {
      const made = await api<Comparison>('/comparisons', {
        name: name.trim(), adapter: items[0].adapter, judge_id: judgeId, scene: { ...base, seed, variation }, episodes: attempts, horizon_steps: steps, task_id: taskId || null, instructions,
        conditions: items.map(({ key: _, ...item }) => ({ ...item, name: item.name.trim() })),
      });
      toast('Comparison queued. Every condition runs on the same seeds.');
      go('compare', made.id);
      await refresh(); void refreshSystem();
    });
    // The refusal is shown at the top of the page.
    if (!queued) document.querySelector('.page-scroll')?.scrollTo({ top: 0 });
  };

  return (
    <Page screen="compare" title="New comparison" sub="Every condition uses the same robot, task, judge version, starting seeds and time budget. Change one thing at a time if you want to say what made the difference."
      actions={<><Button onClick={() => go('compare')}>Cancel</Button><Button variant="primary" icon={GitCompareArrows} busy={busy} disabled={problems.length > 0} title={problems[0]} onClick={start}>Run comparison</Button></>}>
      <div className="cc-new">
        <div className="stack">
          {problem && <Notice tone="warn" title="The comparison to repeat could not be read.">{problem}</Notice>}
          <Card title="Scene, task and judge" sub="The same for every condition.">
            <div style={{ marginBottom: 12 }}><Field label="Comparison name"><input maxLength={100} value={name} onChange={event => setName(event.target.value)} /></Field></div>
            <div className="form-grid">
              <Field label="Scene from"><select value={origin} onChange={event => take(event.target.value)}>{repeat && <option value="repeat">The comparison being repeated</option>}<option value="">Current workspace set-up</option>{data.demos.map(demo => <option key={demo.id} value={demo.id}>{demo.name}, seed {demo.scene.seed}</option>)}</select></Field>
              <Field label="Task"><select value={taskId} onChange={event => setTaskId(event.target.value)}><option value="">Original block to tray</option>{data.tasks?.map(task => <option key={task.id} value={task.id}>{task.name}, v{task.version}</option>)}</select></Field>
              <Field label="Judge version"><select value={judgeId} onChange={event => setJudgeId(event.target.value)}>{data.judges.map(judge => <option key={judge.id} value={judge.id}>{judge.name}, v{judge.version}</option>)}</select></Field>
            </div>
            <div style={{ marginTop: 12 }}><Field label="Instruction for the models" hint="Sent to every condition. Replay ignores it."><textarea rows={2} maxLength={4000} value={instructions} onChange={event => setInstructions(event.target.value)} /></Field></div>
          </Card>

          <Card className="cc-forms" title="Conditions" sub={`${items.length} of ${MAX_CONDITIONS}. The others are compared with the first one, seed by seed.`} tools={<><Button size="sm" onClick={() => setAuthoring(true)}>Author a demonstration</Button><Button size="sm" icon={Plus} disabled={items.length >= MAX_CONDITIONS} onClick={() => setItems(list => [...list, { key: Math.max(...list.map(item => item.key)) + 1, name: list.some(item => item.name === 'No demonstrations') ? `Condition ${list.length + 1}` : 'No demonstrations', adapter: list[list.length - 1].adapter, context_strategy: 'uniform', demo_ids: [] }])}>Add condition</Button></>}>
            <div className="cc-conditions">{items.map((item, index) => {
              const model = models.find(model => model.id === item.adapter), limit = item.adapter === 'icrt' ? 4 : MAX_CONTEXT;
              return (
                <fieldset key={item.key}>
                  <legend className="sr-only">Condition {index + 1}</legend>
                  <div className="row"><i className={'key-dot tone-' + whoIs(item.adapter)} /><input className="input" aria-label={`Name of condition ${index + 1}`} maxLength={60} value={item.name} onChange={event => edit(item.key, { name: event.target.value })} />{items.length > 2 && <IconButton icon={X} label={`Remove condition ${index + 1}`} onClick={() => setItems(list => list.filter(other => other.key !== item.key))} />}</div>
                  <Field label="Adapter" hint={model?.description}><select value={item.adapter} onChange={event => edit(item.key, { adapter: event.target.value, context_strategy: usesCompiler(event.target.value) ? item.context_strategy : 'uniform', ...(event.target.value === 'icrt' && { demo_ids: item.demo_ids.slice(0, 4) }) })}>{models.map(model => <option key={model.id} value={model.id} disabled={!model.ready}>{model.name}{!model.ready && ' (not connected)'}</option>)}</select></Field>
                  {usesCompiler(item.adapter) && <Field label="Context compiler"><select value={item.context_strategy} onChange={event => edit(item.key, { context_strategy: event.target.value as Strategy })}><option value="uniform">Uniform frame sampling</option><option value="contact_aware">Contact-aware keyframes</option></select></Field>}
                  <div className="cc-pick" role="group" aria-label={`Demonstrations in context of condition ${index + 1}`}>
                    <span className="field-label">Demonstrations in context<span className="num">{item.demo_ids.length} of {limit}</span></span>
                    {usable.length ? usable.map(demo => { const at = item.demo_ids.indexOf(demo.id); return <label key={demo.id} className="check"><input type="checkbox" checked={at >= 0} disabled={at < 0 && item.demo_ids.length >= limit} onChange={() => toggle(item, demo.id)} /><span className="grow truncate" title={demo.name}>{demo.name}</span><span className="num muted">{at >= 0 && item.demo_ids.length > 1 && `#${at + 1}, `}seed {demo.scene.seed}</span></label>; })
                      : <p className="hint">No demonstration was recorded with this robot. <a href={to('demonstrations')}>Open the library</a>.</p>}
                    {usable.length > 0 && !item.demo_ids.length && <p className="hint">{item.adapter === 'replay' ? 'Replay needs a demonstration. Running without one takes an inference model.' : 'The model runs without demonstration context.'}</p>}
                    {item.demo_ids.length > 1 && <p className="hint">In the order you select them.</p>}
                  </div>
                </fieldset>
              );
            })}</div>
          </Card>

          <Card title="Starts and time budget" sub="The same for every condition.">
            <div className="form-grid">
              <Field label="First seed"><input type="number" min={0} max={HIGHEST_SEED} value={seed} onChange={event => setSeed(+event.target.value)} /></Field>
              <Field label="Attempts per condition"><input type="number" min={1} max={MAX_ATTEMPTS} value={attempts} onChange={event => setAttempts(+event.target.value)} /></Field>
              <Field label="Position variation (± cm)"><input type="number" min={0} max={MAX_VARIATION * 100} step={0.5} value={+(variation * 100).toFixed(2)} onChange={event => setVariation(+event.target.value / 100)} /></Field>
              <Field label="Control steps"><input type="number" min={1} max={MAX_STEPS} value={steps} onChange={event => setSteps(+event.target.value)} /></Field>
            </div>
            <p className="hint" style={{ marginTop: 10 }}>Each seed gives one start, within the variation. {seed === unused ? 'These seeds are above every seed recorded here so far.' : <Button variant="link" onClick={() => setSeed(undefined)}>Use seeds nothing here has used, from {unused}</Button>}</p>
          </Card>
        </div>

        <Card className="cc-plan" title="What will run">
          <div className="stack" style={{ gap: 14 }}>
            <div className="cc-total"><strong className="num">{items.length * seeds.length || '—'}</strong><span>recordings<small>{items.length} conditions on {seeds.length ? `the same ${plural(seeds.length, 'start')}` : 'no valid starts yet'}</small></span></div>
            {seeds.length > 0 && <ul className="cc-preview">{items.map((item, index) => { const found = index ? changes(items[0], item) : []; return <li key={item.key}><span className="row"><i className={'key-dot tone-' + whoIs(item.adapter)} /><span className="truncate" title={item.name}>{item.name || 'Unnamed'}</span></span><small>{!index ? 'the others are compared with it' : found.length ? `changes ${found.join(', ')}` : 'changes nothing'}</small><SeedGrid size="sm" label={`${item.name}, planned`} cells={seeds.map(value => ({ key: String(value), seed: value, status: 'pending', title: `Seed ${value}` }))} /></li>; })}</ul>}
            {problems.length > 0 ? <Notice tone="warn" title="Not ready to run."><ul className="cc-problems">{problems.map(text => <li key={text}>{text}</li>)}</ul>{overlapping.length > 0 && <Button variant="link" onClick={() => setSeed(undefined)}>Use seeds from {unused}</Button>}</Notice> : <ChangeNote conditions={items} />}
            <KeyValues items={[
              ['Seeds', <span className="num">{seeds.length ? seedSpan(seeds) : '—'}</span>],
              ['Robot', embodimentName(robotOf(base))],
              ['Start positions', <span className="num">{centimetres(variation)}<span className="unit">cm</span></span>],
              ['Judge', judge ? `${judge.name}, v${judge.version}` : 'none'],
              judge?.kind === 'vlm' && ['Judge calls', <span className="num">{items.length * seeds.length}<span className="unit">to the model</span></span>],
              lane && ['Queue places', <span className="num">{items.length}<span className="unit">of {Math.max(0, free!)} free</span></span>],
            ]} />
            <p className="hint">Each condition becomes an experiment of its own. The seeds differ from the selected demonstrations’ seeds. This does not show that a pretrained model has never seen such starts.</p>
          </div>
        </Card>
      </div>
      {authoring && <AuthorDemoDialog onClose={() => setAuthoring(false)} onSaved={() => setAuthoring(false)} />}
    </Page>
  );
}
