/** Set up a Teacher → Student run. For a code scene, the scene check runs beside the form and decides whether it can start. */
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Play, Plus, RotateCw } from 'lucide-react';
import { Badge, Button, Card, Checkbox, Empty, Field, Loading, Notice, Segmented, StatusGlyph, useToast, type Choice } from '../../ui';
import { humanize } from '../../ui/format';
import { api, ApiError, type CodeSceneOption, type Scene, type TsPreflight, type TsRandomization, type TsStatus } from '../../types';
import { useRecords, useStudio } from '../../studio/store';
import { ifStillHere, to } from '../../shell/router';
import { SceneCheck } from './SceneCheck';
import { ScenePicker } from './ScenePicker';
import { ownChecksFailed, servingOf, withoutPaths, type Run } from '../../studio/teacher';

type Source = 'code' | 'fixture';
/** 'old' = the backend answered 404 for the scene list, so it predates authored-scene runs. */
type Backend = 'checking' | 'ready' | 'old' | 'error';
type Planner = 'default' | 'claude';
type Preset = 'pen-into-open-pouch' | 'block-to-tray';
type Check = { phase: 'idle' | 'waiting' | 'running' | 'done' | 'error'; key?: string; report?: TsPreflight; error?: string };

const EXAMPLES = [{ key: 'gantry-reach', label: 'Gantry reach' }, { key: 'franka-pick-place', label: 'Franka pick-and-place' }];
const SPLITS: Record<string, [number, number, number]> = { '3:6/10': [3, 6, 10], '4:8/12': [4, 8, 12], '4:8/16': [4, 8, 16] };
const numbers = (values: number[]): Choice<string>[] => values.map(value => ({ id: String(value), label: <span className="num">{value}</span> }));

/** A labelled group for controls that are not one input. */
const Group = ({ label, hint, children }: { label: string; hint?: ReactNode; children: ReactNode }) => <div className="stack tight" style={{ gap: 6 }}><span className="field-label">{label}</span>{children}{hint && <p className="hint">{hint}</p>}</div>;
const Pick = ({ label, values, value, onChange, hint }: { label: string; values: number[]; value: number; onChange: (next: number) => void; hint?: ReactNode }) => <Group label={label} hint={hint}><Segmented block label={label} items={numbers(values)} value={String(value)} onChange={next => onChange(+next)} /></Group>;

export function NewRun({ status, sceneId: wanted, hidden, onStarted }: { status?: TsStatus; sceneId?: string; hidden: boolean; onStarted: (run: Run, move: (go: () => void) => void) => Promise<void> }) {
  const { setup } = useStudio();
  const { adapters } = useRecords();
  const toast = useToast();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  // Source and planner follow the backend until the user picks one.
  const [backend, setBackend] = useState<Backend>('checking');
  const [scenes, setScenes] = useState<CodeSceneOption[]>([]);
  const [scenesError, setScenesError] = useState('');
  const [sourceChoice, setSource] = useState<Source>();
  const [plannerChoice, setPlanner] = useState<Planner>();
  // What the student reads: the simulator's exact state, or its own joints plus what the robot's camera reports.
  const [observation, setObservation] = useState<'state' | 'robot_view'>('state');

  const [sceneId, setSceneId] = useState(wanted ?? '');
  const [codeName, setCodeName] = useState<string>();
  const [position, setPosition] = useState('5');
  const [yaw, setYaw] = useState('0');
  const [varyFriction, setVaryFriction] = useState(false);
  const [frictionLow, setFrictionLow] = useState('0.8');
  const [frictionHigh, setFrictionHigh] = useState('1.2');
  const [iterations, setIterations] = useState(3);
  const [development, setDevelopment] = useState(8);
  const [heldOut, setHeldOut] = useState(16);
  const [adding, setAdding] = useState('');
  const [check, setCheck] = useState<Check>({ phase: 'idle' });
  const [turn, setTurn] = useState(0);
  const lastChecked = useRef('');

  const [fixtureName, setFixtureName] = useState<string>();
  const [preset, setPreset] = useState<Preset>('pen-into-open-pouch');
  const [variation, setVariation] = useState(0.02);
  const [split, setSplit] = useState('3:6/10');

  async function loadScenes() {
    try {
      setScenes(await api<CodeSceneOption[]>('/teacher-student/scenes'));
      setScenesError(''); setBackend('ready');
    } catch (problem) {
      if (problem instanceof ApiError && problem.status === 404) setBackend('old');
      else { setBackend(current => (current === 'ready' ? current : 'error')); setScenesError((problem as Error).message); }
    }
  }
  useEffect(() => { void loadScenes(); }, []);
  useEffect(() => { if (wanted) { setSceneId(wanted); setSource('code'); } }, [wanted]);

  const source: Source = backend === 'ready' ? sourceChoice ?? 'code' : 'fixture';
  // A backend that predates the planner field always plans with Claude. Otherwise the default plan is the starting choice: in every
  // measurement so far the Claude planner took 1.5 to 3 times as long and did not beat it (docs/teacher-student.md).
  const planner: Planner = backend === 'ready' ? plannerChoice ?? 'default' : 'claude';
  const claude = !!status?.claude.configured;
  const scene = scenes.find(item => item.id === sceneId && item.selectable);

  const range = useMemo((): { value?: TsRandomization; error?: string; field?: 'position' | 'yaw' | 'friction' } => {
    const x = Number(position), angle = Number(yaw), low = varyFriction ? Number(frictionLow) : 1, high = varyFriction ? Number(frictionHigh) : 1;
    if (!position.trim() || !Number.isFinite(x) || x < 0 || x > 30) return { field: 'position', error: 'The position range must be between 0 and 30 cm.' };
    if (!yaw.trim() || !Number.isFinite(angle) || angle < 0 || angle > 180) return { field: 'yaw', error: 'The yaw range must be between 0 and 180 degrees.' };
    if (varyFriction && (!frictionLow.trim() || !frictionHigh.trim() || !Number.isFinite(low) || !Number.isFinite(high) || low < 0.25 || high > 2 || low > high)) return { field: 'friction', error: 'The friction scale range must run from low to high within 0.25 and 2.0.' };
    return { value: { pos_xy_m: +(x / 100).toFixed(5), yaw_deg: angle, friction_scale: [low, high] } };
  }, [position, yaw, varyFriction, frictionLow, frictionHigh]);
  const rangeKey = range.value ? JSON.stringify(range.value) : '';
  const checkKey = scene && rangeKey ? `${scene.id}|${scene.program_sha256}|${rangeKey}` : '';

  // The scene check runs at once when a scene is picked, and 600 ms after the last range change. Any change closes the request,
  // which stops the check on the backend.
  useEffect(() => {
    if (source !== 'code' || !checkKey) { lastChecked.current = ''; setCheck({ phase: 'idle' }); return; }
    const key = checkKey, id = sceneId, body = { randomization: JSON.parse(rangeKey) };
    const same = lastChecked.current === id;
    lastChecked.current = id;
    setCheck(current => ({ phase: 'waiting', key, report: same ? current.report : undefined }));
    const controller = new AbortController();
    const timer = setTimeout(() => {
      setCheck(current => ({ ...current, phase: 'running' }));
      api<TsPreflight>(`/teacher-student/scenes/${id}/preflight`, body, controller.signal)
        .then(report => { if (!controller.signal.aborted) setCheck({ phase: 'done', key, report }); })
        .catch(problem => { if (!controller.signal.aborted) setCheck({ phase: 'error', key, error: (problem as Error).message }); });
    }, same ? 600 : 0);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [source, checkKey, turn]); // eslint-disable-line react-hooks/exhaustive-deps

  const checking = check.phase === 'waiting' || check.phase === 'running';
  const eligible = check.phase === 'done' && check.key === checkKey && !!check.report?.eligible;
  const defaultName = source === 'code' ? (scene ? `${scene.name.slice(0, 86)} → Student` : 'Code scene → Student')
    : (planner === 'default' ? 'Default-plan ' : 'Opus 5.5 ') + (preset === 'pen-into-open-pouch' ? 'Franka Contact Pen -> Student' : 'Wide-Workspace Policy Improvement');
  const name = (source === 'code' ? codeName : fixtureName) ?? defaultName;
  const claudeMissing = planner === 'claude' && !claude;
  const notConnected = !status ? 'The planner status is not known yet.' : 'Claude Code is not connected.';
  const orDefault = !status ? 'The planner status is not known yet. Wait, or choose the default plan.' : 'Claude Code is not connected: choose the default plan, or sign in on the backend machine.';
  const reason = source === 'code'
    ? !scene ? 'Pick a scene first.' : range.error ? 'Fix the ranges first.' : checking ? 'Waiting for the scene check.' : check.phase === 'error' ? 'The scene check did not finish.' : !eligible ? 'The scene check found a blocker.'
      : claudeMissing ? orDefault : !name.trim() ? 'Enter a run name.' : ''
    : claudeMissing ? (backend === 'ready' ? orDefault : notConnected) : !name.trim() ? 'Enter a run name.' : '';
  const disabled = busy || backend === 'checking' || !!reason;

  async function start() {
    setBusy(true); setError('');
    const move = ifStillHere();
    try {
      let created: Run;
      if (source === 'code') {
        created = await api<Run>('/teacher-student/runs', {
          name: name.trim(), source_scene_id: sceneId, planner, randomization: range.value, ...(observation === 'robot_view' ? { student_observation: observation } : {}),
          max_iterations: iterations, dev_episodes: development, holdout_episodes: heldOut,
        });
        toast(`Run started on ${scene?.name} with ${planner === 'default' ? 'the default plan (no LLM)' : 'Claude Opus 5.5 (high effort)'}.`);
      } else {
        const [max_iterations, dev_episodes, holdout_episodes] = SPLITS[split];
        let payload: Scene = { ...setup.scene, embodiment: 'cartesian-gripper-v1', variation }, task: string | null = null, horizon = 220;
        if (preset === 'pen-into-open-pouch') {
          const { suggested_scene } = await api<{ suggested_scene: Scene }>('/tasks/pen-into-open-pouch');
          payload = { ...suggested_scene, objects: suggested_scene.objects?.map(item => (item.id === 'pen' ? { ...item, variation } : item)) };
          task = 'pen-into-open-pouch'; horizon = 250;
        }
        // A backend without authored-scene support rejects unknown fields, so it gets exactly the original body.
        const body = { name: name.trim(), scene: payload, task_id: task, eval_horizon_steps: horizon, max_iterations, dev_episodes, holdout_episodes };
        created = await api<Run>('/teacher-student/runs', backend === 'ready' ? { ...body, planner } : body);
        toast(planner === 'default' ? 'Run started with the default plan (no LLM).' : 'Run started with Claude Opus 5.5 (high effort).');
      }
      await onStarted(created, move);
    } catch (problem) { setError((problem as Error).message); } finally { setBusy(false); }
  }
  async function addExample(key: string) {
    setAdding(key); setError('');
    try { const created = await api<{ id: string }>(`/teacher-student/examples/${key}`, {}); await loadScenes(); setSceneId(created.id); toast('Example scene added. The scene check is running.'); } catch (problem) { setError((problem as Error).message); } finally { setAdding(''); }
  }

  if (backend === 'checking') return hidden ? null : <Loading label="Loading run sources…" />;
  const plannerField = backend === 'ready' && (
    <Group label="Planner" hint={planner === 'default' ? 'A fixed plan. It needs no LLM and no login.' : <>Slower, with no measured gain yet. Uses the saved Claude Code CLI login; the studio reads and stores no credentials. {status?.claude.message}</>}>
      <Segmented block label="Planner" items={[{ id: 'default', label: 'Default plan (no LLM)' }, { id: 'claude', label: `Claude Opus 5.5${status && !claude ? ' (not connected)' : ''}` }]} value={planner} onChange={setPlanner} />
    </Group>
  );
  return (
    <div className="tc-new" hidden={hidden}>
      <Card title="New Teacher → Student run" foot={<>
        <span className="grow tc-why" role="status">{reason || (source === 'code' ? 'Ready. The run goes into the queue and can be cancelled.' : 'Ready. When the run completes, its best checkpoint replaces the one served as Policy v2.')}</span>
        <Button variant="primary" icon={Play} busy={busy} disabled={disabled} onClick={start}>Start run</Button>
      </>}>
        <div className="stack">
          <div className="stack tight">
            <Segmented block label="Run source" items={[{ id: 'code', label: 'Authored code scene', disabled: backend !== 'ready' }, { id: 'fixture', label: 'Built-in fixture task' }]} value={source} onChange={setSource} />
            {backend === 'old' && <Notice tone="warn">Authored scenes need a backend restart.</Notice>}
            {backend === 'error' && <Notice tone="fail" actions={<Button size="sm" onClick={() => void loadScenes()}>Try again</Button>}>Authored scenes could not be loaded: {scenesError}</Notice>}
          </div>

          {source === 'code' ? <>
            <div className="stack tight">
              <Group label="Scene (code-native, from Scene builder)"><ScenePicker scenes={scenes} selected={scene} onSelect={setSceneId} onReload={() => void loadScenes()} /></Group>
              {sceneId && !scene && <Notice tone="warn">The scene in this address is not in the list of usable code scenes. Pick another.</Notice>}
              {scenesError && <Notice tone="fail">{scenesError}</Notice>}
              <div className="row wrap small"><span className="muted">Add an actuator-only example:</span>{EXAMPLES.map(item => <Button key={item.key} size="sm" icon={Plus} busy={adding === item.key} disabled={!!adding} onClick={() => addExample(item.key)}>{item.label}</Button>)}</div>
            </div>
            <Field label="Run name"><input value={name} maxLength={100} onChange={event => setCodeName(event.target.value)} /></Field>
            <fieldset><legend>What changes between starts</legend>
              <div className="tc-fields">
                <Field label="Position range, ± cm" error={range.field === 'position' && range.error}><input type="number" min={0} max={30} step={0.5} value={position} onChange={event => setPosition(event.target.value)} /></Field>
                <Field label="Yaw range, ± degrees" error={range.field === 'yaw' && range.error}><input type="number" min={0} max={180} step={1} value={yaw} onChange={event => setYaw(event.target.value)} /></Field>
                <div className="stack tight" style={{ gap: 6 }}>
                  <Checkbox checked={varyFriction} onChange={setVaryFriction}>Vary the friction scale</Checkbox>
                  <div className="row"><input className="input" type="number" aria-label="Lowest friction scale" min={0.25} max={2} step={0.05} disabled={!varyFriction} value={varyFriction ? frictionLow : '1'} onChange={event => setFrictionLow(event.target.value)} /><span className="muted small">to</span><input className="input" type="number" aria-label="Highest friction scale" min={0.25} max={2} step={0.05} disabled={!varyFriction} value={varyFriction ? frictionHigh : '1'} onChange={event => setFrictionHigh(event.target.value)} /></div>
                  {range.field === 'friction' && <p className="hint" role="alert" style={{ color: 'var(--fail)' }}>{range.error}</p>}
                </div>
              </div>
            </fieldset>
            <fieldset><legend>How it is taught and tested</legend>
              <div className="tc-fields two">
                {plannerField}
                <Group label="Student observes" hint={observation === 'state' ? "Joint positions and every free object's exact pose: privileged simulator state, not images." : 'Its own joints and what the robot_view camera reports: an ideal detector, not pixels.'}>
                  <Segmented block label="Student observes" items={[{ id: 'state', label: 'Simulator state' }, { id: 'robot_view', label: 'Robot camera' }]} value={observation} onChange={setObservation} />
                </Group>
              </div>
              <div className="tc-fields">
                <Pick label="Teacher iterations, at most" values={[1, 2, 3, 4]} value={iterations} onChange={setIterations} />
                <Pick label="Development starts" values={[4, 6, 8, 12, 16]} value={development} onChange={setDevelopment} />
                <Pick label="Held-out starts" values={[8, 12, 16, 24]} value={heldOut} onChange={setHeldOut} />
              </div>
              <p className="hint">Development starts choose the student and stop the loop early once it reaches the target. Held-out starts only measure it.</p>
            </fieldset>
          </> : <>
            <Field label="Task and physics"><select value={preset} onChange={event => { const next = event.target.value as Preset; setPreset(next); setVariation(next === 'pen-into-open-pouch' ? 0.02 : 0.14); setFixtureName(undefined); }}><option value="pen-into-open-pouch">Franka Panda: pen into open pouch (simulated two-finger contact)</option><option value="block-to-tray">Cartesian gripper: block to tray (idealised grasp)</option></select></Field>
            <div className="tc-fields two">
              <Field label="Run name"><input value={name} maxLength={100} onChange={event => setFixtureName(event.target.value)} /></Field>
              <Field label="Pose variation, ± m"><input type="number" min={0.004} max={0.15} step={0.002} value={variation} onChange={event => setVariation(+event.target.value)} /></Field>
            </div>
            <Group label="Teacher iterations and starts"><Segmented block label="Teacher iterations and starts" items={Object.entries(SPLITS).map(([id, [most, dev, held]]) => ({ id, label: <><span className="num">{most}</span> iterations, <span className="num">{dev}/{held}</span> starts</>, title: `${most} iterations, ${dev} development starts, ${held} held-out starts` }))} value={split} onChange={setSplit} /><p className="hint">{SPLITS[split][0]} iterations at most, {SPLITS[split][1]} development starts, {SPLITS[split][2]} held-out starts.</p></Group>
            {plannerField}
            {backend !== 'ready' && <p className="hint">This backend always plans with Claude. {status?.claude.message}</p>}
          </>}
          {error && <Notice tone="fail" title="The run did not start." onDismiss={() => setError('')}>{withoutPaths(error)}</Notice>}
        </div>
      </Card>

      <div className="stack tc-aside">
        {source === 'code' && <Card title="Scene check" sub={scene ? `Task checks: ${scene.outcome_ids.map(humanize).join(', ') || 'none recorded'}` : undefined} edge={check.phase === 'done' && check.report ? (check.report.eligible ? 'pass' : 'fail') : checking ? 'run' : undefined}
          tools={<>{check.phase === 'done' && check.report && <Badge tone={check.report.eligible ? 'pass' : 'fail'} dot>{check.report.eligible ? 'Eligible' : 'Blocked'}</Badge>}{!!checkKey && !checking && <Button size="sm" icon={RotateCw} onClick={() => setTurn(value => value + 1)}>Check again</Button>}</>}>
          <div className="stack" aria-live="polite" style={{ gap: 12 }}>
            {scene && ownChecksFailed(scene) && <Notice tone="warn">This scene did not pass its own checks in Scene builder (status: {scene.verification_status}). The check below decides whether it can be the teacher.</Notice>}
            {!scene ? <Empty compact title="Pick a scene to check it">The check runs the scene's controller, a do-nothing policy, a replay of the controller's commands and six test starts at the chosen ranges, all in the sandbox.</Empty> : range.error ? <p className="hint">Fix the ranges to check the scene.</p> : null}
            {checking && <div className="notice run" role="status"><StatusGlyph status="running" /><div className="grow">Checking the scene: nominal episode, do-nothing policy, replay, then six test starts at these ranges. Changing the scene or a range stops this check and starts another.</div></div>}
            {check.phase === 'error' && <Notice tone="fail" title="The scene check could not run.">{withoutPaths(check.error ?? '')}</Notice>}
            {check.report && <div className={checking ? 'tc-stale' : undefined} aria-busy={checking}>{checking && <p className="hint" style={{ marginBottom: 8 }}>Result at the previous ranges:</p>}<SceneCheck report={check.report} /></div>}
          </div>
        </Card>}
        <Card title="What this run does"><div className="stack tight soft">
          {source === 'code' ? <>
            <p>The scene's own scripted controller is the teacher. A small neural student is trained on its demonstrations {observation === 'state' ? "to map a time phase and the simulator's position state (joint positions and the exact pose of every free object) to actuator commands. Those inputs are privileged simulator state, not camera images." : 'to map a time phase, its own joints and what the robot_view camera reports about the objects to actuator commands. The camera is an ideal detector (seen or not, and where), not pixels. The student gets no object pose from the simulator.'}</p>
            <p>The student is then compared with the scripted teacher, an open-loop replay of one episode and a student trained on one demonstration, all on the same held-out starts.</p>
            <p className="hint">Students trained on code scenes are not served over <code>robot-harness-v2</code> and are never activated.</p>
          </> : <>
            <p>{planner === 'default' ? 'A fixed default plan (no LLM) lays out' : 'Claude Opus 5.5 inspects development failures (never the held-out seeds) and designs'} physics-verified demonstration curricula. The studio trains an action-chunking neural student on them and serves it over <code>robot-harness-v2</code>.</p>
            <p>The student reads privileged simulator state, not camera images. Trained policies are marked <code>paradigm: fine-tuned</code> and kept separate from fixed-weight in-context learning.</p>
            <p className="hint">{status?.active_policy ? <>{servingOf({ ...status.active_policy, active: true }, adapters).kind === 'serving' ? 'Served now as Policy v2' : 'Chosen for Policy v2, not being served'}: <a href={to('checkpoints', status.active_policy.policy_id)}>{status.active_policy.name}</a>.</> : 'No checkpoint is chosen for Policy v2 now.'}</p>
          </>}
        </div></Card>
      </div>
    </div>
  );
}
