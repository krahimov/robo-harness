/** One checkpoint: how it did, where it came from, what it reads, and whether the files on disk still match. */
import { Fragment, useMemo, useState, type ReactNode } from 'react';
import { ChevronRight, Download, FileX2, Zap } from 'lucide-react';
import { Badge, Button, Card, Hash, KeyValues, Loading, Notice, Stat, Stats, StatusGlyph, cx } from '../../ui';
import { IntervalAxis, IntervalBar, SeedGrid } from '../../ui/charts';
import { bytes, dateTime, embodimentName, fixed, humanize, integer, modelName, percent, plural } from '../../ui/format';
import { useLoad, type RunTrace } from '../../studio/records';
import { useRecords, useStudio } from '../../studio/store';
import { Page } from '../../shell/Page';
import { to } from '../../shell/router';
import { failedChecks, interval, rangeText, rate, realizedText, type Run } from '../../studio/teacher';
import { contendersOf, isBaseline, isFixture, isKept, observes, runNameOf, servingOf, servingTone, stepName, type Checkpoint, type TrainConfig } from './checkpoints';

const Num = ({ children, unit }: { children: ReactNode; unit?: string }) => <span className="num">{children}{unit && <span className="unit">{unit}</span>}</span>;
const range = (split: { passes: number; episodes: number; ci95?: [number, number] }) => { const [low, high] = interval(split); return `${Math.round(low * 100)} to ${Math.round(high * 100)}%`; };

function Lineage({ policy, run }: { policy: Checkpoint; run?: Run }) {
  const split = policy.holdout_eval, item = run?.iterations.find(entry => entry.policy_id === policy.id);
  const steps: { role: string; name: ReactNode; meta: ReactNode; href?: string; current?: boolean }[] = [
    run?.source ? { role: 'Source scene', name: run.source.scene_name, meta: embodimentName(run.source.embodiment), href: to('build', run.source.scene_id) }
      : policy.source_scene_id ? { role: 'Source scene', name: 'Open the scene', meta: policy.source_scene_id.slice(0, 8), href: to('build', policy.source_scene_id) }
        : { role: 'Source', name: 'Built-in fixture task', meta: embodimentName((run as { scene?: { embodiment?: string } } | undefined)?.scene?.embodiment) },
    { role: 'Run', name: runNameOf(policy, run), meta: run ? dateTime(run.created_at) : 'not in the records', href: run && to('teach', policy.run_id) },
    { role: 'Iteration', name: isBaseline(policy) ? 'Baseline, before any iteration' : stepName(policy.iteration), meta: `${plural(item?.dataset?.demos ?? policy.training_episodes, 'demonstration')}${item?.dataset?.relabelled_episodes ? `, ${item.dataset.relabelled_episodes} relabelled` : ''}`, href: run && to('teach', policy.run_id) },
    { role: `Checkpoint, ${policy.paradigm}`, name: <span className="num">{policy.policy_sha256.slice(0, 10)}</span>, meta: dateTime(policy.created_at), current: true },
    { role: 'Evaluation', name: split ? <><span className="num">{split.passes} of {split.episodes}</span> held-out starts</> : 'Not measured', meta: split ? `95% interval ${range(split)}` : '', href: to('runs', 'teacher-student', policy.run_id) },
  ];
  return <ol className="ck-line" aria-label="Where this checkpoint came from">{steps.map((step, index) => {
    const body = <><span>{step.role}</span><strong>{step.name}</strong><small>{step.meta}</small></>;
    return <Fragment key={step.role}>{index > 0 && <li aria-hidden className="ck-arrow"><ChevronRight size={15} /></li>}<li className={cx(step.current && 'current')} aria-current={step.current ? 'step' : undefined}>{step.href ? <a href={step.href}>{body}</a> : <div>{body}</div>}</li></Fragment>;
  })}</ol>;
}

function HeldOut({ policy, run }: { policy: Checkpoint; run?: Run }) {
  const rows = run ? contendersOf(run) : [];
  const item = run?.iterations.find(entry => entry.policy_id === policy.id);
  const seeds = rows.some(row => row.split?.per_seed?.length);
  const failed = failedChecks(item?.dev);
  if (!rows.length) return null;
  return (
    <Card title="Against everything else in its run" sub="The same held-out starts for every row. No start here was used to train or to choose a student." flush>
      <div className="table-wrap"><table className={cx('table ck-rows', seeds && 'seeds-on')} aria-label="Held-out result of every policy in this run">
        <thead><tr><th>Policy</th><th>Passed</th><th>95% interval<IntervalAxis /></th>{seeds && <th>Start by start</th>}</tr></thead>
        <tbody>{rows.map(row => {
          const mine = row.policyId === policy.id;
          return <tr key={row.key} aria-selected={mine || undefined}>
            <td><div className="ck-who"><i className={'key-dot tone-' + row.who} /><div>{row.policyId && !mine ? <a className="row-link" href={to('checkpoints', row.policyId)}>{row.name}</a> : <strong>{row.name}</strong>}<small>{mine ? `This checkpoint${row.policyId === run!.best_policy_id && !isBaseline(policy) ? ', kept by its run' : ''}` : row.note}</small></div></div></td>
            <td className="num ck-count">{row.split ? <>{row.split.passes}<span>/{row.split.episodes}</span></> : '—'}</td>
            <td className="ck-bar">{row.split ? <><IntervalBar who={row.who} rate={rate(row.split)} ci={interval(row.split)} label={row.name} /><span className="num">{percent(rate(row.split))}<span className="unit">{range(row.split)}</span></span></> : <span className="muted">not measured</span>}</td>
            {seeds && <td><SeedGrid label={row.name} cells={(row.split?.per_seed ?? []).map((start, index) => ({ key: String(start.seed), seed: start.seed, status: start.not_judged ? 'unknown' : start.passed ? 'pass' : 'fail', title: `Start ${index + 1}, seed ${start.seed}: ${start.not_judged ? 'not judged' : start.passed ? 'passed' : 'failed'}` }))} /></td>}
          </tr>;
        })}</tbody>
      </table></div>
      <div className="ck-below">
        {seeds ? <p className="ck-key"><span><i className="seed pass" />passed every check</span><span><i className="seed fail" />failed</span></p> : <p className="hint">This run kept counts only, not a result per start.</p>}
        {failed.length > 0 && <p className="small"><span className="muted">On the development starts this student failed: </span>{failed.map(([check, count], index) => <span key={check}>{index > 0 && ', '}{humanize(check).toLowerCase()} <span className="num">×{count}</span></span>)}.</p>}
        <p className="hint">Replay plays recorded commands back. It is a baseline, not a learned policy and not in-context learning.</p>
      </div>
    </Card>
  );
}

function Stress({ policy }: { policy: Checkpoint }) {
  const split = policy.stress_eval;
  if (!split) return null;
  return (
    <Card title="Stress cases" sub="Fixed changes to the task, one attempt each" tools={<span className="num">{split.passes}<span className="muted">/{split.episodes}</span></span>}>
      {split.cases?.length ? <ul className="ck-cases">{split.cases.map(item => <li key={item.id}><StatusGlyph status={item.passed ? 'pass' : 'fail'} size={14} /><span className="grow">{item.label}{!item.passed && item.failed_checks?.length ? <small>{item.failed_checks.map(check => humanize(check).toLowerCase()).join(', ')}</small> : null}</span><span className="small muted">{item.passed ? 'Passed' : 'Failed'}</span></li>)}</ul> : <p className="hint">This run kept the count only.</p>}
    </Card>
  );
}

const SEGMENTS: Record<string, [string, string]> = {
  phase: ['Clock', 'how far the episode is'], qpos: ['Positions', 'joints and free objects'], qvel: ['Velocities', 'joints and free objects'], act: ['Actuator state', ''], sensordata: ['Scene sensors', ''], robot_view: ['Robot camera', 'seen or not, and where in the frame'],
};

function Observation({ policy, config }: { policy: Checkpoint; config?: TrainConfig }) {
  const reads = observes(policy);
  const used = new Set(policy.obs_segments_used ?? policy.metrics.obs_segments_used);
  const segments = (policy.obs_layout ?? []).filter(segment => segment.size > 0);
  const total = segments.reduce((sum, segment) => sum + segment.size, 0);
  return (
    <Card title="What it reads and sends" tools={<Badge tone={reads.privileged ? 'warn' : 'neutral'}>{reads.privileged ? 'Privileged state' : 'Robot camera'}</Badge>}>
      <div className="stack" style={{ gap: 12 }}>
        <p className="soft">{reads.text}</p>
        {policy.state_input === 'start' && <Notice tone="warn" title="It reads the state at the first tick only.">After that it follows the clock. It plans from where things start and does not react to anything that happens later.</Notice>}
        {segments.length > 0 && <div className="ck-obs">
          <div aria-hidden>{segments.map(segment => <i key={segment.name} className={cx(used.has(segment.name) && 'on')} style={{ flexGrow: segment.size }} />)}</div>
          <ul>{segments.map(segment => { const [name, note] = SEGMENTS[segment.name] ?? [humanize(segment.name), '']; const on = used.has(segment.name); return <li key={segment.name} className={cx(on && 'on')}><i aria-hidden /><span className="grow">{name}{note && <span className="muted"> {note}</span>}</span><span className="num">{segment.size}</span><span className="small">{on ? 'read' : 'not read'}</span></li>; })}</ul>
          <p className="hint">{total} values are recorded per tick. {policy.observation === 'robot_view' ? 'Of the positions it reads its own joints, never an object.' : ''}</p>
        </div>}
        <KeyValues items={[
          policy.act_dim !== undefined && ['Sends', <><Num>{policy.act_dim}</Num> actuator commands</>],
          !policy.act_dim && !!config?.action_space && ['Sends', config.action_space === 'eef_delta' ? 'Gripper pose change per step' : config.action_space === 'eef_abs' ? 'Absolute gripper pose' : config.action_space],
          policy.control_hz !== undefined && ['Control rate', <Num unit="Hz">{policy.control_hz}</Num>],
          !!config?.chunk_size && ['Plans ahead', <><Num>{config.chunk_size}</Num> steps, sends <Num>{config.execute_steps}</Num> before planning again</>],
          !!policy.physics && ['Physics', policy.physics === 'actuator-only' ? 'Acts through actuator commands only' : policy.physics],
          !policy.physics && ['Physics', 'MuJoCo fixture task'],
        ]} />
      </div>
    </Card>
  );
}

/** A planner can write a page. Two lines say enough until someone asks for the rest. */
function Plan({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  const long = text.length > 320;
  return <div className="ck-plan"><p className={cx('soft', long && !open && 'clamp-2')}>{text}</p>{long && <Button variant="link" size="sm" aria-expanded={open} onClick={() => setOpen(value => !value)}>{open ? 'Show less' : 'Show all'}</Button>}</div>;
}

function Training({ policy, run, config }: { policy: Checkpoint; run?: Run; config?: TrainConfig }) {
  const m = policy.metrics, item = run?.iterations.find(entry => entry.policy_id === policy.id), tried = item?.candidates?.length ?? 0;
  const realized = run?.realized_randomization?.train;
  const planner = policy.teacher_model === 'default-plan' ? 'Default plan (no LLM)' : isBaseline(policy) ? 'None, the baseline has no plan' : `${modelName(policy.teacher_model)}${policy.teacher_effort && policy.teacher_effort !== 'none' ? `, ${policy.teacher_effort} effort` : ''}`;
  return (
    <Card title="Training">
      {policy.hypothesis && <Plan text={policy.hypothesis} />}
      <div className="ck-train">
        <KeyValues items={[
          ['Weights', <><code>{policy.paradigm}</code>, {policy.initialization === 'random' ? 'from random weights' : 'starting weights not recorded'}</>],
          ['Planned by', planner],
          ['Episodes', <Num>{policy.training_episodes}</Num>],
          ['Samples', <Num>{integer(m.train_samples ?? m.samples)}{m.val_samples ? <span className="unit">+ {integer(m.val_samples)} for validation</span> : ''}</Num>],
          ['Gradient updates', <Num>{integer(m.gradient_updates)}</Num>],
          ['Parameters', <Num>{integer(m.parameters)}</Num>],
          ['Final training loss', <Num>{m.final_train_loss}</Num>],
          m.val_pos_rmse_cm !== undefined ? ['Validation, position error', <Num unit="cm">{fixed(m.val_pos_rmse_cm, 3)}</Num>] : ['Validation, action error', m.val_action_rmse_norm === null || m.val_action_rmse_norm === undefined ? 'none, fewer than 5 episodes' : <Num unit="normalized">{fixed(m.val_action_rmse_norm, 4)}</Num>],
          m.val_gripper_accuracy !== undefined && ['Validation, gripper accuracy', <Num>{percent(m.val_gripper_accuracy, 1)}</Num>],
          !!m.dead_features && ['Inputs that never changed', <Num>{m.dead_features}</Num>],
        ]} />
        {config ? <KeyValues items={[
          ['Network', <><Num>{config.num_blocks}</Num> {config.num_blocks === 1 ? 'block' : 'blocks'} of <Num>{config.hidden_dim}</Num> units</>],
          ['Epochs', <Num>{config.epochs}</Num>],
          ['Batch size', <Num>{config.batch_size}</Num>],
          ['Learning rate', <Num>{config.learning_rate}</Num>],
          ['Weight decay', <Num>{config.weight_decay}</Num>],
          ['Observation noise', <Num>{config.obs_noise_std}</Num>],
          ['Training seed', <Num>{config.seed}</Num>],
          config.command_table !== undefined && ['Command table', config.command_table ? 'used' : 'not used'],
          !!policy.randomization && ['Starts varied by', rangeText(policy.randomization)],
          !!realized && !isBaseline(policy) && ['Reached in training', realizedText(realized)],
        ]} /> : <p className="hint">The network settings of this checkpoint were not recorded in its run.</p>}
      </div>
      {tried > 1 && <p className="hint" style={{ marginTop: 10 }}>{tried} students were trained in this iteration. This one was chosen on the development starts, and only it was run on the held-out starts.</p>}
    </Card>
  );
}

function Serving({ policy }: { policy: Checkpoint }) {
  const { adapters } = useRecords();
  const state = servingOf(policy, adapters), adapter = adapters.find(item => item.id === 'policy_v2');
  const reason = policy.observation === 'robot_view' ? 'reads its joints and the robot camera' : 'reads privileged simulator state';
  return (
    <Card title="Serving" edge={state.kind === 'serving' ? 'pass' : undefined} tools={<Badge tone={servingTone(state.kind)} dot={state.kind !== 'never' && state.kind !== 'servable'}>{state.badge}</Badge>}>
      <div className="stack tight">
        {state.kind === 'never' && <p className="soft">It was trained on an authored code scene and {reason}, so it is never served over <code>robot-harness-v2</code>. Its run measured it in the sandbox instead.</p>}
        {state.kind === 'servable' && <p className="soft">Selecting it replaces the checkpoint that the student server loads for the Policy v2 adapter. It changes no record and you can select another one at any time.</p>}
        {state.kind === 'serving' && <p className="soft">The connected Policy v2 server reports this checkpoint. Runs that use the adapter record it as fine-tuned.</p>}
        {state.kind === 'mismatch' && <p className="soft">It is selected, but the connected server reports <strong>{String(adapter?.details?.model ?? 'no model name')}</strong>. A bridge other than the student server ignores this choice.</p>}
        {state.kind === 'selected' && <p className="soft">It is selected, but no server answers the Policy v2 adapter, so nothing runs it now. Start <code>integrations/policy_v2/student_server.py</code> and set <code>STUDIO_POLICY_V2_ENDPOINT</code>.</p>}
        {state.kind !== 'never' && <p><a href={to('adapters')}>How to connect Policy v2</a></p>}
      </div>
    </Card>
  );
}

function Files({ policy }: { policy: Checkpoint }) {
  const { value: trace, error, reload } = useLoad<RunTrace>(`/runs/teacher-student/${policy.run_id}`);
  const check = trace?.checks.find(item => item.recorded === policy.policy_sha256);
  const files = useMemo(() => trace?.files.filter(file => file.record?.id === policy.id) ?? [], [trace, policy.id]);
  const archive = files.find(file => file.role.startsWith('Training set'));
  const sameArchive = isFixture(policy) && archive?.sha256 ? archive.sha256 === policy.dataset_sha256 : null;
  return (
    <Card title="Hashes and files" edge={check && !check.ok ? 'fail' : undefined} sub="Read from disk when this page opened" tools={<a className="btn sm" href={to('runs', 'teacher-student', policy.run_id)}>Evidence trail</a>}>
      <dl className="ck-hashes">
        <div><dt>Weights</dt><dd><Hash value={policy.policy_sha256} length={16} />{check ? check.ok ? <p className="ck-ok"><StatusGlyph status="pass" size={13} />Matches the digest recomputed from the file</p>
          : <p className="ck-bad"><StatusGlyph status="fail" size={13} />{check.recomputed ? <>The file gives <Hash value={check.recomputed} /></> : 'The weights could not be read'}</p> : trace && <p className="ck-unknown"><StatusGlyph status="unknown" size={13} />Not recomputed, the weights file is missing</p>}</dd></div>
        <div><dt>Training set</dt><dd><Hash value={policy.dataset_sha256} length={16} />{sameArchive === true ? <p className="ck-ok"><StatusGlyph status="pass" size={13} />Matches the archive on disk</p> : sameArchive === false ? <p className="ck-bad"><StatusGlyph status="fail" size={13} />The archive on disk has another hash</p> : !isFixture(policy) && <p className="hint">Covers the episodes, not the ZIP container, so it differs from the file hash below.</p>}</dd></div>
        {policy.program_sha256 && <div><dt>Scene program</dt><dd><Hash value={policy.program_sha256} length={16} /></dd></div>}
      </dl>
      {error ? <Notice tone="fail" title="The files could not be checked." actions={<Button size="sm" onClick={reload}>Try again</Button>}>{error}</Notice>
        : !trace ? <Loading compact label="Hashing the files…" />
          : !files.length ? <p className="hint">The run has no files for this checkpoint.</p>
            : <ul className="ck-files">{files.map(file => {
              const name = file.path.split('/').at(-1), role = file.role.replace(/, iteration \d+$/, '');
              return <li key={file.path} className={cx(!file.exists && 'gone')}><div className="grow">{role}<small className="num">{name}</small></div>{file.exists ? <><span className="num">{bytes(file.bytes)}</span><Hash value={file.sha256} /></> : <span className="ck-unknown"><FileX2 size={13} />{isFixture(policy) && name === 'policy.json' ? 'Fixture checkpoints have none' : 'Missing on disk'}</span>}</li>;
            })}</ul>}
      <p className="ck-id"><span>Checkpoint id</span><Hash value={policy.id} /></p>
    </Card>
  );
}

export function CheckpointDetail({ policy, run, policies, onActivate }: { policy: Checkpoint; policies: Checkpoint[]; run?: Run; onActivate: (id: string) => void }) {
  const { busy } = useStudio();
  const { adapters } = useRecords();
  const item = run?.iterations.find(entry => entry.policy_id === policy.id) as { train_config?: TrainConfig; plan?: { train_config?: TrainConfig } } | undefined;
  const config = item?.train_config ?? item?.plan?.train_config;
  const { holdout_eval: held, dev_eval: dev, stress_eval: stress, metrics: m } = policy;
  const serving = servingOf(policy, adapters), current = policies.find(entry => entry.active);
  return (
    <Page screen="checkpoints" title={`${runNameOf(policy, run)}, ${stepName(policy.iteration).toLowerCase()}`}
      badge={<span className="ck-badges"><Badge tone="accent" title="Training changed the weights. This is not in-context learning.">Fine-tuned</Badge>{isKept(policy, run) && <Badge>Kept by its run</Badge>}{policy.active && <Badge tone={servingTone(serving.kind)} dot>{serving.badge}</Badge>}</span>}
      actions={<>
        <a className="btn" href={`/api/teacher-student/policies/${policy.id}/dataset`} title="The episodes this student was trained on"><Download size={15} />Dataset ZIP</a>
        {serving.kind === 'servable' && <Button variant="primary" icon={Zap} disabled={busy} title={current ? `Replaces ${current.name}` : 'The student server loads this checkpoint'} onClick={() => onActivate(policy.id)}>Serve as Policy v2</Button>}
      </>}>
      <Stats label="Result and training">
        <Stat label="Held-out starts" value={held ? held.passes : '—'} unit={held && `of ${held.episodes}`} sub={held ? `95% interval ${range(held)}` : 'not measured'} tone={held && held.passes === 0 ? 'fail' : undefined} />
        <Stat label="Development starts" value={dev ? dev.passes : '—'} unit={dev && `of ${dev.episodes}`} sub={dev ? 'used to choose a student' : 'not measured'} />
        {stress && <Stat label="Stress cases" value={stress.passes} unit={`of ${stress.episodes}`} sub="fixed changes to the task" />}
        <Stat label="Trained on" value={policy.training_episodes} unit={policy.training_episodes === 1 ? 'episode' : 'episodes'} sub={`${integer(m.samples)} samples`} />
        <Stat label="Parameters" value={integer(m.parameters)} sub={`${integer(m.gradient_updates)} gradient updates`} />
        <Stat label="Reads" value={<span className="ck-word">{observes(policy).short}</span>} sub={observes(policy).note} />
      </Stats>
      <Lineage policy={policy} run={run} />
      {run?.status === 'failed' && <Notice tone="warn" title="Its run failed after this checkpoint was saved.">The numbers here were measured before that. <a href={to('teach', run.id)}>Open the run</a></Notice>}
      <div className="ck-detail">
        <div className="stack"><HeldOut policy={policy} run={run} /><Stress policy={policy} /><Training policy={policy} run={run} config={config} /></div>
        <div className="stack"><Serving policy={policy} /><Observation policy={policy} config={config} /><Files policy={policy} /></div>
      </div>
    </Page>
  );
}
