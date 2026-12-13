/** The loop in the order it ran: scene check, baselines, teacher iterations, result. */
import { useState, type ReactNode } from 'react';
import { Download, Zap } from 'lucide-react';
import { Badge, Button, Card, Hash, More, StatusGlyph, Table, cx } from '../../ui';
import type { Who } from '../../ui/charts';
import { fixed, humanize, integer, modelName, percent, plural } from '../../ui/format';
import type { TsCandidate, TsIteration, TsSplit } from '../../types';
import { to } from '../../shell/router';
import { Passes } from './Comparison';
import { Findings, SceneCheck } from './SceneCheck';
import { bestOf, cm, demosOf, failedChecks, isCode, isLive, planOf, rowsOf, servingOf, servingTone, verdictOf, withoutPaths, type Policy, type Run } from '../../studio/teacher';
import { useRecords } from '../../studio/store';

type State = 'done' | 'failed' | 'stopped' | 'active' | 'waiting';
const GLYPH: Record<State, string> = { done: 'pass', failed: 'fail', stopped: 'unknown', active: 'running', waiting: 'pending' };

function Stage({ state, title, aside, children }: { state: State; title: ReactNode; aside?: ReactNode; children?: ReactNode }) {
  return <li className={cx('tc-stage', state)}><span className="tc-node">{state === 'waiting' ? <i /> : <StatusGlyph status={GLYPH[state]} size={16} />}</span><div><header><h3>{title}</h3>{aside}</header>{children}</div></li>;
}

/** Long planner text stays readable: two lines, and the rest on request. */
function Long({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  const long = text.length > 360;
  return <div><p className={cx('soft', long && !open && 'clamp-2')}>{text}</p>{long && <Button variant="link" size="sm" aria-expanded={open} onClick={() => setOpen(value => !value)}>{open ? 'Show less' : 'Show all'}</Button>}</div>;
}

const Figure = ({ label, value, unit, sub, title }: { label: string; value: ReactNode; unit?: string; sub?: ReactNode; title?: string }) => <div title={title}><dt>{label}</dt><dd className="num">{value}{unit && <span className="unit">{unit}</span>}</dd>{sub && <p>{sub}</p>}</div>;

/** One policy on one set of starts: count, interval, and which checks failed. */
function ResultLine({ name, who, split }: { name: string; who: Who; split?: TsSplit | null }) {
  if (!split) return <div className="tc-line"><span>{name}</span><span className="muted small">not measured</span></div>;
  const failed = failedChecks(split);
  return (
    <div className="tc-line">
      <span><i className={'key-dot tone-' + who} />{name}</span>
      <span className="num tc-count">{split.passes}<span>/{split.episodes}</span></span>
      <Passes split={split} who={who} label={name} />
      <span className="small muted">{failed.length > 0 && <>Failed: {failed.map(([check, count], index) => <span key={check}>{index > 0 && ', '}{humanize(check).toLowerCase()} <span className="num">×{count}</span></span>)}</>}{!failed.length && !!split.shadow_errors && `${split.shadow_errors} not judged: the scripted controller raised`}</span>
    </div>
  );
}

type Failure = NonNullable<TsSplit['failures']>[number];
/** The development starts a student failed, with where the objects were. Held-out starts are never described this way. */
function FailedStarts({ split, seeds }: { split?: TsSplit | null; seeds: number[] }) {
  const failures = split?.failures ?? [];
  if (!failures.length) return null;
  const moved = failures.some(failure => failure.perturbation);
  const offsets = (failure: Failure) => Object.entries(failure.perturbation ?? {}).map(([body, at]) => `${body} x ${cm(at.dx)}, y ${cm(at.dy)} cm${at.dyaw ? `, ${fixed(at.dyaw, 0)}°` : ''}`).join('; ');
  return (
    <More summary={`${plural(failures.length, 'failed development start')}${moved ? ', with object offsets' : ''}`}>
      <Table dense label="Failed development starts" rows={failures} rowKey={failure => String(failure.seed)} columns={[
        { key: 'start', header: 'Start', width: 60, num: true, render: failure => { const at = seeds.indexOf(failure.seed); return <span title={`Seed ${failure.seed}`}>{at < 0 ? failure.seed : at + 1}</span>; } },
        ...(moved ? [{ key: 'offset', header: 'Object offset', num: true, render: (failure: Failure) => offsets(failure) || '—' }] : []),
        { key: 'checks', header: 'Failed checks', render: failure => <span className="soft">{failure.failed_checks.map(humanize).join(', ') || '—'}{failure.shadow_error && ' (scripted controller raised)'}</span> },
      ]} />
    </More>
  );
}

function Candidates({ items }: { items: TsCandidate[] }) {
  if (items.length < 2) return null;
  return (
    <div>
      <h4>{items.length} students were trained on the same data, one was kept</h4>
      <Table dense label="Students trained in this iteration" rows={items} rowKey={item => `${item.state_input}-${item.train_seed}`} columns={[
        { key: 'kind', header: 'Student reads', render: item => <span className="row wrap" title={item.state_input === 'start' ? 'Reads the state at the first tick and the clock only' : 'Reads the state at every tick'}>{item.state_input === 'start' ? 'Start state, then the clock' : 'Current state at every tick'}{item.selected && <Badge tone="accent">Kept</Badge>}</span> },
        { key: 'seed', header: 'Training seed', num: true, align: 'right', render: item => item.train_seed },
        { key: 'dev', header: 'Development', num: true, align: 'right', render: item => `${item.dev.passes}/${item.dev.episodes}` },
        { key: 'checks', header: 'Failed checks', num: true, align: 'right', render: item => item.dev_failed_checks },
        { key: 'rmse', header: 'Validation error', num: true, align: 'right', render: item => fixed(item.val_action_rmse_norm, 4) },
      ]} />
      <p className="hint">The one kept was chosen on the development starts. Only it was run on the held-out starts.</p>
    </div>
  );
}

function Training({ item, code }: { item: TsIteration; code: boolean }) {
  const { metrics: m, synthesis: s } = item;
  const lost = [s.rejected ? `${s.rejected} failed the checks` : '', s.invalid_starts ? `${s.invalid_starts} unusable starts` : '', s.infra_failures ? `${s.infra_failures} runner failures` : ''].filter(Boolean).join(', ');
  const ticks = s.dagger_relabelled_ticks ?? 0;
  return (
    <dl className="tc-figures">
      <Figure label="Demonstrations" value={item.dataset?.demos ?? item.dataset_episodes} sub={item.iteration === 0 ? 'the nominal episode' : code ? `${s.verified} verified in this iteration${lost ? `; ${lost}` : ''}` : `${s.verified} new, ${s.dagger_verified ?? 0} recovery${lost ? `; ${lost}` : ''}`} />
      {code && <Figure label="Relabelled ticks" value={integer(ticks)} title="States a student rollout visited, labelled with the scripted controller's commands" sub={ticks ? `from ${plural(s.dagger_rollouts ?? 0, 'student rollout')}; labels, not verified demonstrations` : 'none used'} />}
      <Figure label="Training" value={integer(m.gradient_updates)} unit="updates" sub={<>{integer(m.samples)} samples, {integer(m.parameters)} parameters, final loss <span className="num">{m.final_train_loss}</span></>} />
      {code ? <Figure label="Validation error" value={fixed(m.val_action_rmse_norm, 4)} title="val_action_rmse_norm" sub={m.val_action_rmse_norm === null || m.val_action_rmse_norm === undefined ? 'no validation split (fewer than 5 episodes)' : `normalized action RMSE, ${plural(m.val_episodes ?? 0, 'episode')} kept out of training`} />
        : <Figure label="Validation error" value={fixed(m.val_pos_rmse_cm, 2)} unit="cm" title="val_pos_rmse_cm and val_gripper_accuracy" sub={`position RMSE; gripper accuracy ${percent(m.val_gripper_accuracy)}`} />}
    </dl>
  );
}

function PolicyFoot({ item, policy, busy, onActivate }: { item: TsIteration; policy?: Policy; busy: boolean; onActivate: (id: string) => void }) {
  const { adapters } = useRecords();
  return (
    <div className="tc-foot">
      <a href={to('checkpoints', item.policy_id)}>Checkpoint</a><Hash value={item.metrics.policy_sha256} />
      <span className="grow" />
      {policy?.servable === false ? <span className="small muted">Not servable: {policy.observation === 'robot_view' ? 'reads its joints and the robot camera' : 'reads privileged simulator state'}</span>
        : policy?.active ? <Badge tone={servingTone(servingOf(policy, adapters).kind)} dot>{servingOf(policy, adapters).badge}</Badge>
          : policy && <Button size="sm" icon={Zap} disabled={busy} title="Serve this checkpoint to the Policy v2 adapter in place of the current one" onClick={() => onActivate(item.policy_id)}>Serve as Policy v2</Button>}
      <a className="btn sm" href={`/api/teacher-student/policies/${item.policy_id}/dataset`} title="The episodes this student was trained on"><Download size={13} />Dataset ZIP</a>
    </div>
  );
}

export function Stages({ run, policies, busy, onActivate }: { run: Run; policies: Policy[]; busy: boolean; onActivate: (id: string) => void }) {
  const code = isCode(run), live = isLive(run), { baselines, preflight } = run;
  const iterations = run.iterations ?? [], first = iterations.find(item => item.iteration === 0), later = iterations.filter(item => item.iteration > 0);
  const best = bestOf(run), verdict = verdictOf(run);
  const policyOf = (id: string) => policies.find(policy => policy.id === id);
  const stopped: State = run.status === 'failed' || run.status === 'blocked' ? 'failed' : 'stopped';
  const working = run.status === 'running' ? +(/^Iteration (\d+)/.exec(run.message)?.[1] ?? 0) : 0;
  const next = working && !iterations.some(item => item.iteration === working) ? working : 0;
  const pending = (done: unknown, reached: unknown): State => done ? 'done' : live ? (run.status === 'running' && reached ? 'active' : 'waiting') : 'stopped';
  const dropped = baselines?.teacher_reference ? [baselines.teacher_reference.dev, baselines.teacher_reference.holdout].reduce((sum, { dropped_starts: d }) => sum + (d ? d.invalid + d.nominal_copy + d.duplicate + (d.idle_pass ?? 0) : 0), 0) : 0;
  const target = run.target_dev_pass_rate;
  return (
    <Card title="How the run went" sub={`${planOf(run)}, up to ${plural(run.max_iterations, 'teacher iteration')}${target ? `, stopping once a student passes ${percent(target)} of the development starts${code ? '' : ' and most stress cases'}` : ''}.`}>
      <ol className="tc-stages">
        {code && <Stage state={preflight ? (preflight.eligible ? 'done' : 'failed') : pending(false, true)} title="Scene check" aside={preflight && <span className="small muted">{preflight.eligible ? 'Eligible' : 'Blocked'}{preflight.control && `, ${preflight.control.hz ?? '—'} Hz`}{preflight.warnings.length > 0 && `, ${plural(preflight.warnings.length, 'warning')}`}</span>}>
          {preflight ? <>
            {preflight.eligible && preflight.probe && <p className="soft">On {preflight.probe.valid_starts} valid test starts the scripted controller passed {preflight.probe.teacher_passes} and open-loop replay {preflight.probe.replay_passes}.</p>}
            {run.status !== 'blocked' && preflight.warnings.length > 0 && <Findings blockers={[]} warnings={preflight.warnings} />}
            <More summary="All checks"><SceneCheck report={preflight} findings={false} /></More>
          </> : <p className="muted">{live ? 'Checks that the scene can be a teacher before anything is trained.' : 'Not recorded.'}</p>}
        </Stage>}
        {run.status !== 'blocked' && <Stage state={pending(baselines, code ? preflight : true)} title="Baselines" aside={baselines && <span className="small muted">development starts</span>}>
          {baselines ? <>
            <div className="tc-lines">{rowsOf(run).filter(row => row.who !== 'student').map(row => <ResultLine key={row.who} name={row.name} who={row.who} split={row.dev} />)}</div>
            {dropped > 0 && <p className="hint">{plural(dropped, 'candidate start')} dropped as invalid, not distinct, or passed by a robot that does nothing.</p>}
            {first && <More summary="Training of the 1-demo student"><div className="stack" style={{ gap: 12 }}><p className="soft">{first.hypothesis}</p><Training item={first} code={code} /><FailedStarts split={first.dev} seeds={run.dev_seeds} /><PolicyFoot item={first} policy={policyOf(first.policy_id)} busy={busy} onActivate={onActivate} /></div></More>}
          </> : <p className="muted">{live ? 'The teacher, the replay and a student trained on one demonstration run on the same starts.' : 'Not reached.'}</p>}
        </Stage>}
        {later.map(item => (
          <Stage key={item.iteration} state="done" title={`Iteration ${item.iteration}`} aside={<><span className="small muted">{modelName(item.teacher_model)}, {demosOf(item)}</span>{item.policy_id === best?.policy_id && <Badge tone="accent">Best student</Badge>}</>}>
            <Long text={item.hypothesis} />
            <Training item={item} code={code} />
            <div className="tc-lines"><ResultLine name="Development starts" who="student" split={item.dev} /><ResultLine name="Held-out starts" who="student" split={item.holdout} />{item.stress && <ResultLine name="Stress cases" who="student" split={item.stress} />}</div>
            {code && <Candidates items={item.candidates ?? []} />}
            <FailedStarts split={item.dev} seeds={run.dev_seeds} />
            <PolicyFoot item={item} policy={policyOf(item.policy_id)} busy={busy} onActivate={onActivate} />
          </Stage>
        ))}
        {next > 0 && <Stage state="active" title={`Iteration ${next}`}><p className="soft">{run.message.replace(/^Iteration \d+[:,]?\s*/, '').replace(/^./, letter => letter.toUpperCase())}</p></Stage>}
        {run.result?.planner_stopped && <Stage state="failed" title={`Planner failed before iteration ${run.result.planner_stopped.iteration}`}><p className="soft">{withoutPaths(run.result.planner_stopped.reason)}</p></Stage>}
        <Stage state={run.status === 'completed' ? 'done' : live ? (baselines && !next && later.length > 0 && run.status === 'running' ? 'active' : 'waiting') : stopped} title={run.status === 'completed' || live ? 'Result' : verdict.text.split(':')[0]}>
          <p className={live ? 'muted' : 'soft'}>{live ? 'Computed from the held-out starts when the loop ends.' : run.status !== 'completed' ? (run.status === 'blocked' ? 'No student was trained and nothing was measured.' : later.length ? `${plural(later.length, 'teacher iteration')} finished before the run ended.` : 'No teacher iteration finished.') : best && best.iteration > 0 ? `Kept the student from iteration ${best.iteration}.${run.result ? ` ${verdict.text}.` : ''}` : 'No teacher iteration beat the 1-demo student.'}</p>
        </Stage>
      </ol>
    </Card>
  );
}
