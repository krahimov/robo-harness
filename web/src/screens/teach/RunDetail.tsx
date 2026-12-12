/** One run as an evidence page: the verdict, who was compared, how it got there, and where every part came from. */
import { History, Square } from 'lucide-react';
import { Badge, Button, Card, Hash, KeyValues, Notice, StatusBadge, StatusGlyph } from '../../ui';
import { Meter } from '../../ui/charts';
import { dateTime, duration, embodimentName } from '../../ui/format';
import { to } from '../../shell/router';
import { useStudio } from '../../studio/store';
import { Comparison, PairedEvidence, StressCases } from './Comparison';
import { Findings, StateWrites } from './SceneCheck';
import { Stages } from './Stages';
import { belowTeacher, bestOf, isCode, isLive, progressOf, rangeText, realizedText, seedRange, verdictOf, withoutPaths, type Policy, type Run } from '../../studio/teacher';

type Scene = { embodiment?: string };
const embodimentOf = (run: Run) => run.source?.embodiment ?? (run as Run & { scene?: Scene }).scene?.embodiment;

function Verdict({ run }: { run: Run }) {
  const verdict = verdictOf(run), { result } = run;
  const failed = run.status === 'failed' || (!!run.error && run.status !== 'interrupted');
  const edge = verdict.tone === 'neutral' || verdict.tone === 'accent' ? undefined : verdict.tone;
  const blockers = run.preflight?.blockers ?? [];
  return (
    <Card edge={edge} label="Result" className="tc-verdict">
      <div role={failed || run.status === 'blocked' ? 'alert' : undefined} className="stack" style={{ gap: 10 }}>
        <header>{verdict.tone !== 'neutral' && <StatusGlyph size={18} status={{ pass: 'pass', fail: 'fail', warn: 'unknown', run: 'running', accent: 'running' }[verdict.tone]} />}<h3>{verdict.text}</h3>{failed && run.error_type && <code className="muted">{run.error_type}</code>}
          {belowTeacher(run) && <Badge tone="warn" title="The verdict only compares the student with open-loop replay. The scripted teacher is the controller the student learned from.">Below the scripted teacher: {result!.holdout.best.passes}/{result!.holdout.best.episodes} against {result!.holdout.teacher.passes}/{result!.holdout.teacher.episodes}</Badge>}
          {result?.planner_stopped && <Badge tone="warn" title={withoutPaths(result.planner_stopped.reason)}>Planner failed before iteration {result.planner_stopped.iteration}</Badge>}
        </header>
        {result ? <>
          <p className="tc-sentence">{result.sentence}</p>
          {!!result.disturbance?.moved_in_both && <p className="soft"><strong>Object moved during the episode:</strong> scripted teacher <span className="num">{result.disturbance.teacher.passes}/{result.disturbance.teacher.episodes}</span>, kept student <span className="num">{result.disturbance.student.passes}/{result.disturbance.student.episodes}</span>. This check never changes the verdict.</p>}
        </>
          : failed ? <pre className="tc-error">{withoutPaths(run.error || run.message || 'The run failed without an error message.')}</pre>
            : run.status === 'blocked' ? <><p className="soft">No student was trained and nothing was measured.{!blockers.length && run.message ? ' ' + run.message : ''}</p><Findings blockers={blockers} warnings={run.preflight?.warnings ?? []} /><StateWrites assist={run.preflight?.assist} /></>
              : run.status === 'interrupted' ? <p className="soft">{run.error || run.message}</p> : <p className="tc-sentence">{run.message}</p>}
        {run.status === 'completed' && !result && <p className="hint">This run compared pass counts only. It recorded no paired test, so it has no verdict against replay.</p>}
        {isCode(run) && result && <p className="hint">{result.scope ?? "What this rests on: the task checks and the scripted controller are this scene's own code. The harness checks that the controller only sends actuator commands, that doing nothing fails the task checks on every start used here, and it never tells the scene which starts are held-out. It cannot check that the task checks measure what their names say, and the scene's code runs in the same process as the checks, so this result assumes a scene that was not written to mislead it."}</p>}
      </div>
    </Card>
  );
}

function Progress({ run }: { run: Run }) {
  const { system } = useStudio();
  const waiting = system?.lanes.flatMap(lane => lane.waiting).find(job => job.id === run.id);
  const progress = progressOf(run.message);
  return (
    <Card edge="run" label="Progress" className="tc-verdict">
      <div className="stack" style={{ gap: 10 }} role="status">
        <header><StatusGlyph status={run.status} size={18} /><h3>{run.status === 'queued' ? (waiting?.position ? `Waiting, number ${waiting.position} in the queue` : 'Waiting to start') : 'Running'}</h3></header>
        <p className="tc-sentence">{run.message}</p>
        {waiting?.reason && <p className="hint">{waiting.reason}</p>}
        {progress && <div className="row"><Meter who="run" label="Episodes in this step" value={progress.done} max={progress.total} /><span className="num small">{progress.done}/{progress.total}</span></div>}
      </div>
    </Card>
  );
}

function Setup({ run }: { run: Run }) {
  const { preflight, randomization } = run, code = isCode(run), best = bestOf(run);
  const reads = (best ?? run.iterations[0])?.metrics.obs_segments_used;
  const startOnly = (run.result?.student_state_input ?? (best ?? run.iterations[0])?.train_config?.state_input) === 'start';
  const realized = run.realized_randomization?.holdout, embodiment = embodimentOf(run);
  return (
    <Card title="What was tested">
      <KeyValues left items={[
        code && ['Physics', <>Actuator-only (MuJoCo). <span className="muted">The controller and the student act only through actuator commands; any other state write is reverted, and one found in any episode ends the run as blocked.</span></>],
        !code && ['Physics', <>{embodimentName(embodiment)} in MuJoCo. <span className="muted">{embodiment === 'cartesian-gripper-v1' ? 'The Cartesian gripper is an idealised grasp: an object sticks when it is close.' : 'Simulated two-finger contact.'}</span></>],
        code && ['Control rate', preflight?.control ? <><span className="num">{preflight.control.hz ?? '—'}<span className="unit">Hz</span></span>, {preflight.control.ticks ?? '—'} ticks per episode ({preflight.control.duration_s ?? '—'} s)</> : isLive(run) ? 'not selected yet' : 'not selected'],
        code ? ['Student reads', reads?.length ? <><code>{reads.join(', ')}</code> <span className="muted">{run.student_observation === 'robot_view' ? 'Its own joints and what the robot_view camera reports about the objects (an ideal detector: seen or not, and where; not pixels). No object pose from the simulator.' : 'Privileged simulator state, no cameras.'}</span>{startOnly && <> <strong>At the first tick only</strong>, then the clock: the kept student plans from where things start and does not react to anything afterwards.</>}</> : isLive(run) ? 'not trained yet' : 'no student was trained']
          : ['Student reads', 'Privileged simulator state, not camera images.'],
        run.iterations.length > 0 && ['Weights', <>Updated by training: <code>fine-tuned</code>. <span className="muted">Not in-context learning.</span></>],
        randomization && ['Evaluation range', <>{rangeText(randomization)}{realized && <span className="muted">. Realized on the {realized.distinct_starts ?? run.holdout_seeds.length} distinct held-out starts: {realizedText(realized)}</span>}</>],
        ['Serving', code ? <>Never served over <code>robot-harness-v2</code> and never activated.</> : <>Served over <code>robot-harness-v2</code>. The best checkpoint is activated when a run completes.</>],
      ]} />
    </Card>
  );
}

function Provenance({ run }: { run: Run }) {
  const { source } = run;
  return (
    <Card title="Provenance" tools={<a className="btn sm" href={to('runs', 'teacher-student', run.id)}><History size={13} />Evidence trail</a>}>
      <KeyValues left items={[
        ['Run', <Hash value={run.id} />],
        source ? ['Source scene', <><a href={to('build', source.scene_id)}>{source.scene_name}</a> <span className="muted">{embodimentName(source.embodiment)}</span></>] : ['Source', 'Built-in fixture task'],
        source && ['Scene program', <Hash value={source.program_sha256} />],
        ['Development seeds', <span className="num">{seedRange(run.dev_seeds)}</span>],
        ['Held-out seeds', <span className="num">{seedRange(run.holdout_seeds)}</span>],
        run.iterations.length > 0 && ['Policies', <ul>{run.iterations.map(item => <li key={item.policy_id} className="row between"><a href={to('checkpoints', item.policy_id)}>Iteration {item.iteration}{item.iteration === 0 && ', 1-demo student'}</a><Hash value={item.metrics.policy_sha256} /></li>)}</ul>],
      ]} />
    </Card>
  );
}

export function RunDetail({ run, policies, busy, cancelling, onCancel, onActivate }: { run: Run; policies: Policy[]; busy: boolean; cancelling: boolean; onCancel: () => void; onActivate: (id: string) => void }) {
  const live = isLive(run);
  return (
    <div className="tc-detail">
      <header className="tc-head">
        <div className="grow"><div className="row wrap"><h2>{run.name}</h2><StatusBadge status={run.status} /></div>
          <p className="small muted">{isCode(run) ? 'Code scene' : 'Fixture task'}{run.source && <>, <a href={to('build', run.source.scene_id)}>{run.source.scene_name}</a></>}. Started {dateTime(run.created_at)}{run.finished_at && <>, took <span className="num">{duration((+new Date(run.finished_at) - +new Date(run.created_at)) / 1000)}</span> with any wait in the queue</>}.</p></div>
        {live && <Button variant="danger" size="sm" icon={Square} disabled={cancelling} onClick={onCancel}>{cancelling ? 'Cancel requested' : 'Cancel run'}</Button>}
      </header>
      {live ? <Progress run={run} /> : <Verdict run={run} />}
      {live && !!run.error && <Notice tone="fail">{withoutPaths(run.error)}</Notice>}
      <Comparison run={run} />
      <PairedEvidence run={run} />
      <StressCases run={run} />
      <Stages run={run} policies={policies} busy={busy} onActivate={onActivate} />
      <div className="page-grid cols-2 tc-pair"><Setup run={run} /><Provenance run={run} /></div>
    </div>
  );
}
