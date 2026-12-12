/** One scene: its recording and checks, then how it was made and what used it. */
import { useMemo, type ReactNode } from 'react';
import { Boxes } from 'lucide-react';
import { Badge, Button, Card, Empty, Hash, KeyValues, More, Notice, Stat, StatusBadge, StatusGlyph, Stats } from '../../ui';
import { SeedGrid } from '../../ui/charts';
import { dateTime, embodimentName, humanize, integer, percent, plural, tidyNumbers } from '../../ui/format';
import type { Artifact, TaskSpec } from '../../types';
import { useLoad, type RunRow } from '../../studio/records';
import { distinct, useWorkbench } from '../../workbench/model';
import { Workbench } from '../../workbench/Workbench';
import { to } from '../../shell/router';
import { originOf } from '../build/scene';
import { HARNESS, NO_ROBOT, OWN_ROBOT, outcomeOf, PHYSICS, type SceneRow } from './records';

const Num = ({ children, unit }: { children: ReactNode; unit?: string }) => <span className="num">{children}{unit && <span className="unit">{unit}</span>}</span>;
const BUILDERS: Record<string, string> = { code: 'MuJoCo code', mujoco: 'Studio scene program', blender: 'Blender build' };
const VERDICT: Record<string, string> = { student_better: 'better than replay', no_difference: 'no difference from replay', replay_better: 'replay was better' };

const unique = (task?: TaskSpec) => task && { ...task, requirements: distinct(task.requirements) };
function Recording({ row, below }: { row: SceneRow; below: ReactNode }) {
  const { record } = row;
  const load = useLoad<Artifact>('/artifacts/' + record.artifact_id);
  const artifact = useMemo<Artifact | undefined>(() => load.value && { ...load.value, task: unique(load.value.task ?? record.task) }, [load.value, record]);
  const outcomes = useMemo(() => distinct(record.verification?.outcomes ?? []), [record]);
  const wb = useWorkbench({ artifact, artifactId: artifact && record.artifact_id, outcomes });
  if (load.error) return <><Notice tone="fail" title="The recording did not load." actions={<Button size="sm" onClick={load.reload}>Try again</Button>}>{load.error}</Notice>{below}</>;
  return <Workbench wb={wb} name={row.name} below={below} loading={load.loading} />;
}

function PhysicsAudit({ row }: { row: SceneRow }) {
  const { record, checks } = row;
  const outcomes = (record.verification?.outcomes ?? []).filter(outcome => PHYSICS.includes(outcome.id));
  const { writes, penetration } = record.verification?.physics ?? {};
  if (!checks.length) return null;
  if (!outcomes.length) return <Card title="Physics audit"><p className="hint">This scene was recorded without the audit, so nothing here says whether its motion came from actuators alone. {record.builder === 'code' ? 'Running its code again in the builder runs the audit.' : 'The studio audits scenes written as MuJoCo code.'}</p></Card>;
  const bad = outcomes.some(outcome => outcome.status === 'fail');
  return (
    <Card title="Physics audit" sub="Measured by the studio, not by the scene's author" edge={bad ? 'fail' : outcomes.every(outcome => outcome.status === 'pass') ? 'pass' : 'warn'} foot="It checks that motion comes from actuators and contact. It does not judge whether the actuators are plausible.">
      <ul className="sc-audit">{outcomes.map(outcome => <li key={outcome.id}><StatusGlyph size={14} status={outcome.status} /><span>{tidyNumbers(outcome.explanation.replaceAll('`', ''))}</span></li>)}</ul>
      {(writes || penetration) && <KeyValues items={[
        writes?.ok && ['Simulator state written by the controller', writes.detected ? <Num>{integer(writes.steps)} of {integer(writes.total_steps)} steps</Num> : <>never, in <Num>{integer(writes.total_steps)}</Num> steps</>],
        writes?.ok && ['Model changed during the run', writes.model_mutated ? 'yes' : 'no'],
        writes && !writes.ok && ['State-write audit', writes.error ?? 'did not finish'],
        penetration?.ok && penetration.max_excess_m !== undefined && ['Deepest overlap beyond the start pose', <Num unit="mm">{(penetration.max_excess_m * 1000).toFixed(1)}</Num>],
        penetration?.ok && penetration.limit_m !== undefined && ['Allowed', <><Num unit="mm">{(penetration.limit_m * 1000).toFixed(0)}</Num>{penetration.sustain_s !== undefined && <>, deeper only for under <Num unit="s">{penetration.sustain_s}</Num></>}</>],
        penetration?.ok && ['Shape pairs checked', <Num>{integer(penetration.pairs)} over {integer(penetration.frames_checked)} frames{penetration.complete === false && ', not complete'}</Num>],
        penetration && !penetration.ok && ['Overlap audit', penetration.error ?? 'did not finish'],
      ]} />}
    </Card>
  );
}

function Brief({ row: { record } }: { row: SceneRow }) {
  const description = record.spec?.description;
  return (
    <Card title="Brief">
      <div className="stack" style={{ gap: 12 }}>
        <blockquote className="sc-quote">{record.prompt || 'No prompt was written.'}</blockquote>
        {record.image_ids.length > 0 && <div className="sc-photos">{record.image_ids.map((id, index) => <a key={id} href={`/api/references/${id}/image`} target="_blank" rel="noreferrer"><img loading="lazy" src={`/api/references/${id}/image`} alt={`Reference photo ${index + 1}`} /></a>)}</div>}
        {!!record.measurements?.length && <KeyValues items={record.measurements.map(item => [item.label, <Num unit={item.unit}>{item.value}</Num>])} />}
        {description && description !== record.prompt && <div><h3 className="sc-label">The author's description</h3><p className="soft">{description}</p></div>}
        {!!record.spec?.assumptions.length && <More summary={plural(record.spec.assumptions.length, 'stated assumption')}><ul className="sc-bullets">{record.spec.assumptions.map((text, index) => <li key={index}>{text}</li>)}</ul></More>}
      </div>
    </Card>
  );
}

function Authoring({ row }: { row: SceneRow }) {
  const { record } = row;
  const log = record.progress ?? [];
  return (
    <Card title="Authoring">
      <KeyValues items={[
        ['Model', record.model ? row.modelLabel : `None. ${row.modelLabel}`],
        ['Builder', BUILDERS[record.builder ?? ''] ?? 'not recorded'],
        ['World', embodimentName(record.embodiment)],
        ['Robot', row.robot === OWN_ROBOT ? 'written in the scene itself' : row.robot === NO_ROBOT ? 'not recorded' : row.robot],
        record.builds != null && ['Simulation builds', <Num>{record.builds}</Num>],
        record.usage?.output_tokens != null && ['Tokens written', <Num>{integer(record.usage.output_tokens)}</Num>],
        record.blender && ['Blender', <Num>{record.blender.version}, {record.blender.visual_meshes} meshes, {record.blender.collision_shapes} collision shapes</Num>],
        row.status !== 'ready' && log.length > 0 && ['Last message', log[log.length - 1].message],
        ['Created', dateTime(row.createdAt)],
        ['Record', <Hash value={row.id} />],
      ]} />
      {log.length > 0 && <More summary={plural(log.length, 'progress message')}><ol className="sc-log">{log.map((entry, index) => <li key={index}>{entry.message}</li>)}</ol></More>}
    </Card>
  );
}

const Revisions = ({ row, family }: { row: SceneRow; family: SceneRow[] }) => family.length < 2 ? null : (
  <Card title="Revisions" sub={`${family.length} scenes from one start`} flush>
    <ol className="list">{family.map(item => <li key={item.id}><a className="list-item" href={to('scenes', item.id)} aria-current={item.id === row.id || undefined}><span className="row between"><strong className="truncate"><span className="num muted">r{item.revision}</span> {item.name}</strong><StatusBadge {...outcomeOf(item)} /></span><span className="row between small muted"><span className="truncate">{item.record.prompt}</span><span className="num sc-fixed">{item.revision > 1 && `from r${family.find(other => other.id === item.record.parent_id)?.revision ?? '?'}, `}{dateTime(item.createdAt)}</span></span></a></li>)}</ol>
  </Card>);

function Runs({ runs }: { runs: RunRow[] }) {
  return (
    <Card title="Teacher → Student runs" sub="Runs that trained a student from this scene. Held-out starts passed by the kept student." flush={runs.length > 0}>
      {runs.length ? <ul className="list">{runs.map(run => (
        <li key={run.id}><a className="list-item sc-run" href={to('teach', run.id)}>
          <span className="row between"><strong className="truncate">{run.name}</strong><StatusBadge status={run.status} /></span>
          {run.resolved ? <span className="row wrap small"><Num>{run.passes}/{run.resolved}</Num><SeedGrid size="sm" label="Held-out starts" cells={run.cells} />{run.ci95 && <span className="muted">95% interval <span className="num">{percent(run.ci95[0])} to {percent(run.ci95[1])}</span></span>}</span> : null}
          <span className="row between small muted"><span>{run.verdict ? VERDICT[run.verdict] ?? humanize(run.verdict) : run.error ? run.error.split('\n')[0] : 'no verdict'}</span><span className="num">{dateTime(run.created_at)}</span></span>
        </a></li>))}</ul>
        : <p className="hint">No run has used this scene. Start one from <a href={to('teach')}>Teacher → Student</a>.</p>}
    </Card>
  );
}

const MISSING: Record<string, [string, string]> = {
  draft: ['This is a saved brief', 'No model has been asked to write it yet. Open it in the builder to generate the scene.'],
  queued: ['Waiting for the author model', 'The recording appears here when the scene has been built.'],
  running: ['The author model is writing this scene', 'The recording appears here when the scene has been built.'],
  interrupted: ['Generation stopped', 'The brief is saved. Open it in the builder to generate it again.'],
  cancelled: ['Generation was cancelled', 'The brief is saved. Open it in the builder to generate it again.'],
  failed: ['There is no recording', 'The author model did not finish a scene that runs. The brief is saved, so it can be generated again from the builder.'],
};

export function SceneDetail({ row, family, runs, runsError }: { row: SceneRow; family: SceneRow[]; runs: RunRow[]; runsError?: string }) {
  const { record, checks } = row;
  const telemetry = record.verification && (record.verification as { telemetry?: Artifact['telemetry'] }).telemetry;
  const own = useMemo(() => checks.filter(check => !HARNESS.includes(check.id.split('#')[0])), [checks]);
  const missing = MISSING[row.status] ?? MISSING.failed;
  const last = record.progress?.[record.progress.length - 1]?.message;
  // With a recording these sit under the picture, so that the column next to the read-outs is not empty.
  const cards = (
    <div className="sc-cards">
      <div className="stack"><Brief row={row} /><PhysicsAudit row={row} /></div>
      <div className="stack">{runsError ? <Card title="Teacher → Student runs"><Notice tone="warn">The run history did not load. {runsError}</Notice></Card> : (record.artifact_id || runs.length > 0) && <Runs runs={runs} />}<Revisions row={row} family={family} /><Authoring row={row} /></div>
    </div>);
  return (
    <div className="sc-detail">
      <div className="row wrap sc-facts"><Badge outline>{row.modelLabel}</Badge><Badge outline>{row.robot === NO_ROBOT ? 'Robot not recorded' : row.robot === OWN_ROBOT ? 'Robot built in the scene' : row.robot}</Badge>{row.revisions > 1 && <Badge outline>Revision {row.revision} of {row.revisions}</Badge>}<span className="small muted num">{dateTime(row.createdAt)}</span></div>
      {record.error && <Notice tone={row.status === 'failed' ? 'fail' : 'warn'} title={row.status === 'interrupted' ? 'Interrupted.' : 'The scene was not generated.'}>{record.error}</Notice>}
      {checks.length > 0 && <Stats label="Scene facts">
        <Stat label="Checks passed" value={row.passed} unit={`of ${checks.length}`} tone={row.verdict === 'fail' ? 'fail' : row.verdict === 'pass' ? 'pass' : 'warn'} sub={own.length ? `${own.length} ${originOf(record)}` : 'all measured by the studio'} />
        {row.length && <Stat label="Length" value={row.length.seconds.toFixed(1)} unit="s" sub={`${row.length.frames} frames`} />}
        {telemetry?.nbody !== undefined && <Stat label="Bodies" value={telemetry.nbody} sub={`${telemetry.ngeom} geoms`} />}
        {telemetry?.nu !== undefined && <Stat label="Actuators" value={telemetry.nu} sub={`${telemetry.nv} degrees of freedom`} />}
        {telemetry?.max_body_motion !== undefined && <Stat label="Largest motion" value={Math.round(telemetry.max_body_motion * 1000)} unit="mm" sub="of any one body" />}
      </Stats>}
      {record.artifact_id ? <Recording row={row} below={cards} /> : <><Card label="Recording"><Empty icon={Boxes} title={missing[0]}>{missing[1]}{last && (row.status === 'running' || row.status === 'queued') && <> {last}</>}</Empty></Card>{cards}</>}
    </div>
  );
}
