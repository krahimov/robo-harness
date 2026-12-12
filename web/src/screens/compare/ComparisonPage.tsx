/** One comparison: the counts, the seeds behind them, what was changed and what was held the same. */
import { useEffect, useRef } from 'react';
import { CopyPlus, Download, GitCompareArrows, Square } from 'lucide-react';
import { Button, Card, Empty, Hash, KeyValues, Loading, More, Notice, StatusBadge, Table, useToast } from '../../ui';
import { Meter } from '../../ui/charts';
import { adapterName, dateTime, duration, embodimentName, humanize, shortId, withoutPaths } from '../../ui/format';
import { api } from '../../types';
import { saveBlob } from '../../studio/records';
import { useRecords, useStudio } from '../../studio/store';
import { Page } from '../../shell/Page';
import { go, to } from '../../shell/router';
import { centimetres, changedAnywhere, changes, compilerName, isWithheld, seedSpan, useComparison, usesCompiler, whoIs, WITHHELD, type Comparison } from '../../studio/comparisons';
import { ChangeNote, MatrixKey, Results, SeedMatrix } from './parts';

export function ComparisonPage({ id }: { id: string }) {
  const { value: item, error, reload } = useComparison(id);
  const { perform, refresh, refreshSystem } = useStudio();
  const toast = useToast();
  // When the last attempt is judged, the sidebar and the experiments list need the new records too.
  const before = useRef<string>(undefined);
  useEffect(() => {
    if (before.current === 'running' && item && item.status !== 'running') { void refresh(); void refreshSystem(); toast(item.status === 'completed' ? 'Every attempt has been judged.' : `The comparison ended: ${item.status}.`, item.status === 'completed' ? 'pass' : 'fail'); }
    before.current = item?.status;
  }, [item, refresh, refreshSystem, toast]);

  if (!item) return <Page screen="compare" title="Comparison">{!error ? <Loading label="Loading the comparison…" /> : /not found/i.test(error) ? <Empty icon={GitCompareArrows} title="This comparison does not exist" action={<Button onClick={() => go('compare')}>All comparisons</Button>}>It may belong to another data folder.</Empty> : <Notice tone="fail" title="Could not load the comparison." actions={<Button size="sm" onClick={reload}>Try again</Button>}>{error}</Notice>}</Page>;
  const { conditions, seeds } = item;
  const running = item.status === 'running', withheld = isWithheld(item);
  const recorded = conditions.reduce((sum, condition) => sum + condition.recorded, 0), planned = conditions.reduce((sum, condition) => sum + condition.planned, 0);
  const broken = conditions.filter(condition => condition.error);
  return (
    <Page screen="compare" title={item.name} badge={<StatusBadge status={item.status} />}
      actions={<>
        {running && <Button variant="danger" icon={Square} onClick={() => perform(async () => { await api(`/comparisons/${id}/cancel`, {}); toast('Cancellation requested. An attempt already being judged may finish first.'); reload(); })}>Cancel all</Button>}
        {conditions.length > 0 && <Button icon={Download} disabled={withheld} title={withheld ? WITHHELD : 'All conditions with their attempts and verdicts, as JSON'} onClick={() => perform(async () => { saveBlob(new Blob([JSON.stringify(await api(`/comparisons/${id}/export`), null, 2)], { type: 'application/json' }), `context-comparison-${id}.json`); toast('Exported the comparison with its experiments.'); })}>Export evidence</Button>}
        {conditions.length > 0 && <Button icon={CopyPlus} title="Open the form with these conditions and seeds that nothing has used yet" onClick={() => go('compare', 'new', id)}>Repeat on new seeds</Button>}
      </>}>
      <div className="stack">
        {error && <Notice tone="warn" actions={<Button size="sm" onClick={reload}>Try again</Button>}>The last update did not arrive. What you see was loaded earlier.</Notice>}
        {item.error && <Notice tone="warn" title="Interrupted.">{withoutPaths(item.error)}</Notice>}
        {item.study_id && <Notice title={`${humanize(item.study_phase ?? 'phase')} phase of a study.`} actions={<a className="btn sm" href={to('studies', item.study_id)}>Open the study</a>}>{withheld ? 'Its verdicts stay hidden until every attempt has finished.' : item.study_phase === 'confirm' ? item.status === 'completed' ? 'The study page applies the registered decision rule to these counts.' : 'It did not finish, so the study has no result and these verdicts are not counted.' : 'Its counts are for planning and are never part of the study’s result.'}</Notice>}
        {running && <div className="cc-progress" role="status"><span>{recorded} of {planned} attempts recorded</span><Meter who="run" label="Attempts recorded" value={recorded} max={planned} /><span className="muted small">Conditions run one after the other in the experiment queue.</span></div>}
        {broken.map(condition => <Notice key={condition.experiment_id} tone="fail" title={`“${condition.name}” ${condition.status === 'interrupted' ? 'was interrupted' : 'failed'}.`} actions={<a className="btn sm" href={to('workspace', condition.experiment_id)}>Open</a>}>{withoutPaths(condition.error!)}</Notice>)}
        {!conditions.length && <Empty icon={GitCompareArrows} title="Nothing was recorded" action={<Button onClick={() => go('compare', 'new')}>Set up a new comparison</Button>}>This comparison stopped before any condition was queued.</Empty>}
        {conditions.length > 0 && <div className="cc-body">
          <div className="stack">
            <Card flush title="Passes by condition" sub={`First verdict of every attempt on ${seeds.length === 1 ? 'seed' : `the same ${seeds.length} seeds,`} ${seedSpan(seeds)}`}><Results conditions={conditions} withheld={withheld} /></Card>
            <Card title="Seed by seed" sub={withheld ? 'The same start in every column.' : 'The same start in every column. Choose a cell to open that recording in the workspace.'}><SeedMatrix conditions={conditions} seeds={seeds} withheld={withheld} /><MatrixKey words={seeds.length <= 12} withheld={withheld} /></Card>
            <Experiments item={item} />
          </div>
          <div className="stack"><Changed item={item} /><Same item={item} /></div>
        </div>}
      </div>
    </Page>
  );
}

const Different = () => <span className="cc-diff">changed</span>;
function Changed({ item }: { item: Comparison }) {
  const { demos } = useRecords();
  const changed = changedAnywhere(item.conditions);
  const nameOf = (id: string) => demos.find(demo => demo.id === id);
  return (
    <Card title="What changes" sub={changed.length ? `Between conditions: ${changed.join(', ')}` : 'Nothing but the name'}>
      <div className="stack" style={{ gap: 12 }}>
        <ul className="cc-changes">{item.conditions.map((condition, index) => {
          const different = index ? changes(item.conditions[0], condition) : [];
          const demoChange = different.some(change => change.includes('demonstrations'));
          return (
            <li key={condition.experiment_id}>
              <strong><i className={'key-dot tone-' + whoIs(condition.adapter)} />{condition.name}</strong>
              <KeyValues items={[
                ['Adapter', <>{adapterName(condition.adapter)}{different.includes('adapter') && <Different />}</>],
                usesCompiler(condition.adapter) && ['Compiler', condition.demo_ids.length ? <>{compilerName(condition.context_strategy)}{different.includes('context compiler') && <Different />}</> : <span className="muted">no context to compile</span>],
                ['Context', <>{condition.demo_ids.length ? condition.demo_ids.map((id, order) => { const demo = nameOf(id); return <span key={id} className="cc-demo">{condition.demo_ids.length > 1 && <span className="num muted">{order + 1}</span>}<a href={to('demonstrations', id)}>{demo?.name ?? shortId(id)}</a>{demo && <span className="num muted">seed {demo.scene.seed}</span>}</span>; }) : 'no demonstrations'}{demoChange && <Different />}</>],
              ]} />
            </li>
          );
        })}</ul>
        <ChangeNote conditions={item.conditions} />
        {item.note && <p className="hint">{item.note}</p>}
        {item.conditions.some(condition => condition.adapter === 'replay') && <p className="hint">Trajectory replay repeats a recorded demonstration. It is a baseline: it does not learn and it is not in-context learning.</p>}
      </div>
    </Card>
  );
}

function Same({ item }: { item: Comparison }) {
  const data = useRecords();
  const judge = data.judges.find(judge => judge.id === item.judge_id) ?? data.experiments.find(run => run.id === item.conditions[0]?.experiment_id)?.judge;
  const task = data.experiments.find(run => run.id === item.conditions[0]?.experiment_id)?.task;
  return (
    <Card title="Held the same" sub="For every condition">
      <KeyValues items={[
        ['Robot', embodimentName(item.scene.embodiment)],
        ['Task', task ? `${task.name}${task.version ? `, v${task.version}` : ''}` : item.task_id ? humanize(item.task_id) : 'Original block to tray'],
        ['Judge', judge ? <a href={to('judges', judge.id)}>{judge.name}, v{judge.version}</a> : shortId(item.judge_id)],
        ['Seeds', <><span className="num">{seedSpan(item.seeds)}</span></>],
        ['Start positions', <span className="num">{centimetres(item.scene.variation)}<span className="unit">cm</span></span>],
        ['Time budget', <span className="num">{item.horizon_steps}<span className="unit">control steps</span></span>],
        ['Created', dateTime(item.created_at)],
        ['Code', item.runtime?.revision ? <><Hash value={item.runtime.revision} length={7} />{item.runtime.dirty && <span className="muted"> with local edits</span>}</> : <span className="muted">not recorded</span>],
      ]} />
      <div className="stack" style={{ gap: 10, marginTop: 10 }}>
        <More summary="Instruction sent to the models"><p className="soft">{item.instructions || 'None'}</p></More>
        <a className="small" href={to('runs', 'comparison', item.id)}>Evidence trail: recompute every count from its records</a>
        <p className="hint">Rates and intervals use pass and fail verdicts only. Unknown outcomes and judge errors stay visible and are left out. The first verdict counts, even if an attempt is judged again later.{item.scene.embodiment === undefined || item.scene.embodiment === 'cartesian-gripper-v1' ? ' The Cartesian gripper is an idealised grasp.' : ''}</p>
      </div>
    </Card>
  );
}

function Experiments({ item }: { item: Comparison }) {
  const { experiments } = useRecords();
  const rows = item.conditions.map(condition => ({ condition, run: experiments.find(run => run.id === condition.experiment_id) }));
  const seconds = (start?: string, end?: string) => (start && end ? (Date.parse(end) - Date.parse(start)) / 1000 : null);
  return (
    <Card flush className="cc-runs" title="Experiments behind it" sub="Each condition is an experiment of its own, with its recordings, verdicts and reviews">
      <Table label="Experiments behind this comparison" dense rows={rows} rowKey={row => row.condition.experiment_id} onOpen={row => go('workspace', row.condition.experiment_id)} columns={[
        { key: 'name', header: 'Condition', render: ({ condition }) => <a className="row-link" href={to('workspace', condition.experiment_id)} title="Open in the workspace">{condition.name}</a> },
        { key: 'status', header: 'State', render: ({ condition }) => <StatusBadge status={condition.status} /> },
        { key: 'recorded', header: 'Attempts', render: ({ condition }) => <span className="num">{condition.recorded}<span className="unit">of {condition.planned}</span></span> },
        { key: 'took', header: 'Took', render: ({ run }) => { const time = run && seconds(run.started_at ?? run.created_at, run.finished_at); return time === null || time === undefined ? <span className="muted">{run?.status === 'running' || run?.status === 'queued' ? 'not finished' : 'not recorded'}</span> : <span className="num" title={run!.started_at ? undefined : 'This run did not store when it left the queue, so the time counts from when it was asked for.'}>{time < 0.1 ? 'under 0.1 s' : duration(time)}{!run!.started_at && <span className="unit">incl. queue</span>}</span>; } },
        { key: 'id', header: 'Id', render: ({ condition }) => <Hash value={condition.experiment_id} length={8} /> },
        { key: 'trail', header: 'Records', align: 'right', render: ({ condition }) => <a className="small" href={to('runs', 'experiment', condition.experiment_id)} aria-label={`Evidence trail of ${condition.name}`}>Evidence trail</a> },
      ]} />
    </Card>
  );
}
