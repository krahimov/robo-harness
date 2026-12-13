/** Every checkpoint, grouped by the run that trained it: a pass rate only compares with others on the same starts. */
import { useMemo, useState } from 'react';
import { ArrowRight } from 'lucide-react';
import { Badge, Button, Empty, Hash, SearchInput, Segmented, Stat, Stats, cx } from '../../ui';
import { IntervalAxis, IntervalBar } from '../../ui/charts';
import { dateTime, embodimentName, fixed, integer, percent, plural } from '../../ui/format';
import { useRecords } from '../../studio/store';
import { go, to } from '../../shell/router';
import { interval, rate, type Run } from '../../studio/teacher';
import { isBaseline, isFixture, isKept, observes, runNameOf, servingOf, servingTone, stepName, whoOf, type Checkpoint } from './checkpoints';

type Show = 'all' | 'kept' | 'baseline' | 'camera' | 'servable';

export function Validation({ policy }: { policy: Checkpoint }) {
  const { metrics: m } = policy;
  if (m.val_pos_rmse_cm !== undefined) return <>{fixed(m.val_pos_rmse_cm, 2)}<span className="unit">cm</span></>;
  return m.val_action_rmse_norm === null || m.val_action_rmse_norm === undefined ? <span className="muted" title="Fewer than 5 episodes, so none were kept out of training">none</span> : <>{fixed(m.val_action_rmse_norm, 4)}</>;
}

function Row({ policy, run }: { policy: Checkpoint; run?: Run }) {
  const { adapters } = useRecords();
  const split = policy.holdout_eval, reads = observes(policy), serving = servingOf(policy, adapters);
  const ci = split && interval(split);
  return (
    <tr className="clickable" onClick={event => { if (!(event.target as HTMLElement).closest('a, button')) go('checkpoints', policy.id); }}>
      <td className="ck-name"><i className={'key-dot tone-' + whoOf(policy)} /><a className="row-link" href={to('checkpoints', policy.id)}>{stepName(policy.iteration)}</a>{isKept(policy, run) && <Badge tone="accent">Kept</Badge>}</td>
      <td className="ck-held">{split ? <><b className="num">{split.passes}<span>/{split.episodes}</span></b><IntervalBar who={whoOf(policy)} rate={rate(split)} ci={ci} label="Held-out starts passed" /><span className="num muted">{Math.round(ci![0] * 100)} to {Math.round(ci![1] * 100)}%</span></> : <span className="muted">not measured</span>}</td>
      <td className="num ck-dev">{policy.dev_eval ? <>{policy.dev_eval.passes}<span className="muted">/{policy.dev_eval.episodes}</span></> : <span className="muted">not measured</span>}</td>
      <td className="ck-reads">{reads.short}<small>{reads.note}</small></td>
      <td className="ck-data"><span className="num">{policy.training_episodes}</span> {policy.training_episodes === 1 ? 'episode' : 'episodes'}<small className="num">{integer(policy.metrics.samples)} samples</small></td>
      <td className="num ck-error"><Validation policy={policy} /></td>
      <td className="ck-hash"><Hash value={policy.policy_sha256} /></td>
      <td className="ck-serving">{serving.kind === 'never' ? <span className="muted">Not servable</span> : serving.kind === 'servable' ? <span className="soft">Can be served</span> : <Badge tone={servingTone(serving.kind)} dot title={serving.badge}>{serving.kind === 'serving' ? 'Served' : 'Selected'}</Badge>}</td>
    </tr>
  );
}

export function CheckpointTable({ policies, runs }: { policies: Checkpoint[]; runs: Run[] }) {
  const { adapters } = useRecords();
  const [show, setShow] = useState<Show>('all');
  const [query, setQuery] = useState('');
  const runOf = useMemo(() => new Map(runs.map(run => [run.id, run])), [runs]);
  const tests: Record<Show, (policy: Checkpoint) => boolean> = {
    all: () => true, kept: policy => isKept(policy, runOf.get(policy.run_id)), baseline: isBaseline, camera: policy => policy.observation === 'robot_view', servable: policy => policy.servable !== false,
  };
  const count = (key: Show) => policies.filter(tests[key]).length;
  const wanted = query.trim().toLowerCase();
  const shown = policies.filter(policy => tests[show](policy) && (!wanted || [policy.name, policy.id, policy.policy_sha256, policy.dataset_sha256, runOf.get(policy.run_id)?.source?.scene_name].some(text => text?.toLowerCase().includes(wanted))));
  const groups = [...new Set(shown.map(policy => policy.run_id))].map(id => ({ id, run: runOf.get(id), items: shown.filter(policy => policy.run_id === id).sort((a, b) => a.iteration - b.iteration) }));
  const perfect = policies.filter(policy => policy.holdout_eval && policy.holdout_eval.passes === policy.holdout_eval.episodes).length;
  const active = policies.find(policy => policy.active);
  const serving = active && servingOf(active, adapters);
  return (
    <>
      <Stats label="Checkpoints in numbers">
        <Stat label="Checkpoints" value={policies.length} sub={`from ${plural(new Set(policies.map(policy => policy.run_id)).size, 'run')}`} />
        <Stat label="Kept by their run" value={count('kept')} sub="chosen on development starts" />
        <Stat label="Passed every held-out start" value={perfect} sub={`of ${policies.filter(policy => policy.holdout_eval).length} that were measured`} />
        <Stat label="Read the robot camera" value={count('camera')} sub="the rest read simulator state" />
        <Stat label="Can be served" value={count('servable')} sub="trained on fixture tasks" />
      </Stats>
      <section className="card ck-active" aria-label="Checkpoint for Policy v2">
        {active && serving ? <>
          <div className="grow"><h2>Checkpoint for Policy v2</h2><p><a href={to('checkpoints', active.id)}>{runNameOf(active, runOf.get(active.run_id))}, {stepName(active.iteration).toLowerCase()}</a>{active.holdout_eval && <span className="soft"> passed <span className="num">{active.holdout_eval.passes}/{active.holdout_eval.episodes}</span> held-out starts ({percent(rate(active.holdout_eval))})</span>}</p></div>
          <Badge tone={servingTone(serving.kind)} dot>{serving.badge}</Badge>
          {serving.kind !== 'serving' && <p className="hint">{serving.kind === 'selected' ? 'No student server answers the Policy v2 adapter, so nothing runs this checkpoint now.' : 'The connected server reports another model.'}</p>}
          <a className="btn sm" href={to('adapters')}>Adapters<ArrowRight size={13} /></a>
        </> : <p className="soft">No checkpoint is selected for Policy v2. Open one that can be served and select it there.</p>}
      </section>
      <div className="ck-filters">
        <Segmented label="Show" value={show} onChange={setShow} items={[{ id: 'all', label: 'All', count: policies.length }, { id: 'kept', label: 'Kept', count: count('kept') }, { id: 'baseline', label: '1-demo baselines', count: count('baseline') }, { id: 'camera', label: 'Robot camera', count: count('camera') }, { id: 'servable', label: 'Can be served', count: count('servable') }]} />
        <SearchInput value={query} onChange={setQuery} placeholder="Run, scene, id or hash" label="Find a checkpoint" />
        <p className="hint">Compare pass rates inside one run only. Each run drew its own held-out starts.</p>
      </div>
      <section className="card" aria-label="Checkpoints">
        {!groups.length ? <Empty compact title="No checkpoint matches" action={<Button size="sm" onClick={() => { setShow('all'); setQuery(''); }}>Show all</Button>}>Change the filter or the search text.</Empty>
          : <div className="table-wrap"><table className="table dense ck-table" aria-label="Checkpoints by run">
            <thead><tr><th>Checkpoint</th><th className="ck-held-head">Held-out starts, 95% interval<IntervalAxis /></th><th>Development</th><th>Observes</th><th>Trained on</th><th>Validation error</th><th>Weights</th><th>Serving</th></tr></thead>
            {groups.map(({ id, run, items }) => (
              <tbody key={id}>
                <tr className="ck-run"><th colSpan={8} scope="rowgroup"><div>
                  <a href={to('teach', id)} title="Open the run that trained these">{runNameOf(items[0], run)}</a>
                  <span>{run?.source ? <>Scene <a href={to('build', run.source.scene_id)}>{run.source.scene_name}</a>, {embodimentName(run.source.embodiment)}</> : isFixture(items[0]) ? `Built-in fixture task, ${embodimentName((run as { scene?: { embodiment?: string } } | undefined)?.scene?.embodiment)}` : 'Source scene not recorded'}</span>
                  {run?.status === 'failed' && <Badge tone="fail" dot>Run failed</Badge>}
                  <span className="num ck-date">{dateTime(run?.created_at ?? items[0].created_at)}</span>
                </div></th></tr>
                {items.map(policy => <Row key={policy.id} policy={policy} run={run} />)}
              </tbody>
            ))}
          </table></div>}
      </section>
      <p className={cx('hint', 'ck-note')}>Validation error is the normalized action error on episodes kept out of training for code scenes, and the position error in centimetres for fixture tasks. The two are not comparable. Intervals are 95% Wilson intervals on the pass count.</p>
    </>
  );
}
