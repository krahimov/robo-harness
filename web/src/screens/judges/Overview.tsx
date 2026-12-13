/** One judge version: its rubric, the evidence it may ask for, and the runs that used it. */
import { useState } from 'react';
import { Badge, Card, Empty, Hash, KeyValues, Notice, Segmented, StatusBadge } from '../../ui';
import { dateTime, modelName } from '../../ui/format';
import type { TaskSpec } from '../../types';
import { useLoad } from '../../studio/records';
import { useRecords } from '../../studio/store';
import { to } from '../../shell/router';
import { RubricDiff, RubricText } from './Rubric';
import { kindName, type Connection, type Family, type JudgeRecord } from './records';

const TOOLS = [
  { id: 'inspect_state', label: 'Recorded simulator state', state: 'Reads every recorded frame and measures each requirement from it.', vlm: 'Up to 40 sampled frames per request, with minimum heights and maximum speeds over every recorded frame in the range.' },
  { id: 'replay_frames', label: 'Rendered camera frames', state: 'Enabled, but the fixed checks do not look at images.', vlm: 'Up to 4 images per request, rendered from the recording.' },
];

export function Overview({ judge, family, onTask }: { judge: JudgeRecord; family: Family; onTask: (task: TaskSpec) => void }) {
  const { experiments, tasks = [] } = useRecords();
  const status = useLoad<{ providers: Connection[] }>(judge.kind === 'vlm' ? '/judge-lab/status' : null);
  const parent = family.versions.find(version => version.id === judge.parent_id);
  const [view, setView] = useState<'text' | 'changes'>('text');
  const vlm = judge.kind === 'vlm';
  const connection = status.value?.providers.find(item => item.id === (judge.provider ?? 'openai'));
  const runs = experiments.filter(run => run.judge.id === judge.id);
  return (
    <div className="jd-overview">
      <div className="stack">
        {connection && !connection.configured && <Notice tone="warn" title="This judge is not connected.">{connection.message} Its rubric and records can still be read here.</Notice>}
        <Card title="Rubric" sub={vlm ? 'Instructions the model gets on how to inspect evidence' : 'Kept with this version. The fixed checks do not interpret it.'}
          tools={parent && <Segmented size="sm" label="Rubric view" items={[{ id: 'text', label: 'Text' }, { id: 'changes', label: `Changes from v${parent.version}` }]} value={view} onChange={setView} />}>
          {view === 'changes' && parent ? <RubricDiff before={parent.rubric} after={judge.rubric} label={`Changes from version ${parent.version}`} /> : <RubricText text={judge.rubric} />}
        </Card>
        <Card title="Runs that used it" tools={<span className="num muted">{runs.length}</span>}>
          {runs.length ? <ul className="jd-links">{runs.slice(0, 6).map(run => <li key={run.id}><a className="truncate" href={to('workspace', run.id)} title={run.name}>{run.name}</a><StatusBadge status={run.status} /></li>)}</ul> : <Empty compact title="No run yet">Choose this version in the workspace before the next run.</Empty>}
          {runs.length > 6 && <a className="small" href={to('experiments')}>All experiments</a>}
        </Card>
      </div>
      <div className="stack">
        <Card title="Evidence it may use">
          <ul className="jd-tools">{TOOLS.map(tool => { const on = judge.tools.includes(tool.id); return <li key={tool.id} className={on ? undefined : 'off'}><div className="row between"><strong>{tool.label}</strong><Badge outline>{on ? 'enabled' : 'not enabled'}</Badge></div>{on && <p className="hint">{vlm ? tool.vlm : tool.state}</p>}<code className="muted">{tool.id}</code></li>; })}</ul>
          {vlm && <p className="hint">The judge has at most six turns. Without any retrieved evidence every outcome is recorded as unknown.</p>}
        </Card>
        <Card title="Record">
          <KeyValues items={[
            ['Kind', kindName(judge)],
            vlm && ['Model', modelName(judge.model)],
            vlm && ['Connection', connection ? `${connection.name}, ${connection.configured ? 'connected' : 'not connected'}` : judge.provider === 'codex' ? 'Codex subscription' : 'VLM endpoint'],
            ['Human review', judge.require_review ? 'asked for on every attempt' : 'asked for when an outcome is unknown'],
            parent && ['Based on', <a href={to('judges', parent.id)}>v{parent.version}</a>],
            !!judge.rubric_proposal_id && ['Rubric source', 'accepted proposal'],
            ['Saved', dateTime(judge.created_at)],
            ['Id', <Hash value={judge.id} />],
          ]} />
        </Card>
        <Card title="Task requirements" sub="What a judge reads evidence against">
          <ul className="jd-links">{tasks.map(task => <li key={task.id ?? task.name}><button type="button" onClick={() => onTask(task)}>{task.name}</button><span className="num muted">v{task.version || 1}, {task.requirements.length} checks</span></li>)}</ul>
        </Card>
      </div>
    </div>
  );
}
