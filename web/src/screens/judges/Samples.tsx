/** Review samples fixed before anyone labels them, split into development and holdout cases. */
import { Check, Snowflake } from 'lucide-react';
import { Badge, Button, Card, Empty, Hash, KeyValues, Loading } from '../../ui';
import { Meter } from '../../ui/charts';
import { dateTime, percent, plural } from '../../ui/format';
import { to } from '../../shell/router';
import { ReadError } from './ReadError';
import { isLabelled, type FrozenSample, type JudgeRecord, type Lab, type Split } from './records';

const PART: Record<string, [string, string]> = { development: ['Development', 'These labels may inform a rubric proposal.'], holdout: ['Holdout', 'These labels are excluded from automatic rubric proposals.'] };

function Part({ name, part, sample, judge }: { name: string; part: Split; sample: FrozenSample; judge: JudgeRecord }) {
  const [title, rule] = PART[name] ?? [name, ''];
  return (
    <section className="jd-part" aria-label={`${title} cases`}>
      <div><h3>{title}</h3><p className="hint">{rule}</p></div>
      <Meter value={part.resolved_labels} max={part.expected_labels} label={`${title} outcomes with a resolved label`} who={part.complete ? 'pass' : 'neutral'} />
      <KeyValues items={[
        ['Resolved labels', <span className="num">{part.resolved_labels}/{part.expected_labels}</span>],
        ['Agreement', part.agreement === null ? 'not measured' : <span className="num">{Math.round(part.agreement * part.resolved_labels)}/{part.resolved_labels}<span className="unit">{percent(part.agreement)}</span></span>],
        ['False passes', part.resolved_labels ? <span className="num">{part.false_passes}</span> : 'not measured'],
      ]} />
      <div className="row wrap">{part.evaluation_ids.map((id, index) => { const item = sample.items.find(entry => entry.evaluation.id === id); const done = !!item && isLabelled(item); return <a key={id} className="btn sm" href={to('judges', judge.id, 'review', id)} aria-label={`Review ${name} case ${index + 1}${done ? ', labelled' : ''}`}>{done && <Check size={13} />}Case {index + 1}</a>; })}</div>
    </section>
  );
}

export function Samples({ judge, lab, working, onFreeze }: { judge: JudgeRecord; lab: Lab; working: boolean; onFreeze: () => void }) {
  const { value, error } = lab.samples;
  if (error) return <ReadError what="Frozen samples" error={error} onRetry={lab.reload} />;
  if (!value) return <Loading label="Reading frozen samples" />;
  const freeze = <Button size={value.length ? 'sm' : 'md'} icon={Snowflake} busy={working} onClick={onFreeze}>Freeze a review sample</Button>;
  return (
    <div className="stack">
      {!value.length ? <Card><Empty icon={Snowflake} title="No frozen sample yet" action={freeze}>Freezing picks up to two failed, two passed and two unknown evaluations that have no label yet, and splits them into development and holdout. It needs at least four. Do this before labelling, so the holdout stays untouched.</Empty></Card>
        : <div className="row between wrap"><p className="soft jd-lead">Cases were fixed before labelling. Holdout labels are excluded from automatic rubric proposals.</p>{freeze}</div>}
      {value.map(sample => (
        <Card key={sample.id} title={<>Sample <Hash value={sample.id} length={6} /></>} label={`Frozen sample ${sample.id.slice(0, 6)}`} sub={`Frozen ${dateTime(sample.created_at)}, ${plural(sample.items.length, 'case')}, judge v${sample.judge_version}`} tools={<Badge tone={sample.status === 'labelled' ? 'pass' : 'warn'} dot>{sample.status === 'labelled' ? 'Labelled' : 'Awaiting your labels'}</Badge>} foot={<span>{sample.sampling}</span>}>
          <div className="jd-parts">{Object.entries(sample.metrics).map(([name, part]) => <Part key={name} name={name} part={part} sample={sample} judge={judge} />)}</div>
        </Card>))}
    </div>
  );
}
