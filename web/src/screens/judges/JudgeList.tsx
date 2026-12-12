/** Judge families with every saved version, and the rules that hold for all of them. */
import { FileText } from 'lucide-react';
import { Badge, Button, Card } from '../../ui';
import { dateTime, plural } from '../../ui/format';
import { useRecords, useStudio } from '../../studio/store';
import { to } from '../../shell/router';
import { kindName, type Family } from './records';

const day = (value?: string) => (value ? new Date(value).toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' }) : 'date not recorded');

export function JudgeList({ families, openId, tab }: { families: Family[]; openId?: string; tab: string[] }) {
  const { experiments } = useRecords();
  const { setup } = useStudio();
  return (
    <Card title="Judges" tools={<span className="num muted">{plural(families.reduce((sum, family) => sum + family.versions.length, 0), 'version')}</span>} flush className="jd-judges">
      <ul className="jd-families">{families.map(family => (
        <li key={family.id}>
          <div className="jd-family"><strong>{family.name}</strong><span className="small muted">{kindName(family.versions[0])}</span></div>
          <ul>{family.versions.map(judge => {
            const runs = experiments.filter(run => run.judge.id === judge.id).length;
            return <li key={judge.id}><a href={to('judges', judge.id, ...tab)} aria-current={judge.id === openId ? 'page' : undefined}>
              <span className="num">v{judge.version}</span><span className="grow muted truncate" title={dateTime(judge.created_at)}>{day(judge.created_at)}</span>{judge.id === setup.judgeId && <Badge tone="accent" title="Chosen in the workspace for the next run">next run</Badge>}<span className="num muted">{plural(runs, 'run')}</span>
            </a></li>;
          })}</ul>
        </li>))}</ul>
    </Card>
  );
}

export function Rules({ onTask }: { onTask: () => void }) {
  return (
    <Card title="What decides a pass">
      <dl className="jd-rules">
        <div><dt>Task requirements</dt><dd>Define success. No judge can change them.</dd></div>
        <div><dt>Rubric</dt><dd>Defines how evidence is inspected. VLM judges interpret it.</dd></div>
        <div><dt>State checks</dt><dd>Use fixed numerical rules and do not read the rubric.</dd></div>
        <div><dt>New versions</dt><dd>Never rewrite past evaluations. Each one keeps the version it used.</dd></div>
      </dl>
      <Button size="sm" icon={FileText} onClick={onTask}>Task specification</Button>
    </Card>
  );
}
