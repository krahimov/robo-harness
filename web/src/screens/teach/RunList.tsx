/** Every Teacher → Student run, newest first, with how it ended and its student against replay. */
import { useEffect, useRef } from 'react';
import { Plus } from 'lucide-react';
import { Button, Card, StatusBadge, StatusGlyph } from '../../ui';
import { Meter } from '../../ui/charts';
import { dateTime } from '../../ui/format';
import type { TsStatus } from '../../types';
import { belowTeacher, bestOf, isCode, isLive, rate, servingOf, verdictOf, type Run } from '../../studio/teacher';
import { to } from '../../shell/router';
import { useRecords } from '../../studio/store';

const GLYPH = { pass: 'pass', fail: 'fail', warn: 'unknown', run: 'running', accent: 'running', neutral: 'info' } as const;

function Readout({ run }: { run: Run }) {
  const student = bestOf(run)?.holdout, replay = run.baselines?.replay.holdout;
  if (!student || !replay) return null;
  return (
    <div className="tc-versus">
      {([['student', 'Student', student], ['replay', 'Replay', replay]] as const).map(([who, name, split]) => <div key={who}><span>{name}</span><Meter who={who} value={rate(split) ?? 0} label={`${name}: ${split.passes} of ${split.episodes} held-out starts`} /><span className="num">{split.passes}/{split.episodes}</span></div>)}
    </div>
  );
}

export function RunList({ runs, selected, onSelect, onNew, status }: { runs: Run[]; selected?: string; onSelect: (id: string) => void; onNew: () => void; status?: TsStatus }) {
  const list = useRef<HTMLDivElement>(null);
  // Bring a run opened by its address into view inside the list, without moving the page.
  useEffect(() => {
    const item = list.current?.querySelector<HTMLElement>('[aria-current="true"]'), box = list.current?.parentElement;
    if (!item || !box) return;
    const a = item.getBoundingClientRect(), b = box.getBoundingClientRect();
    if (a.top < b.top) box.scrollTop -= b.top - a.top; else if (a.bottom > b.bottom) box.scrollTop += a.bottom - b.bottom;
  }, [selected]);
  const serving = status?.active_policy;
  const { adapters } = useRecords();
  return (
    <Card className="tc-runs" flush title="Runs" tools={<Button size="sm" icon={Plus} onClick={onNew}>New run</Button>}
      foot={status && <span>{serving ? <>{servingOf({ ...serving, active: true }, adapters).kind === 'serving' ? 'Served as Policy v2' : 'Chosen for Policy v2, not being served'}: <a href={to('checkpoints', serving.policy_id)}>{serving.name}</a></> : 'No student is chosen for Policy v2.'}</span>}>
      <div className="list" ref={list}>{runs.map(run => {
        const verdict = verdictOf(run);
        return (
          <button key={run.id} type="button" className="list-item" aria-current={run.id === selected} onClick={() => onSelect(run.id)}>
            <div className="row between"><strong className="truncate" title={run.name}>{run.name}</strong>{run.status !== 'completed' && <StatusBadge status={run.status} />}</div>
            <p className="small muted">{isCode(run) ? 'Code scene' : 'Fixture task'}, {dateTime(run.created_at)}</p>
            {run.status === 'completed' && <p className="tc-outcome small soft">{run.result ? <><StatusGlyph status={GLYPH[verdict.tone]} size={13} /><span>{verdict.text}{belowTeacher(run) && ', below the teacher'}</span></> : <span>No paired test was recorded</span>}</p>}
            {isLive(run) && <p className="small soft clamp-2">{run.message}</p>}
            <Readout run={run} />
          </button>
        );
      })}</div>
    </Card>
  );
}
