/** How often this exact judge version agrees with human labels, and where it does not. */
import { useEffect, useState } from 'react';
import { ClipboardCheck } from 'lucide-react';
import { Card, Empty, Loading, Notice, Stat, Stats, Table, cx, type Column } from '../../ui';
import { Meter } from '../../ui/charts';
import { humanize, percent, plural } from '../../ui/format';
import { api } from '../../types';
import { to } from '../../shell/router';
import { ReadError } from './ReadError';
import { confusionOf, type Calibration, type Family, type JudgeRecord, type Lab } from './records';

/** Below this many labels or attempts the screen says how little the agreement figure rests on. */
const FEW_LABELS = 30, FEW_ATTEMPTS = 10;
const Share = ({ matches, of, agreement }: { matches: number; of: number; agreement: number | null }) => agreement === null ? <span className="muted">no labels</span> : <span className="jd-share"><Meter value={matches} max={of} label="Agreement" /><span className="num">{matches}/{of}</span><span className="num muted">{percent(agreement)}</span></span>;

function ConfusionCard({ value }: { value: Calibration }) {
  const cells = confusionOf(value);
  const open = Object.values(cells).some(row => Object.values(row).includes(null));
  const cell = (count: number | null, kind: string, words: string) => <td className={cx(kind, count === 0 && 'zero')}><span className="num">{count ?? '?'}</span><small>{words}</small></td>;
  return (
    <Card title="Your label against the judge’s verdict" sub="Counts of resolved outcome labels">
      <table className="jd-confusion" aria-label="Human labels against judge verdicts">
        <thead><tr><td /><th scope="col">Judge pass</th><th scope="col">Judge fail</th><th scope="col">Judge unknown</th></tr></thead>
        <tbody>
          <tr><th scope="row">You: pass</th>{cell(cells.pass.pass, 'agree', 'agree')}{cell(cells.pass.fail, 'miss', 'false fail')}{cell(cells.pass.unknown, '', 'undecided')}</tr>
          <tr><th scope="row">You: fail</th>{cell(cells.fail.pass, 'miss', 'false pass')}{cell(cells.fail.fail, 'agree', 'agree')}{cell(cells.fail.unknown, '', 'undecided')}</tr>
        </tbody>
      </table>
      <p className="hint">{value.human_unknown_labels ? `${plural(value.human_unknown_labels, 'label')} you marked unknown ${value.human_unknown_labels === 1 ? 'is' : 'are'} left out. ` : ''}An unknown verdict counts as a disagreement with a resolved label.{open && ' Cells marked ? cannot be worked out from the totals the backend reports.'}</p>
    </Card>
  );
}

/** Versions of the same judge. Each was labelled on its own attempts, so the rows are not a controlled comparison. */
function Versions({ family, openId, turn }: { family: Family; openId: string; turn: unknown }) {
  const [rows, setRows] = useState<{ judge: JudgeRecord; value?: Calibration }[]>();
  useEffect(() => {
    let live = true;
    void Promise.all(family.versions.slice(0, 8).map(judge => api<Calibration>(`/judges/${judge.id}/calibration`).then(value => ({ judge, value }), () => ({ judge })))).then(next => { if (live) setRows(next); });
    return () => { live = false; };
  }, [family.versions.map(judge => judge.id).join(), turn]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!rows) return <Card title="Versions"><Loading compact /></Card>;
  const columns: Column<(typeof rows)[number]>[] = [
    { key: 'version', header: 'Version', width: 90, render: row => <a className="num" href={to('judges', row.judge.id, 'calibration')}>v{row.judge.version}</a> },
    { key: 'agreement', header: 'Agreement', render: row => row.value ? <Share matches={row.value.matches} of={row.value.label_count} agreement={row.value.agreement} /> : <span className="muted">could not be read</span> },
    { key: 'false', header: 'False passes', align: 'right', num: true, render: row => row.value?.label_count ? row.value.false_passes : '—' },
    { key: 'attempts', header: 'Attempts labelled', align: 'right', num: true, render: row => row.value ? `${row.value.labelled_evaluations}/${row.value.evaluation_count}` : '—' },
  ];
  return <Card title="Versions" sub="Each version was labelled on its own attempts, so these rows are not a controlled comparison" flush><Table dense label="Agreement by version" columns={columns} rows={rows} rowKey={row => row.judge.id} selected={openId} /></Card>;
}

export function CalibrationTab({ judge, family, lab, names }: { judge: JudgeRecord; family: Family; lab: Lab; names: Map<string, string | null> }) {
  const { value, error } = lab.calibration;
  if (error) return <ReadError what="Calibration" error={error} onRetry={lab.reload} />;
  if (!value) return <Loading label="Reading labels" />;
  const { label_count: labels, labelled_evaluations: attempts, matches } = value;
  const few = labels > 0 && (labels < FEW_LABELS || attempts < FEW_ATTEMPTS);
  const pending = lab.queue.value?.pending;
  const columns: Column<Calibration['per_outcome'][number]>[] = [
    { key: 'id', header: 'Requirement', sort: row => names.get(row.id) ?? row.id, render: row => <span title={row.id}>{names.get(row.id) ?? humanize(row.id)}</span> },
    { key: 'agreement', header: 'Agreement', sort: row => row.agreement, render: row => <Share matches={row.matches} of={row.label_count} agreement={row.agreement} /> },
    { key: 'false', header: 'False passes', align: 'right', num: true, sort: row => row.false_passes, render: row => <span style={row.false_passes ? { color: 'var(--fail)' } : undefined}>{row.false_passes}</span> },
    { key: 'failed', header: 'You marked fail', align: 'right', num: true, sort: row => row.human_failures, render: row => row.human_failures },
    { key: 'unknown', header: 'Judge unknown', align: 'right', num: true, sort: row => row.judge_unknowns, render: row => row.judge_unknowns },
  ];
  return (
    <div className="stack">
      {few && <Notice tone="warn" title="Few labels.">This rests on {plural(labels, 'outcome label')} from {plural(attempts, 'attempt')}. One more disagreement would move agreement from {percent(value.agreement)} to {percent(matches / (labels + 1))}. Outcomes of the same attempt are not independent.</Notice>}
      <Stats label="Calibration">
        <Stat label="Agreement with you" value={labels ? percent(value.agreement) : 'None'} sub={labels ? `${matches} of ${plural(labels, 'resolved label')}` : 'no resolved labels'} />
        <Stat label="False passes" value={labels ? value.false_passes : '—'} tone={value.false_passes ? 'fail' : undefined} sub={value.human_failures ? `of ${plural(value.human_failures, 'outcome')} you marked fail` : 'you marked no outcome as failed'} />
        <Stat label="Judge unknown" value={labels ? value.judge_unknowns : '—'} sub="where you could decide" />
        <Stat label="Attempts labelled" value={attempts} unit={`/ ${value.evaluation_count}`} sub={`${value.human_unknown_labels} of your labels unresolved`} />
        <Stat label="Awaiting labels" value={pending ?? '—'} sub={`evaluations by v${judge.version}`} />
      </Stats>
      {labels ? <div className="jd-pair"><ConfusionCard value={value} />
        <Card title="By requirement" sub="Where to look first when the two disagree" flush><Table dense label="Agreement by requirement" columns={columns} rows={value.per_outcome} rowKey={row => row.id} initialSort={{ key: 'agreement' }} /></Card></div>
        : value.evaluation_count ? <Card><Empty icon={ClipboardCheck} title="No human labels yet" action={pending ? <a className="btn" href={to('judges', judge.id, 'review')}>Review a case</a> : undefined}>Agreement is measured against your own labels. Watch a recording, decide each requirement, and the judge’s verdict is compared with yours.</Empty></Card>
          : <Card><Empty icon={ClipboardCheck} title="This version has judged nothing yet" action={<a className="btn" href={to('workspace')}>Open workspace</a>}>Run an experiment with it, or judge an earlier attempt again, to start calibration.</Empty></Card>}
      {family.versions.length > 1 && <Versions family={family} openId={judge.id} turn={value} />}
      <p className="hint">{value.sampling_note} Labels belong to one evaluation and one judge version. A correction is added next to the judge’s verdict and never overwrites it.</p>
    </div>
  );
}
