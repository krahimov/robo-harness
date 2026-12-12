/** Rubric drafts written by the judge's model from human corrections. A person reads and accepts them. */
import { useState } from 'react';
import { Check, Sparkles } from 'lucide-react';
import { Button, Card, Empty, Field, KeyValues, Loading, Notice, Segmented, StatusBadge, StatusGlyph, Table, type Column } from '../../ui';
import { dateTime, percent, plural } from '../../ui/format';
import { useLoad } from '../../studio/records';
import { to } from '../../shell/router';
import { RubricDiff, RubricText } from './Rubric';
import { ReadError } from './ReadError';
import type { Connection, JudgeRecord, Lab, Proposal } from './records';

const MAX_RUBRIC = 16000;

/** What the backend requires before it calls the model, checked here so that the button says why it is off. */
function useReadiness(judge: JudgeRecord, lab: Lab) {
  const status = useLoad<{ providers: Connection[] }>(judge.kind === 'vlm' ? '/judge-lab/status' : null);
  const connection = status.value?.providers.find(item => item.id === (judge.provider ?? 'openai'));
  const counts = lab.calibration.value;
  const heldBack = (lab.samples.value ?? []).reduce((sum, sample) => { const part = sample.metrics.holdout; return sum + (part && part.agreement !== null ? Math.round(part.resolved_labels * (1 - part.agreement)) : 0); }, 0);
  const corrections = counts ? counts.label_count - counts.matches - heldBack : 0;
  return { connection, corrections, steps: [
    { ok: !!connection?.configured, label: 'The judge’s model is connected', detail: connection?.message ?? (status.error || 'Checking the connection') },
    { ok: !!counts?.label_count, label: 'This version has resolved human labels', detail: counts ? plural(counts.label_count, 'label') : 'Reading labels' },
    { ok: corrections > 0, label: 'At least one label disagrees with the judge', detail: `${plural(Math.max(0, corrections), 'correction')} outside the holdout${heldBack ? `, ${heldBack} held back` : ''}` },
  ] };
}

export function Proposals({ judge, lab, drafts, setDraft, chosen, onChoose, working, onPropose, onAccept }: {
  judge: JudgeRecord; lab: Lab; drafts: Record<string, string>; setDraft: (id: string, text: string) => void; chosen: string; onChoose: (id: string) => void; working: string; onPropose: () => void; onAccept: (proposal: Proposal, rubric: string) => void;
}) {
  const [view, setView] = useState<'changes' | 'edit' | 'read'>('changes');
  const { connection, steps } = useReadiness(judge, lab);
  const { value, error } = lab.proposals;
  if (judge.kind === 'state') return <Card><Empty title="State checks have no rubric to improve" action={<a className="btn" href={to('judges', judge.id, 'calibration')}>See calibration</a>}>They measure the task requirements directly. Choose a VLM judge to revise how a model inspects evidence.</Empty></Card>;
  if (error) return <ReadError what="Proposals" error={error} onRetry={lab.reload} />;
  if (!value) return <Loading label="Reading proposals" />;
  const open = value.find(item => item.id === chosen) ?? value.find(item => item.status === 'draft') ?? value[0];
  const ready = steps.every(step => step.ok);
  const drafting = working === 'propose';
  const text = open ? drafts[open.id] ?? open.rubric : '';
  const draft = open?.status === 'draft';
  const size = text.trim().length;
  const corrections = open?.evidence?.filter(item => item.label.status !== item.prediction.status).length;
  const columns: Column<Proposal>[] = [
    { key: 'status', header: 'Status', width: 110, render: item => <StatusBadge status={item.status === 'accepted' ? 'accept' : 'draft'} /> },
    { key: 'created', header: 'Drafted', width: 160, sort: item => item.created_at, render: item => <button type="button" className="row-link" onClick={() => onChoose(item.id)}>{dateTime(item.created_at)}</button> },
    { key: 'why', header: 'Reason given by the model', render: item => <span className="clamp-2 soft">{item.rationale}</span> },
    { key: 'labels', header: 'Source labels', align: 'right', num: true, render: item => item.calibration.label_count },
  ];
  return (
    <div className="stack">
      <Card className="jd-propose" title="Draft a rubric from your corrections" sub="The model sees the current rubric and your labels, never the holdout. Task requirements stay unchanged." tools={<Button icon={Sparkles} busy={drafting} disabled={!ready || !!working} onClick={onPropose}>Propose from corrections</Button>}>
        <ul className="jd-steps">{steps.map(step => <li key={step.label}>{step.ok ? <StatusGlyph status="pass" size={14} /> : <span className="ring" role="img" aria-label="Not yet" />}<span>{step.label}<small>{step.detail}</small></span></li>)}</ul>
        {drafting ? <Notice tone="run" role="status">The model is drafting a rubric. This can take a few minutes.</Notice> : <p className="hint">Pressing the button sends one model request{connection && `, through the ${connection.name}`}. Nothing changes until you accept a draft.</p>}
      </Card>
      {!value.length && <Card><Empty compact title="No proposals for this version">A draft is kept here with the labels it came from.</Empty></Card>}
      {value.length > 1 && <Card title="Proposals" tools={<span className="num muted">{value.length}</span>} flush><Table dense label="Rubric proposals" columns={columns} rows={value} rowKey={item => item.id} selected={open?.id} onOpen={item => onChoose(item.id)} /></Card>}
      {open && <Card title={draft ? `Draft of ${dateTime(open.created_at)}` : `Accepted draft of ${dateTime(open.created_at)}`} tools={<Segmented size="sm" label="Proposal view" items={[{ id: 'changes', label: `Changes from v${open.judge.version}` }, { id: 'read', label: 'Text' }, ...(draft ? [{ id: 'edit' as const, label: 'Edit' }] : [])]} value={view === 'edit' && !draft ? 'changes' : view} onChange={setView} />}
        foot={draft ? <><span className="grow">Accepting saves a new version. v{judge.version} and its evaluations stay as they are.</span><Button variant="primary" icon={Check} busy={working === 'accept'} disabled={!!working || size < 10 || text.length > MAX_RUBRIC} onClick={() => onAccept(open, text)}>Accept as new version</Button></> : open.accepted_judge_id && <a href={to('judges', open.accepted_judge_id)}>Open the version it became</a>}>
        <div className="jd-proposal">
          <div className="stack tight grow">
            {view === 'edit' && draft ? <Field label="Proposed rubric (Markdown)" value={<span className="num">{text.length.toLocaleString('en-US')} / {MAX_RUBRIC.toLocaleString('en-US')}</span>} error={size < 10 ? 'Write at least 10 characters.' : undefined}><textarea className="mono" rows={20} maxLength={MAX_RUBRIC} spellCheck={false} disabled={!!working} value={text} onChange={event => setDraft(open.id, event.target.value)} /></Field>
              : view === 'read' ? <RubricText text={text} /> : <RubricDiff before={open.judge.rubric} after={text} label="Changes the proposal makes" />}
            {draft && text !== open.rubric && <div className="row small"><span className="muted">You edited this draft. The edit is kept only until you leave or reload this page.</span><Button variant="link" onClick={() => setDraft(open.id, open.rubric)}>Undo edits</Button></div>}
          </div>
          <div className="stack">
            <div><h3>Reason given by the model</h3><p className="soft jd-why">{open.rationale}</p></div>
            <KeyValues items={[
              ['Source labels', <span className="num">{open.calibration.label_count}</span>],
              corrections !== undefined && ['Corrections among them', <span className="num">{corrections}</span>],
              ['Agreement then', <span className="num">{percent(open.calibration.agreement)}</span>],
              ['False passes then', <span className="num">{open.calibration.false_passes}</span>],
            ]} />
            <p className="hint">{open.note}</p>
          </div>
        </div>
      </Card>}
    </div>
  );
}
