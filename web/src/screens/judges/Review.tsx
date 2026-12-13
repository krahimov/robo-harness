/** Watch a recording, decide each requirement yourself, then compare with the judge. */
import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowRight, ChevronLeft, ChevronRight, ClipboardCheck, Eye, FileText, Save } from 'lucide-react';
import { Badge, Button, Card, Checkbox, Empty, Hash, IconButton, KeyValues, Loading, Notice, Segmented, StatusBadge, StatusGlyph, statusLabel } from '../../ui';
import { dateTime, humanize, plural, tidyNumbers } from '../../ui/format';
import type { Artifact, TaskSpec } from '../../types';
import { useLoad } from '../../studio/records';
import { useRecords } from '../../studio/store';
import { to } from '../../shell/router';
import { useWorkbench } from '../../workbench/model';
import type { ViewId } from '../../workbench/engine';
import { Stage } from '../../workbench/Stage';
import { Transport } from '../../workbench/Transport';
import { Signals } from '../../workbench/Signals';
import { CameraCard, GripperCard, JointsCard, ObjectsCard } from '../../workbench/Readouts';
import { ReadError } from './ReadError';
import { isLabelled, type Case, type HumanLabel, type JudgeRecord, type Lab, type ReviewItem, type Verdict } from './records';

export type Draft = Record<string, { status: Verdict | ''; note: string }>;
const CHOICES: { id: Verdict; label: string }[] = [{ id: 'pass', label: 'Pass' }, { id: 'fail', label: 'Fail' }, { id: 'unknown', label: 'Unknown' }];
const draftOf = (item: ReviewItem): Draft => Object.fromEntries(item.task.requirements.map(({ id }) => { const label = item.labels.find(entry => entry.id === id); return [id, { status: label?.status ?? '', note: label?.note ?? '' }]; }));
export const changedIn = (item: ReviewItem, draft: Draft): HumanLabel[] => item.task.requirements.flatMap(({ id }) => {
  const now = draft[id], before = item.labels.find(label => label.id === id);
  return now?.status && (now.status !== before?.status || now.note !== before.note) ? [{ id, status: now.status, note: now.note }] : [];
});

function useRunNames() {
  const { experiments } = useRecords();
  return useMemo(() => { const names = new Map(experiments.map(run => [run.id, run.name])); return (item: ReviewItem) => names.get(item.episode.experiment_id ?? '') ?? item.task.name; }, [experiments]);
}

/** Every case of this version that can be labelled now. Verdicts appear only where you may see them. */
export function CaseList({ judge, cases, lab, openId, hide }: { judge: JudgeRecord; cases: Case[]; lab: Lab; openId?: string; hide: boolean }) {
  const runName = useRunNames();
  const groups = [...new Set(cases.map(entry => entry.group))];
  const waiting = cases.filter(entry => !isLabelled(entry.item)).length, pending = lab.queue.value?.pending ?? 0;
  const scroller = useRef<HTMLDivElement>(null);
  const known = cases.length > 0;
  useEffect(() => {
    const box = scroller.current, row = box?.querySelector<HTMLElement>('[aria-current]');
    if (!box || !row) return;
    const top = row.getBoundingClientRect().top - box.getBoundingClientRect().top;
    if (top < 34 || top + row.offsetHeight > box.clientHeight) box.scrollTop += top - box.clientHeight / 3;
  }, [openId, known]);
  return (
    <Card title="Cases" tools={<span className="num muted">{cases.length}</span>} flush className="jd-cases">
      <div className="jd-scroll" ref={scroller}>{groups.map(group => (
        <section key={group} aria-label={group}>
          {(groups.length > 1 || group !== 'Review queue') && <h3>{group}</h3>}
          <ul>{cases.filter(entry => entry.group === group).map(({ item }) => {
            const id = item.evaluation.id, have = item.labels.length, all = item.task.requirements.length, shown = !hide || isLabelled(item);
            return <li key={id}><a href={to('judges', judge.id, 'review', id)} aria-current={id === openId ? 'page' : undefined}>
              <span className="row between"><strong className="clamp-2">{runName(item)}</strong>{shown ? <StatusBadge status={item.evaluation.status} /> : have > 0 && <span className="num muted">{have}/{all}</span>}</span>
              <span className="small muted">Attempt {item.episode.index}, seed {item.episode.scene.seed}{shown && !isLabelled(item) && group === 'Review queue' ? `. ${item.reason}` : ''}</span>
            </a></li>;
          })}</ul>
        </section>))}
      </div>
      <p className="hint jd-sampling">{waiting < pending && `Showing ${waiting} of ${pending} waiting. `}{lab.queue.value?.sampling}</p>
    </Card>
  );
}

function Evidence({ item, judge, hidden }: { item: ReviewItem; judge: JudgeRecord; hidden: boolean }) {
  const { evaluation, episode } = item;
  return (
    <Card title="Evaluation" sub="The record your labels belong to">
      <KeyValues items={[
        ['Judge', `${evaluation.judge.name}, v${evaluation.judge.version}`],
        ['Judged', dateTime(evaluation.created_at)],
        ['Evidence it read', evaluation.tool_trace?.length ? <ul>{evaluation.tool_trace.map((call, index) => <li key={index}><code>{call.tool}</code> {call.ok === false ? 'failed' : call.frames_inspected !== undefined ? plural(call.frames_inspected, 'frame') : ''}{call.start !== undefined && call.end !== undefined && <span className="num muted"> {call.start.toFixed(2)} to {call.end.toFixed(2)} s</span>}</li>)}</ul> : 'none recorded'],
        ['Summary', hidden ? 'hidden until you label' : evaluation.summary],
        ['Seed', <span className="num">{episode.scene.seed}</span>],
        ['Evaluation id', <Hash value={evaluation.id} />],
        evaluation.judge.id !== judge.id && ['Note', 'judged by another version'],
      ]} />
    </Card>
  );
}

function CaseView({ entry, cases, judge, hide, onHide, draft, onDraft, working, onSave, onTask, moved }: {
  entry: Case; cases: Case[]; judge: JudgeRecord; hide: boolean; onHide: (next: boolean) => void; draft: Draft | undefined; onDraft: (next: Draft) => void; working: boolean; onSave: (item: ReviewItem, labels: HumanLabel[]) => void; onTask: (task: TaskSpec) => void; moved: boolean;
}) {
  const { item } = entry;
  const bar = useRef<HTMLDivElement>(null);
  // A case opened from another one starts at its top, with the keyboard there too.
  useEffect(() => { if (!moved) return; bar.current?.focus({ preventScroll: true }); if (bar.current && bar.current.getBoundingClientRect().top < 62) bar.current.scrollIntoView({ block: 'start' }); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const { evaluation, episode, task } = item;
  const runName = useRunNames();
  const recording = useLoad<Artifact>('/artifacts/' + episode.artifact_id);
  const [view, setView] = useState<ViewId>('free');
  const [canvas, setCanvas] = useState<HTMLCanvasElement | null>(null);
  const [wanted, setCamera] = useState('robot_view');
  const [body, setBody] = useState<string | null>(null);
  const values = draft ?? draftOf(item);
  const changed = changedIn(item, values);
  const complete = isLabelled(item);
  // A requirement's verdict is shown once your own label for it is saved, or for all of them when hiding is off.
  const seen = useMemo(() => evaluation.outcomes.filter(outcome => !hide || item.labels.some(label => label.id === outcome.id)), [evaluation, hide, item.labels]);
  const wb = useWorkbench({ artifact: recording.value, artifactId: episode.artifact_id, task, outcomes: seen });
  const camera = wb.cameras.includes(wanted) ? wanted : wb.cameras[0] ?? null;
  const at = cases.indexOf(entry), before = cases[at - 1], after = cases[at + 1];
  const next = [...cases.slice(at + 1), ...cases.slice(0, at)].find(other => !isLabelled(other.item));
  const resolved = item.labels.filter(label => label.status !== 'unknown');
  const agreed = resolved.filter(label => evaluation.outcomes.find(outcome => outcome.id === label.id)?.status === label.status).length;
  const href = (other: Case) => to('judges', judge.id, 'review', other.item.evaluation.id);
  const nextLink = useRef<HTMLAnchorElement>(null), wasWorking = useRef(false);
  // The save button gives way to the link to the next case; keep the keyboard there.
  useEffect(() => { if (wasWorking.current && !working && complete) nextLink.current?.focus({ preventScroll: true }); wasWorking.current = working; }, [working, complete]);
  const set = (id: string, patch: Partial<Draft[string]>) => onDraft({ ...values, [id]: { ...values[id], ...patch } });
  const step = (other: Case | undefined, Icon: typeof ChevronLeft, label: string) => other ? <a className="icon-btn" href={href(other)} aria-label={label} title={label}><Icon size={16} /></a> : <IconButton icon={Icon} label={label} disabled />;
  return (
    <div className="jd-review">
      <div className="jd-bar" ref={bar} tabIndex={-1}>
        <div className="row">{step(before, ChevronLeft, 'Previous case')}<span className="num">{at + 1}<span className="muted"> / {cases.length}</span></span>{step(after, ChevronRight, 'Next case')}</div>
        <div className="grow"><h3 className="truncate" title={runName(item)}>{runName(item)}</h3><p className="small muted truncate">{task.name}, attempt {episode.index}, seed {episode.scene.seed}{entry.split && `, ${entry.group.toLowerCase()}`}</p></div>
        <div className="row wrap">
          <Checkbox checked={hide} onChange={onHide}>Hide verdicts until I label</Checkbox>
          <Button size="sm" variant="ghost" icon={FileText} onClick={() => onTask(task)}>Task</Button>
          {episode.experiment_id && <a className="btn sm ghost" href={to('workspace', episode.experiment_id, episode.id)}>Open run<ArrowRight size={13} /></a>}
        </div>
      </div>
      {entry.split === 'holdout' && <Notice>This is a holdout case. Its labels count in calibration and are never sent to a rubric proposal.</Notice>}

      <div className="jd-work">
        <div className="jd-picture"><div className="wb-view">
          {recording.error ? <Notice tone="fail" title="The recording could not be read.">{recording.error}</Notice> : <>
            <Stage wb={wb} loading={!recording.value} view={view} onView={setView} focusBody={body} inset={{ canvas, camera }} />
            <Transport wb={wb} name={`Attempt ${episode.index}`} />
          </>}
        </div></div>
        <form className="card jd-form" aria-label="Your labels" onSubmit={event => { event.preventDefault(); if (changed.length) onSave(item, changed); }}>
          <header><h3>Your labels</h3><span className="small muted">{complete ? resolved.length ? `agrees on ${agreed} of ${resolved.length}` : 'none resolved' : `${item.labels.length} of ${task.requirements.length} saved`}</span>{!complete && <p className="hint">{hide ? 'The judge’s verdict appears after you save. ' : ''}Choose unknown when the recording does not settle it. Unknown labels are left out of agreement.</p>}</header>
          <ol>{task.requirements.map(requirement => {
            const value = values[requirement.id] ?? { status: '', note: '' };
            const name = requirement.label || humanize(requirement.id);
            const outcome = evaluation.outcomes.find(entry => entry.id === requirement.id);
            const mine = item.labels.find(label => label.id === requirement.id);
            const verdict = outcome?.status ?? 'unknown';
            const draftHere = value.status !== (mine?.status ?? '') || value.note !== (mine?.note ?? '');
            return (
              <li key={requirement.id}>
                <div><strong>{name}</strong>{!requirement.required && <small className="muted"> optional</small>}<p className="hint">{requirement.definition}</p></div>
                <Segmented<Verdict | ''> block size="sm" label={`Your judgment: ${name}`} items={CHOICES.map(choice => ({ ...choice, disabled: working }))} value={value.status} onChange={status => set(requirement.id, { status })} />
                <input className="input" aria-label={`What you observed: ${name}`} placeholder="What did you observe?" maxLength={2000} disabled={working} value={value.note} onChange={event => set(requirement.id, { note: event.target.value })} />
                {draftHere && <button type="button" className="btn link sm jd-undo" disabled={working} onClick={event => { event.currentTarget.closest('li')?.querySelector<HTMLElement>('[role=radio][tabindex="0"]')?.focus(); set(requirement.id, { status: mine?.status ?? '', note: mine?.note ?? '' }); }}>{mine ? 'Back to the saved label' : 'Clear'}</button>}
                {(!hide || mine) && <div className="jd-verdict">
                  <StatusGlyph status={verdict} size={14} />
                  <div><span><strong>Judge: {statusLabel(verdict).toLowerCase()}</strong>{mine && mine.status !== 'unknown' && <Badge tone={mine.status === verdict ? 'neutral' : 'warn'}>{mine.status === verdict ? 'agrees with you' : 'disagrees with you'}</Badge>}</span>
                    <p>{outcome?.explanation ? tidyNumbers(outcome.explanation) : 'The judge did not return an outcome.'}</p>
                    {!!outcome?.timestamps?.length && <div className="row wrap" style={{ gap: 4 }}>{outcome.timestamps.map((t, index) => <button type="button" key={index} className="stamp num" aria-label={`Go to ${t.toFixed(2)} seconds`} onClick={() => wb.playback.seekTime(t)}>{t.toFixed(2)} s</button>)}</div>}</div>
                </div>}
              </li>);
          })}</ol>
          <footer>
            <p className="hint" role="status">{item.labels.length > 0 && !changed.length && (complete ? 'Saved. The judge’s verdict stays as it was. Change a label to add a correction.' : `Saved. ${plural(task.requirements.length - item.labels.length, 'requirement')} still without a label. The judge’s verdict stays as it was.`)}</p>
            {complete && !changed.length && next ? <a className="btn" ref={nextLink} href={href(next)}>Next unlabelled case<ArrowRight size={14} /></a>
              : <Button type="submit" variant="primary" icon={Save} busy={working} disabled={!changed.length} title={changed.length ? undefined : 'Choose a verdict for at least one requirement'}>{changed.length ? `Save ${plural(changed.length, 'label')}` : 'Save labels'}</Button>}
          </footer>
        </form>
      </div>

      {recording.value && <div className="jd-more">
        <div className="stack"><section className="card wb-signals" aria-label="Recorded signals"><Signals wb={wb} /></section><Evidence item={item} judge={judge} hidden={hide && !complete} /></div>
        <div className="stack"><CameraCard wb={wb} setCanvas={setCanvas} camera={camera} onCamera={setCamera} view={view} onView={setView} /><GripperCard wb={wb} /><ObjectsCard wb={wb} /><JointsCard wb={wb} onFocus={setBody} /></div>
      </div>}
    </div>
  );
}

export function Review({ judge, lab, cases, wanted, hide, onHide, drafts, onDraft, working, onSave, onTask }: {
  judge: JudgeRecord; lab: Lab; cases: Case[]; wanted?: string; hide: boolean; onHide: (next: boolean) => void; drafts: Record<string, Draft>; onDraft: (id: string, next: Draft) => void; working: boolean; onSave: (item: ReviewItem, labels: HumanLabel[]) => void; onTask: (task: TaskSpec) => void;
}) {
  const last = useRef('');
  const entry = wanted ? cases.find(item => item.item.evaluation.id === wanted) : cases.find(item => !isLabelled(item.item)) ?? cases[0];
  const id = entry?.item.evaluation.id;
  const moved = !!last.current && last.current !== id;
  useEffect(() => { if (id) last.current = id; }, [id]);
  const error = lab.queue.error ?? lab.samples.error;
  if (error) return <ReadError what="The review queue" error={error} onRetry={lab.reload} />;
  if (!lab.queue.value || !lab.samples.value) return <Loading label="Reading the review queue" />;
  if (!cases.length) return lab.calibration.value?.evaluation_count
    ? <Card><Empty icon={ClipboardCheck} title="Everything here is labelled" action={<a className="btn" href={to('judges', judge.id, 'calibration')}>See calibration</a>}>All outcomes judged by v{judge.version} have a human label. New runs with this version add cases.</Empty></Card>
    : <Card><Empty icon={ClipboardCheck} title="Nothing to review yet" action={<a className="btn" href={to('workspace')}>Open workspace</a>}>Run an experiment with v{judge.version}, or judge an earlier attempt again with it. Its evaluations then wait here for your labels.</Empty></Card>;
  if (!entry) return <Card><Empty icon={Eye} title="This case is not waiting for a label" action={<a className="btn" href={to('judges', judge.id, 'review')}>Open the first waiting case</a>}>It may be labelled already, belong to another judge version, or be further down the queue than the {cases.length} cases shown.</Empty></Card>;
  const key = entry.item.evaluation.id;
  return <CaseView key={key} moved={moved} entry={entry} cases={cases} judge={judge} hide={hide} onHide={onHide} draft={drafts[key]} onDraft={next => onDraft(key, next)} working={working} onSave={onSave} onTask={onTask} />;
}
