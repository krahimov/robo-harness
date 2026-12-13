/** One study: its question, its four phases, the confirm result and the protocol it answers to. */
import { useEffect, useState, type ReactNode } from 'react';
import { Check, Download, LockKeyhole, LockKeyholeOpen, Play, Square } from 'lucide-react';
import { Badge, Button, Card, Dialog, Hash, KeyValues, Loading, Notice, StatusBadge, Table, useToast } from '../../ui';
import { Meter } from '../../ui/charts';
import { dateTime, duration, plural } from '../../ui/format';
import { api, type Runtime } from '../../types';
import { seedSpan } from '../../studio/comparisons';
import { fileName, saveBlob, useLoad } from '../../studio/records';
import { useStudio } from '../../studio/store';
import { Page } from '../../shell/Page';
import { to } from '../../shell/router';
import { ArmIntervals, Decisions, Limits, MatrixKey, ProtocolReceipt, SeedMatrix, Warnings } from './parts';
import { PHASE_NAMES, PHASE_PURPOSE, phaseState, STUDY_STATUS, type Attempt, type Phase, type PhaseId, type Study } from './studies';

const revisionOf = (runtime: Runtime | null | undefined) => (runtime?.revision ? <><span className="num">{runtime.revision.slice(0, 7)}</span>{runtime.dirty && <span className="muted"> with uncommitted changes</span>}</> : <span className="muted">not recorded</span>);
const took = (attempt: Attempt) => (attempt.finished_at ? (Date.parse(attempt.finished_at) - Date.parse(attempt.started_at)) / 1000 : null);
const headline = (attempt: Attempt) => attempt.errors[0] ?? (attempt.status === 'running' ? `${attempt.recorded} of ${attempt.planned} attempts recorded` : attempt.gate.reason);

function PhaseCard({ phase, index }: { phase: Phase; index: number }) {
  const [tone, label] = phaseState(phase);
  const last = phase.attempts[phase.attempts.length - 1];
  const open = phase.can_start;
  const Icon = phase.state === 'passed' ? Check : open ? LockKeyholeOpen : LockKeyhole;
  const seeds = phase.state === 'waiting' || open ? phase.next_seeds : last?.seeds;
  return (
    <Card edge={tone === 'pass' || tone === 'fail' || tone === 'warn' || tone === 'run' ? tone : undefined} className="st-phase" title={<><span className="num muted">{index}</span> {phase.title}</>} label={phase.title} tools={<Badge dot={tone !== 'neutral'} tone={tone}>{label}</Badge>}>
      <p className="soft">{PHASE_PURPOSE[phase.id]}</p>
      {phase.state === 'running' ? <div className="st-gate" role="status"><Meter who="run" label={`${phase.title} attempts recorded`} value={last.recorded} max={last.planned} /><p><span className="num">{last.recorded}</span> of <span className="num">{last.planned}</span> attempts recorded</p></div>
        : <div className="st-gate"><Icon size={13} aria-hidden /><p>{phase.state !== 'waiting' ? '' : open ? 'Open. ' : 'Shut. '}{phase.reason}</p></div>}
      <p className="st-seeds muted">{seeds ? <>Seeds <span className="num">{seedSpan(seeds)}</span>, {phase.episodes_per_arm} per arm</> : 'No seeds left'}{phase.attempts.length > 1 || (open && last) ? <>, attempt {Math.min(phase.attempts.length + (open ? 1 : 0), phase.attempts_allowed)} of {phase.attempts_allowed}</> : null}</p>
    </Card>
  );
}

function LockCard({ study }: { study: Study }) {
  const { lock } = study;
  const [tone, label] = lock.sha256 ? ['pass', 'Locked'] as const : lock.can_lock ? ['accent', 'Can lock'] as const : ['neutral', study.status === 'inconclusive' ? 'Closed' : 'Waiting'] as const;
  const Icon = lock.can_lock ? LockKeyholeOpen : LockKeyhole;
  return (
    <Card edge={tone === 'pass' ? tone : undefined} className="st-phase" title={<><span className="num muted">4</span> Lock</>} label="Lock" tools={<Badge tone={tone} dot={tone !== 'neutral'}>{label}</Badge>}>
      <p className="soft">{PHASE_PURPOSE.lock}</p>
      <div className="st-gate"><Icon size={13} aria-hidden /><p>{lock.sha256 ? '' : lock.can_lock ? 'Open. ' : 'Shut. '}{lock.reason}</p></div>
      <p className="st-seeds muted">{lock.sha256 ? <>Digest <Hash value={lock.sha256} /></> : 'Uses no seeds'}</p>
    </Card>
  );
}

const IRREVERSIBLE: Record<'confirm' | 'lock' | 'cancel', { title: string; text: (study: Study) => string; action: string }> = {
  confirm: { title: 'Start the confirm phase?', action: 'Start confirm', text: study => `Confirm runs once: ${study.phases[2].episodes_per_arm} attempts for each of ${study.protocol.arms.length} arms. No verdict is shown here until all of them have finished. If it fails, is cancelled or the server stops, the study ends as inconclusive and cannot be confirmed again.` },
  lock: { title: 'Lock the result?', action: 'Lock result', text: () => 'The counts, intervals, test, decision, evaluation ids and code revisions are frozen with their own hash. Nothing in this study can be started or changed afterwards, and judging a recording again will not change it.' },
  cancel: { title: 'Cancel the confirm phase?', action: 'Cancel and end study', text: () => 'The recordings made so far are kept, but the study ends as inconclusive. A confirm phase cannot be repeated.' },
};

export function StudyPage({ id }: { id: string }) {
  const { value: study, error, reload, poll } = useLoad<Study>('/studies/' + id);
  const { busy, perform, refresh, refreshSystem } = useStudio();
  const toast = useToast();
  const [asking, setAsking] = useState<keyof typeof IRREVERSIBLE>();
  const running = study?.status === 'running';
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => { if (!document.hidden) poll(); }, 1000);
    return () => { clearInterval(timer); refresh().catch(() => {}); void refreshSystem(); }; // the run and demonstration counts in the sidebar
  }, [running, poll, refresh, refreshSystem]);
  if (error && !study) return <Page screen="studies" title="Study"><Notice tone="fail" title="Could not open this study." actions={<Button size="sm" onClick={reload}>Try again</Button>}>{error}</Notice></Page>;
  if (!study) return <Page screen="studies" title="Study"><Loading label="Loading the study…" /></Page>;

  const act = (action: () => Promise<unknown>, said: string) => perform(async () => { setAsking(undefined); await action(); toast(said); reload(); void refreshSystem(); });
  const start = (phase: PhaseId) => act(() => api(`/studies/${id}/phases/${phase}/start`, {}), `${PHASE_NAMES[phase]} is queued for every arm.`);
  const cancel = () => act(() => api(`/studies/${id}/cancel`, {}), 'Cancellation requested. The attempt in flight may finish first.');
  const lock = () => act(() => api(`/studies/${id}/lock`, {}), 'Result locked.');
  const exportStudy = () => perform(async () => saveBlob(new Blob([JSON.stringify(await api(`/studies/${id}/export`), null, 2)], { type: 'application/json' }), fileName(study.name, 'study') + '.json'));
  const [tone, label] = STUDY_STATUS[study.status];
  const [, pilot, confirm] = study.phases;
  const attempts = study.phases.flatMap(phase => phase.attempts);
  const pilotRun = pilot.attempts.filter(attempt => attempt.arms).at(-1);
  const confirmRun = confirm.attempts.at(-1);
  const next = study.next_phase;
  const reference = study.protocol.reference_arm;
  const { snapshot } = study.lock;
  const revisions = new Set(attempts.map(attempt => `${attempt.runtime?.revision} ${attempt.runtime?.dirty}`));

  return (
    <Page screen="studies" title={study.name} badge={<Badge tone={tone} dot>{label}</Badge>} sub={<span className="st-question">{study.question}</span>}
      actions={<>
        <Button icon={Download} disabled={busy} title="Protocol, phases, result and evidence ids, with the exact texts that were hashed" onClick={exportStudy}>Export</Button>
        {running && <Button icon={Square} disabled={busy} onClick={() => (confirm.state === 'running' ? setAsking('cancel') : cancel())}>Cancel phase</Button>}
        {next && <Button variant="primary" icon={Play} busy={busy} onClick={() => (next === 'confirm' ? setAsking('confirm') : start(next))}>{study.phases.find(phase => phase.id === next)!.attempts.length ? `Try ${PHASE_NAMES[next].toLowerCase()} again` : `Start ${PHASE_NAMES[next].toLowerCase()}`}</Button>}
        {study.lock.can_lock && <Button variant="primary" icon={LockKeyhole} busy={busy} onClick={() => setAsking('lock')}>Lock result</Button>}
      </>}>
      {study.status === 'altered' && <Notice tone="fail" title="The stored protocol was changed.">It no longer matches the hash taken when the study was created, so nothing more can run or be locked.</Notice>}
      {study.lock.matches === false && <Notice tone="fail" title="The locked result was changed.">The stored snapshot no longer matches its hash. Do not rely on the numbers below.</Notice>}
      {study.ended_because && study.status !== 'altered' && <Notice tone="warn" title={study.status === 'inconclusive' ? 'This study is inconclusive.' : 'This study has stopped.'}>{study.ended_because}</Notice>}
      <Warnings notes={study.notes ?? []} />

      <div className="st-phases">{study.phases.map((phase, index) => <PhaseCard key={phase.id} phase={phase} index={index + 1} />)}<LockCard study={study} /></div>

      <div className="st-body">
        <div className="stack">
          <Card title="Confirm result" sub={study.result ? `First verdict of every attempt on seeds ${seedSpan(confirmRun!.seeds)}. Ranges are Wilson 95% intervals.` : undefined} tools={study.result && <Badge tone={study.lock.sha256 ? 'pass' : 'neutral'} dot={!!study.lock.sha256}>{study.lock.sha256 ? 'Locked' : 'Not locked yet'}</Badge>}>
            {study.result ? <div className="stack">
              <ArmIntervals arms={study.result.arms} reference={reference} />
              <Decisions result={study.result} />
              {confirmRun?.arms && <div className="stack tight"><h3 className="st-h3">Verdict per seed</h3><SeedMatrix arms={confirmRun.arms} reference={reference} /><MatrixKey /></div>}
            </div>
              : confirm.state === 'running' ? <div className="stack tight"><p className="soft">Verdicts are withheld until every attempt has finished. Stopping early ends the study as inconclusive, so an early look cannot change the answer.</p><Meter who="run" label="Confirm attempts recorded" value={confirmRun!.recorded} max={confirmRun!.planned} /><p className="hint"><span className="num">{confirmRun!.recorded} of {confirmRun!.planned}</span> attempts recorded</p></div>
              : confirmRun ? <p className="soft">There is no result. {confirmRun.recorded} of the {confirmRun.planned} planned recordings {confirmRun.recorded === 1 ? 'was' : 'were'} made, and their verdicts are not counted. {confirmRun.comparison_id && <a href={to('compare', confirmRun.comparison_id)}>Open the unfinished comparison</a>}</p>
              : <p className="soft">No result yet. It comes only from the confirm phase: {plural(confirm.episodes_per_arm, 'attempt')} per arm on seeds <span className="num">{seedSpan(study.protocol.phases.confirm.seeds_by_attempt[0])}</span>.</p>}
          </Card>

          {pilotRun?.arms && <Card className="st-pilot" title="Pilot numbers" sub={`For planning only. These ${pilotRun.seeds.length * pilotRun.arms.length} attempts are never part of the confirm result.`} tools={<Badge outline>not pooled</Badge>}>
            <div className="stack"><ArmIntervals arms={pilotRun.arms} reference={reference} /><SeedMatrix arms={pilotRun.arms} reference={reference} /></div>
          </Card>}

          <Card title="Phase runs" sub="Every attempt at a phase, including the ones that did not count." flush>
            <Table label="Phase runs" dense rows={attempts} rowKey={attempt => attempt.phase + attempt.attempt} empty={<p className="hint st-none">Nothing has run. The protocol is fixed, and qualify can start.</p>} columns={[
              { key: 'phase', header: 'Phase', render: attempt => <>{attempt.comparison_id ? <a className="row-link" href={to('compare', attempt.comparison_id)}>{PHASE_NAMES[attempt.phase]}</a> : PHASE_NAMES[attempt.phase]}{attempt.attempt > 1 && <span className="muted"> {attempt.attempt}</span>}</> },
              { key: 'state', header: 'State', render: attempt => <StatusBadge status={attempt.status} /> },
              { key: 'seeds', header: 'Seeds', num: true, render: attempt => seedSpan(attempt.seeds) },
              { key: 'started', header: 'Started', render: attempt => <span className="st-date">{dateTime(attempt.started_at)}<br /><span className="hint" title="From the start of the phase to its last attempt, with the wait in the queue">{attempt.finished_at ? `took ${duration(took(attempt))}` : 'still running'}</span></span> },
              { key: 'revision', header: 'Revision', render: attempt => (attempt.runtime?.revision ? <span className="num" title={attempt.runtime.dirty ? 'With uncommitted backend changes' : undefined}>{attempt.runtime.revision.slice(0, 7)}{attempt.runtime.dirty && '+'}</span> : <span className="muted">not recorded</span>) },
              { key: 'headline', header: 'What happened', render: attempt => <div className="soft st-headline">{headline(attempt)}</div> },
            ]} />
          </Card>
        </div>

        <div className="stack">
          {snapshot && <Card title="Locked snapshot" edge={study.lock.matches ? 'pass' : 'fail'} tools={<Badge tone={study.lock.matches ? 'pass' : 'fail'} dot>{study.lock.matches ? 'Hash matches' : 'Hash differs'}</Badge>}>
            <div className="st-digest"><span className="small muted">SHA-256 of the snapshot</span><code>{study.lock.sha256}</code></div>
            <KeyValues items={[
              ['Locked', dateTime(snapshot.locked_at)],
              ...snapshot.phases.map((phase): [ReactNode, ReactNode] => [`${PHASE_NAMES[phase.phase]}${phase.attempt > 1 ? ` ${phase.attempt}` : ''} revision`, revisionOf(phase.runtime)]),
              ['MuJoCo', <span className="num">{snapshot.phases.at(-1)?.runtime?.mujoco ?? 'not recorded'}</span>],
              ['Evidence', `${plural(snapshot.evidence.length, 'evaluation')} and recording hashes`],
              ['Trail', <a href={to('runs', 'study', study.id)}>Recompute the counts</a>],
            ]} />
          </Card>}
          {revisions.size > 1 && <Notice tone="warn" title="Phases ran on different code.">Their revisions differ, so the phases may not behave the same. The confirm phase itself ran on one revision.</Notice>}
          <Card title="Protocol" sub={`Registered ${dateTime(study.created_at)}. It cannot be edited.`} tools={<Badge tone={study.protocol_matches ? 'pass' : 'fail'} dot>{study.protocol_matches ? 'Hash matches' : 'Hash differs'}</Badge>}>
            <div className="stack"><ProtocolReceipt protocol={study.protocol} sha256={study.protocol_sha256} /><Limits notes={study.notes ?? []} /></div>
          </Card>
        </div>
      </div>

      {asking && <Dialog title={IRREVERSIBLE[asking].title} onClose={() => setAsking(undefined)} footer={<><Button onClick={() => setAsking(undefined)}>Go back</Button><Button variant={asking === 'cancel' ? 'danger' : 'primary'} disabled={busy} onClick={() => void (asking === 'confirm' ? start('confirm') : asking === 'lock' ? lock() : cancel())}>{IRREVERSIBLE[asking].action}</Button></>}><p className="soft">{IRREVERSIBLE[asking].text(study)}</p>{asking === 'confirm' && <Warnings notes={study.notes ?? []} />}</Dialog>}
    </Page>
  );
}
