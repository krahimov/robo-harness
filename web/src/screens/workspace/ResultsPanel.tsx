/** The open run: its attempts, the judge's report on one of them, and the human decision. */
import { useState } from 'react';
import { Camera, Check, Download, RefreshCw, RotateCcw, Save, ShieldCheck, Square, X } from 'lucide-react';
import { Badge, Button, Empty, Loading, More, Notice, StatusBadge, useToast } from '../../ui';
import { Meter, SeedGrid } from '../../ui/charts';
import { adapterName, dateTime, humanize, plural, tidyNumbers } from '../../ui/format';
import { api, type Demo, type Episode, type Experiment } from '../../types';
import { download, fileName, firstVerdict } from '../../studio/records';
import { WITHHELD } from '../../studio/comparisons';
import { isActive, MAX_CONTEXT, setupFrom, useStudio } from '../../studio/store';
import { CameraFrameDialog, type CameraFrame } from '../../dialogs/CameraFrameDialog';
import { to } from '../../shell/router';
import { AstraDetails } from './AstraDetails';

const attemptName = (run: Experiment, episode: Episode) => episode.phase === 'holdout' ? `Final evaluation ${(run.holdout_seeds?.indexOf(episode.scene.seed) ?? 0) + 1}` : episode.phase === 'development' ? `Development ${episode.attempt}` : `Attempt ${episode.index}`;

export function ResultsPanel({ run, frameIndex }: { run?: Experiment; frameIndex: number }) {
  const { setup, change, busy, perform, recording, openRecording, reloadRun, refresh } = useStudio();
  const toast = useToast();
  const [note, setNote] = useState('');
  const [camera, setCamera] = useState<CameraFrame>();
  if (!run) return <Empty icon={ShieldCheck} title="No run is open">Set up a run, or open one from <a href={to('experiments')}>Experiments</a>. Its attempts and verdicts appear here.</Empty>;
  const episodes = run.results ?? [];
  const episode = episodes.find(item => item.id === recording.episode?.id);
  const evaluation = episode?.evaluations[0];
  const running = isActive(run.status);
  const astra = run.adapter === 'astra';
  const passes = episodes.filter(item => firstVerdict(item)?.status === 'pass').length;
  const resolved = episodes.filter(item => ['pass', 'fail'].includes(firstVerdict(item)?.status)).length;
  // The export follows each attempt's latest verdict; the score above follows the first one.
  const exportable = episodes.filter(item => item.evaluations[0]?.status === 'pass').length;
  const review = episode?.reviews[0];
  const open = (item: Episode) => perform(async () => { setNote(''); await openRecording(item.artifact_id, `${run.name} / attempt ${item.index}`, item); });
  const decide = (decision: string) => perform(async () => { await api(`/episodes/${episode!.id}/reviews`, { decision, note }); await reloadRun(run.id); setNote(''); toast('Human review saved.'); });
  return (
    <div className="ws-results">
      <section className="ws-section">
        <div className="row between"><StatusBadge status={run.status} /><span className="small muted">{dateTime(run.created_at)}</span></div>
        {run.withheld ? <Notice title="Verdicts are hidden for now">{WITHHELD}</Notice> : <div className="ws-score"><strong className="num">{astra ? `${run.holdout_passes || 0}/${run.holdout_completed || 0}` : `${passes}/${resolved}`}</strong><span>{run.fault_injection ? 'diagnostic episode, no holdouts' : astra ? 'final evaluations passed' : 'resolved attempts passed'}<small>{adapterName(run.adapter)}, {plural(run.context.length, 'demonstration')} in context</small></span></div>}
        {running && <><Meter who="run" label="Attempts judged" value={run.completed} max={astra ? run.episodes + (run.max_attempts || 3) : run.episodes} /><p className="hint" role="status">{run.completed} of {run.episodes} recordings judged</p></>}
        {run.error && <Notice tone="fail">{run.error}</Notice>}
        <div className="row wrap">
          {running ? <Button size="sm" icon={Square} onClick={() => perform(async () => { await api(`/experiments/${run.id}/cancel`, {}); toast('Cancellation requested. Judging already in flight may finish first.'); })}>Cancel run</Button>
            : <><Button size="sm" icon={RotateCcw} onClick={() => { change(setupFrom(run)); toast('Run configuration restored.'); }}>Restore setup</Button>{exportable > 0 && <Button size="sm" icon={Download} disabled={busy} title={`${plural(exportable, 'attempt')} whose latest verdict is a pass`} onClick={() => perform(async () => { await download('/datasets/export', { name: run.name + '-passing', experiment_id: run.id, only_passing: true }, fileName(run.name + '-passing', 'dataset') + '.zip'); toast('Exported the passing attempts as a LeRobot-compatible bundle.'); })}>Export passing</Button>}</>}
          <a className="small" href={to('runs', 'experiment', run.id)}>Evidence trail</a>
        </div>
        <AstraDetails run={run} />
      </section>

      <section className="ws-section">
        <header><h2>Attempts</h2><span className="num muted">{episodes.length} of {run.episodes}</span></header>
        {episodes.length ? <>
          <SeedGrid size="lg" label="Attempts" cells={episodes.map(item => ({ key: item.id, seed: item.scene.seed, status: firstVerdict(item)?.status ?? 'pending', title: `${attemptName(run, item)}, seed ${item.scene.seed}: ${firstVerdict(item)?.status ?? 'pending'}` }))} selected={episode?.id} onSelect={cell => open(episodes.find(item => item.id === cell.key)!)} />
          {episode && <div className="row between"><span><strong style={{ fontWeight: 500 }}>{attemptName(run, episode)}</strong><br /><span className="small muted">{episode.stress_case?.label || `Seed ${episode.scene.seed}`}, {episode.duration.toFixed(1)} s</span></span><StatusBadge status={evaluation?.status || 'pending'} /></div>}
        </> : running ? <Loading compact label="Simulating and recording evidence…" /> : <Empty compact title="No completed attempts" />}
      </section>

      {episode && evaluation && <section className="ws-section">
        <header><h2>{evaluation.judge.name}</h2><span className="num muted">v{evaluation.judge.version}</span></header>
        <p className="soft">{evaluation.summary}</p>
        <div className="row wrap">
          <Button size="sm" icon={Camera} disabled={busy} onClick={() => perform(async () => setCamera(await api<CameraFrame>(`/episodes/${episode.id}/camera?frame=${frameIndex}`)))}>Camera frame</Button>
          <Button size="sm" icon={RefreshCw} disabled={busy || !setup.judgeId} title="Adds an evaluation by the judge chosen in Set up. The first verdict is kept." onClick={() => perform(async () => { await api(`/episodes/${episode.id}/evaluate`, { judge_id: setup.judgeId }); await reloadRun(run.id); toast('New judge evaluation saved.'); })}>Judge again</Button>
        </div>
        {episode.state_verdict && <More summary={`Fixed numerical checks: ${episode.state_verdict.status}`}><ul className="stack tight">{episode.state_verdict.outcomes.map(outcome => <li key={outcome.id} className="hint">{humanize(outcome.id)}: {outcome.status}. {tidyNumbers(outcome.explanation)}</li>)}</ul></More>}
        {episode.evaluations.length > 1 && <More open={episode.evaluations.some(item => item.status !== evaluation.status)} summary={`${episode.evaluations.length} evaluations of this attempt`}><ul className="stack tight">{episode.evaluations.map((item, index) => <li key={item.id} className="row between"><span>{item.judge.name}, v{item.judge.version}{index === episode.evaluations.length - 1 && <span className="muted"> (first, used in reports)</span>}</span><StatusBadge status={item.status} /></li>)}</ul></More>}
        {!!episode.feedback_trace?.length && <More open summary={`Camera checkpoints (${episode.feedback_trace.length})`}><ul className="stack tight">{episode.feedback_trace.map(trace => <li key={trace.checkpoint} className="hint"><strong className="num">{trace.t.toFixed(2)} s</strong> {trace.decision}. {trace.summary} {trace.evidence_artifact_id && <a href={'/api/artifacts/' + trace.evidence_artifact_id} target="_blank" rel="noreferrer">Images and state</a>}</li>)}</ul></More>}
      </section>}

      {episode && evaluation && <section className="ws-section">
        <header><h2>Human review</h2>{review ? <StatusBadge status={review.decision} /> : <Badge outline>not reviewed</Badge>}</header>
        {review?.note && <blockquote className="soft">{review.note}</blockquote>}
        <textarea className="input" aria-label="Human review note" placeholder="Add a correction, or explain the decision" value={note} onChange={event => setNote(event.target.value)} maxLength={4000} rows={2} />
        <div className="row wrap"><Button size="sm" icon={Check} disabled={busy} onClick={() => decide('accept')}>Accept</Button><Button size="sm" disabled={busy} onClick={() => decide('revise_context')}>Revise context</Button><Button size="sm" icon={X} disabled={busy} onClick={() => decide('reject')}>Reject</Button></div>
        {review?.decision === 'accept' && <Button size="sm" icon={Save} disabled={busy} onClick={() => perform(async () => { const demo = await api<Demo>(`/episodes/${episode.id}/promote`, { name: `${run.name} / seed ${episode.scene.seed}` }); await refresh(); const room = setup.demoIds.length < MAX_CONTEXT; if (room) change({ demoIds: [...setup.demoIds, demo.id] }); toast(room ? 'Saved as a candidate demonstration and added to the context.' : `Saved as a candidate demonstration. The context already holds ${MAX_CONTEXT}, so it was not added.`); })}>Save as demonstration</Button>}
      </section>}
      {camera && <CameraFrameDialog frame={camera} onClose={() => setCamera(undefined)} />}
    </div>
  );
}
