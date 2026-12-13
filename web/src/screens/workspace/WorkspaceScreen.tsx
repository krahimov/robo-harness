import { useEffect, useRef, useState } from 'react';
import { Activity, Download, FileText, Play } from 'lucide-react';
import { Button, Empty, Loading, Segmented, StatusBadge, useToast } from '../../ui';
import { api, type PreflightReport, type TaskSpec } from '../../types';
import { download, fileName } from '../../studio/records';
import { useRecords, useStudio } from '../../studio/store';
import { Page } from '../../shell/Page';
import { swap, to, useRoute } from '../../shell/router';
import { useWorkbench } from '../../workbench/model';
import { Workbench } from '../../workbench/Workbench';
import { PreflightDialog } from '../../dialogs/PreflightDialog';
import { TaskSpecDialog } from '../../dialogs/TaskSpecDialog';
import { SetupPanel } from './SetupPanel';
import { ResultsPanel } from './ResultsPanel';
import './workspace.css';

export default function WorkspaceScreen() {
  const data = useRecords();
  const { setup, run: current, recording, busy, perform, openRun, startRun } = useStudio();
  const toast = useToast();
  const { parts: [runId, episodeId] } = useRoute();
  // A run address always shows that run, never the one that was open before.
  const run = !runId || current?.id === runId ? current : undefined;
  const [missing, setMissing] = useState('');
  const [panel, setPanel] = useState<'setup' | 'results'>(runId ? 'results' : 'setup');
  const [task, setTask] = useState<TaskSpec>();
  const [preflight, setPreflight] = useState<PreflightReport>();

  // The address names the run, so a reload or a shared link opens the same attempt.
  const opened = useRef('');
  useEffect(() => {
    if (!runId) { setPanel('setup'); return; }
    setPanel('results');
    if (run?.id === runId && (!episodeId || recording.episode?.id === episodeId)) return;
    if (opened.current === runId + '/' + episodeId) return;
    opened.current = runId + '/' + episodeId;
    setMissing('');
    openRun(runId, episodeId).catch(() => setMissing(runId));
  }, [runId, episodeId]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (runId && run?.id === runId && recording.episode) { opened.current = runId + '/' + recording.episode.id; swap('workspace', runId, recording.episode.id); } }, [runId, run?.id, recording.episode]);

  const episode = run?.results?.find(item => item.id === recording.episode?.id) ?? recording.episode;
  const evaluation = episode?.evaluations[0];
  const wb = useWorkbench({ artifact: recording.artifact, artifactId: recording.artifactId, preview: recording.preview, task: run?.task, outcomes: evaluation?.outcomes });
  const ready = data.adapters.find(adapter => adapter.id === setup.adapter)?.ready;
  const blocked = !setup.judgeId ? 'Choose a judge first' : setup.adapter === 'replay' && !setup.demoIds.length ? 'Trajectory replay needs a demonstration' : !ready ? 'This model is not connected' : setup.adapter === 'astra' && setup.scene.embodiment !== 'franka-panda-v1' ? 'This model needs a Franka scene' : '';
  return (
    <Page screen="workspace" fill title={panel === 'results' && run ? run.name : panel === 'results' && runId ? 'Run' : setup.name || 'Untitled run'} badge={panel === 'results' && run && <StatusBadge status={run.status} />}
      views={<Segmented label="Panel" items={[{ id: 'setup', label: 'Set up' }, { id: 'results', label: 'Results', count: run?.results?.length }]} value={panel} onChange={setPanel} />}
      actions={<>
        <Button icon={FileText} onClick={() => perform(async () => { const next = await api<{ task: TaskSpec }>('/scene/preview' + (setup.taskId ? '?task_id=' + encodeURIComponent(setup.taskId) : ''), setup.scene); setTask(next.task); })}>Task</Button>
        <Button icon={Activity} disabled={busy} onClick={() => perform(async () => setPreflight(await api<PreflightReport>('/audit/preflight', { scene: setup.scene, demo_ids: setup.demoIds, adapter: setup.adapter, context_strategy: setup.contextStrategy, include_cameras: true })))}>Pre-flight</Button>
        <Button icon={Download} disabled={busy || !setup.judgeId} title="A portable bundle: task, judge, demonstrations and dataset" onClick={() => perform(async () => { await download('/skill-packs/export', { name: setup.name || 'skill-pack', scene: setup.scene, task_id: setup.taskId || null, demo_ids: setup.demoIds, judge_id: setup.judgeId, stress_suite: setup.stressSuite }, fileName(setup.name, 'skill-pack') + '.zip'); toast('Exported the Skill Pack with its task, judge, demonstrations and dataset.'); })}>Skill Pack</Button>
        <Button variant="primary" icon={Play} busy={busy} disabled={!!blocked} title={blocked || undefined} onClick={() => perform(startRun)}>Run experiment</Button>
      </>}>
      <div className="ws">
        <aside className="ws-panel" aria-label={panel === 'setup' ? 'Run setup' : 'Run results'}>{panel === 'setup' ? <SetupPanel onPreview={() => {}} /> : runId && !run ? (missing === runId ? <Empty title="This run could not be opened">It may belong to another data folder. Open one from <a href={to('experiments')}>Experiments</a>.</Empty> : <Loading compact label="Opening the run…" />) : <ResultsPanel run={run} frameIndex={wb.playback.index} />}</aside>
        <Workbench wb={wb} name={recording.name} layout="fill" />
      </div>
      {task && <TaskSpecDialog task={task} onClose={() => setTask(undefined)} />}
      {preflight && <PreflightDialog report={preflight} onClose={() => setPreflight(undefined)} />}
    </Page>
  );
}
