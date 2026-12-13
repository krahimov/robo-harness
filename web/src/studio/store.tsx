/** State shared by the screens: the server's records, the run being set up, and the recording that is open. */
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { api, type Artifact, type Bootstrap, type Demo, type Episode, type Experiment, type Frame, type Judge, type Scene } from '../types';
import type { SystemInfo } from './records';
import { useToast } from '../ui';
import { go } from '../shell/router';

export type StressSuite = 'none' | 'pen-v1' | 'general-v1';
/** Everything `POST /experiments` needs. `Restore configuration` writes a past run back into it. */
export type RunSetup = {
  name: string; demoIds: string[]; judgeId: string; scene: Scene; taskId: string; episodes: number; adapter: string; instructions: string;
  contextStrategy: 'uniform' | 'contact_aware'; maxAttempts: number; feedbackMode: 'none' | 'checkpoints'; maxCheckpoints: number; stressSuite: StressSuite;
};
export type Recording = { artifact?: Artifact; artifactId?: string; preview?: Frame; name: string; episode?: Episode };

const INITIAL: RunSetup = {
  name: 'Block to tray', demoIds: [], judgeId: '', scene: { seed: 42, variation: 0, friction: 0.8, cube_x: -0.22, cube_y: -0.08 }, taskId: '', episodes: 4, adapter: 'replay',
  instructions: 'Place the orange block inside the tray and release it.', contextStrategy: 'uniform', maxAttempts: 3, feedbackMode: 'none', maxCheckpoints: 2, stressSuite: 'none',
};
const DEFAULT_INSTRUCTION = 'Place the target block inside the tray and release it.';
export const MAX_CONTEXT = 8;
export const isActive = (status?: string) => status === 'queued' || status === 'running';
export const setupFrom = (run: Experiment): RunSetup => ({
  name: run.name, demoIds: run.context.map(demo => demo.id), judgeId: run.judge.id, scene: run.scene, taskId: run.task_id || '', episodes: run.episodes, adapter: run.adapter, instructions: run.instructions,
  contextStrategy: run.context_strategy || 'uniform', maxAttempts: run.max_attempts || 3, feedbackMode: run.feedback_mode || 'none', maxCheckpoints: run.max_checkpoints || 2, stressSuite: run.stress_suite || 'none',
});

function useStudioState() {
  const toast = useToast();
  const [data, setData] = useState<Bootstrap>();
  const [system, setSystem] = useState<SystemInfo>();
  const [offline, setOffline] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [setup, setSetup] = useState<RunSetup>(INITIAL);
  const [run, setRun] = useState<Experiment>();
  const [recording, setRecording] = useState<Recording>({ name: '' });
  const ticket = useRef(0);

  const refresh = useCallback(async () => { const next = await api<Bootstrap>('/bootstrap'); setData(next); setOffline(''); return next; }, []);
  const refreshSystem = useCallback(() => api<SystemInfo>('/system').then(next => { setSystem(next); setOffline(''); }).catch(problem => setOffline((problem as Error).message || 'The backend did not answer.')), []);
  const change = useCallback((patch: Partial<RunSetup>) => setSetup(current => ({ ...current, ...patch })), []);

  /** Run an action with the shared busy flag; a failure is shown on the page until dismissed. */
  const perform = useCallback(async (action: () => Promise<unknown>) => {
    setBusy(true); setError('');
    try { await action(); return true; } catch (problem) { setError((problem as Error).message); return false; } finally { setBusy(false); }
  }, []);

  /** Open a recording. A later call wins over an earlier one that is still loading. */
  const openRecording = useCallback(async (artifactId: string, name: string, episode?: Episode) => {
    const mine = ++ticket.current;
    const artifact = await api<Artifact>('/artifacts/' + artifactId);
    if (mine === ticket.current) setRecording({ artifact, artifactId, name, episode });
  }, []);
  const showPreview = useCallback((preview: Frame, name: string) => { ticket.current++; setRecording({ preview, name }); }, []);

  /** Choose the demonstration, its scene and its task together, as a fresh starting point. */
  const startFrom = useCallback((demo: Demo) => change({ demoIds: [demo.id], scene: demo.scene, taskId: demo.task_id || '', name: demo.name, instructions: demo.task?.description || DEFAULT_INSTRUCTION }), [change]);

  const reloadRun = useCallback(async (id: string) => {
    const next = await api<Experiment>('/experiments/' + id);
    setRun(next);
    setRecording(current => current.episode ? { ...current, episode: next.results?.find(episode => episode.id === current.episode!.id) ?? current.episode } : current);
    return next;
  }, []);
  const openRun = useCallback(async (id: string, episodeId?: string) => {
    const next = await api<Experiment>('/experiments/' + id);
    setRun(next); setSetup(setupFrom(next));
    const episode = next.results?.find(item => item.id === episodeId) ?? next.results?.[0];
    if (episode) await openRecording(episode.artifact_id, `${next.name} / attempt ${episode.index}`, episode);
    else { ticket.current++; setRecording({ name: 'Waiting for an attempt' }); }
    return next;
  }, [openRecording]);
  const startRun = useCallback(async () => {
    const next = await api<Experiment>('/experiments', {
      name: setup.name, demo_ids: setup.demoIds, judge_id: setup.judgeId, scene: setup.scene, episodes: setup.episodes, adapter: setup.adapter, context_strategy: setup.contextStrategy, instructions: setup.instructions,
      max_attempts: setup.maxAttempts, feedback_mode: setup.feedbackMode, max_checkpoints: setup.maxCheckpoints, stress_suite: setup.stressSuite, task_id: setup.taskId || null,
    });
    setRun(next); setRecording(current => ({ ...current, episode: undefined })); go('workspace', next.id);
    toast('Experiment queued. Each attempt records its own evidence.');
    await refresh(); void refreshSystem();
  }, [setup, refresh, refreshSystem, toast]);

  // First load: the newest demonstration is the starting context, and its recording is what the viewer shows.
  useEffect(() => {
    let live = true;
    // Stored in one step with the set-up, so a form opened directly by its address starts from the real one.
    api<Bootstrap>('/bootstrap').then(next => {
      if (!live) return;
      setData(next); setOffline('');
      const first = next.demos[0];
      change({ judgeId: next.judges[0]?.id || '' });
      if (!first) return;
      startFrom(first);
      if (ticket.current === 0) openRecording(first.artifact_id, first.name).catch(problem => setError(problem.message));
    }).catch(problem => live && setOffline(problem.message));
    return () => { live = false; };
  }, [change, startFrom, openRecording]);

  // The status bar shows live queue state. Poll faster while something is running, not at all in a hidden tab.
  const working = !!system?.lanes.some(lane => lane.running.length || lane.waiting.length);
  useEffect(() => {
    void refreshSystem();
    const timer = setInterval(() => { if (!document.hidden) void refreshSystem(); }, working ? 3000 : 15000);
    return () => clearInterval(timer);
  }, [refreshSystem, working]);

  // Follow the open run until it ends, then show its first attempt. Storing the final status ends this effect, so
  // what happens afterwards is decided by what is open at that moment, not by the effect still being mounted.
  const shown = useRef<{ run?: string; episode?: string }>({});
  shown.current = { run: run?.id, episode: recording.episode?.id };
  useEffect(() => {
    if (!run || !isActive(run.status)) return;
    let live = true;
    let asking = false;
    const timer = setInterval(async () => {
      if (asking) return;
      asking = true;
      try {
        const next = await api<Experiment>('/experiments/' + run.id);
        if (!live) return;
        setRun(next);
        if (isActive(next.status)) return;
        clearInterval(timer);
        const first = next.results?.[0];
        if (first && shown.current.run === next.id && !next.results?.some(episode => episode.id === shown.current.episode)) await openRecording(first.artifact_id, `${next.name} / attempt ${first.index}`, first);
        await refresh(); void refreshSystem();
      } catch (problem) { if (live) setError((problem as Error).message); } finally { asking = false; }
    }, 850);
    return () => { live = false; clearInterval(timer); };
  }, [run?.id, run?.status, refresh, refreshSystem, openRecording]);

  return useMemo(() => ({ data, system, offline, error, busy, setup, run, recording, setError, refresh, refreshSystem, perform, change, setRun, setRecording, openRecording, showPreview, startFrom, reloadRun, openRun, startRun }),
    [data, system, offline, error, busy, setup, run, recording, refresh, refreshSystem, perform, change, openRecording, showPreview, startFrom, reloadRun, openRun, startRun]);
}

type StudioState = ReturnType<typeof useStudioState>;
const StudioContext = createContext<StudioState | null>(null);
export function StudioProvider({ children }: { children: ReactNode }) { return <StudioContext.Provider value={useStudioState()}>{children}</StudioContext.Provider>; }
export function useStudio() { const value = useContext(StudioContext); if (!value) throw new Error('useStudio needs a StudioProvider'); return value; }
/** The records once they are loaded. The shell does not render a screen before that. */
export function useRecords(): Bootstrap { const { data } = useStudio(); if (!data) throw new Error('Records are not loaded yet'); return data; }

export function useContextDemos(): Demo[] {
  const { data, setup } = useStudio();
  return useMemo(() => setup.demoIds.map(id => data?.demos.find(demo => demo.id === id)).filter((demo): demo is Demo => !!demo), [data, setup.demoIds]);
}
export const judgeOf = (data: Bootstrap, id: string): Judge | undefined => data.judges.find(judge => judge.id === id);
