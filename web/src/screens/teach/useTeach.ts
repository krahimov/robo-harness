/** Runs, trained policies and planner status, kept fresh while a run is queued or running. */
import { useCallback, useEffect, useRef, useState } from 'react';
import { api, type TsStatus } from '../../types';
import { isLive, type Policy, type Run } from '../../studio/teacher';

export function useTeach() {
  const [runs, setRuns] = useState<Run[]>();
  const [policies, setPolicies] = useState<Policy[]>([]);
  const [status, setStatus] = useState<TsStatus>();
  const [problem, setProblem] = useState('');
  const asking = useRef(false);

  const loadRuns = useCallback(async () => { setRuns(await api<Run[]>('/teacher-student/runs')); setProblem(''); }, []);
  const loadRest = useCallback(async () => {
    const [nextStatus, nextPolicies] = await Promise.all([api<TsStatus>('/teacher-student/status'), api<Policy[]>('/teacher-student/policies')]);
    setStatus(nextStatus); setPolicies(nextPolicies);
  }, []);
  const reload = useCallback(() => Promise.all([loadRuns(), loadRest()]).then(() => {}, error => setProblem((error as Error).message)), [loadRuns, loadRest]);

  // Policies and the active checkpoint change when an iteration or a run finishes, so they are read again then.
  const steps = runs?.map(run => `${run.id}${run.status}${run.iterations?.length ?? 0}`).join();
  useEffect(() => { void reload(); }, [reload]);
  useEffect(() => { if (steps) loadRest().catch(error => setProblem((error as Error).message)); }, [steps, loadRest]);

  const live = !!runs?.some(isLive);
  useEffect(() => {
    if (!live) return;
    const timer = setInterval(() => {
      if (asking.current || document.hidden) return;
      asking.current = true;
      loadRuns().catch(error => setProblem((error as Error).message)).finally(() => { asking.current = false; });
    }, 1500);
    return () => clearInterval(timer);
  }, [live, loadRuns]);
  return { runs, policies, status, problem, reload };
}
