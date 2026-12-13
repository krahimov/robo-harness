import { useEffect, useRef, useState } from 'react';
import { GraduationCap } from 'lucide-react';
import { Button, Empty, Loading, Notice, Segmented, useToast } from '../../ui';
import { api } from '../../types';
import { useStudio } from '../../studio/store';
import { Page } from '../../shell/Page';
import { go, swap, useRoute } from '../../shell/router';
import { NewRun } from './NewRun';
import { RunDetail } from './RunDetail';
import { RunList } from './RunList';
import { useTeach } from './useTeach';
import './teach.css';

/** `#/teach/<run id>` is a run. `#/teach/new` sets one up, and `#/teach/new/<scene id>` starts from that scene. */
export default function TeachScreen() {
  const { busy, perform, refresh, refreshSystem } = useStudio();
  const toast = useToast();
  const { parts: [id, sceneId] } = useRoute();
  const { runs, policies, status, problem, statusProblem, reload } = useTeach();
  const [cancelling, setCancelling] = useState<string[]>([]);
  const creating = id === 'new';
  // The form stays mounted once opened, so looking at a run does not lose what was set up.
  const [opened, setOpened] = useState(creating);
  const last = useRef('');
  useEffect(() => { if (creating) setOpened(true); else if (id) last.current = id; }, [creating, id]);
  useEffect(() => { if (!id && runs?.[0]) swap('teach', runs[0].id); }, [id, runs]);

  const run = runs?.find(item => item.id === id);
  // A run made in another window is not in the list yet: read the list once more before saying that it is missing.
  const [asked, setAsked] = useState('');
  const unknown = !!runs && !!id && !creating && !run && asked !== id;
  useEffect(() => { if (unknown) void reload().then(() => setAsked(id)); }, [unknown, id, reload]);
  const showRuns = () => go('teach', ...(last.current ? [last.current] : []));
  const cancel = (target: string) => perform(async () => {
    setCancelling(ids => [...ids, target]);
    try { await api(`/teacher-student/runs/${target}/cancel`, {}); toast('Cancellation requested. Work already finished is kept.'); await reload(); } catch (failure) { setCancelling(ids => ids.filter(item => item !== target)); throw failure; }
  });
  const activate = (policyId: string) => perform(async () => {
    await api(`/teacher-student/policies/${policyId}/activate`, {});
    await Promise.all([reload(), refresh()]);
    toast('This checkpoint is now the one the student server loads for Policy v2.');
  });

  return (
    <Page screen="teach" views={<Segmented label="View" items={[{ id: 'runs', label: 'Runs', count: runs?.length }, { id: 'new', label: 'New run' }]} value={creating ? 'new' : 'runs'} onChange={next => (next === 'new' ? go('teach', 'new') : showRuns())} />}>
      {problem && <Notice tone="fail" title="The runs could not be loaded." actions={<Button size="sm" onClick={() => void reload()}>Try again</Button>}>{problem}</Notice>}
      {statusProblem && <Notice tone="warn" title="Checkpoints and planner status could not be loaded." actions={<Button size="sm" onClick={() => void reload()}>Try again</Button>}>{statusProblem}</Notice>}
      {opened && <NewRun status={status} sceneId={creating ? sceneId : undefined} hidden={!creating} onStarted={async (created, move) => { await reload(); void refreshSystem(); move(() => go('teach', created.id)); }} />}
      {!creating && (!runs ? !problem && <Loading label="Loading runs…" />
        : !runs.length ? <Empty icon={GraduationCap} title="No runs yet" action={<Button variant="primary" onClick={() => go('teach', 'new')}>Set up a run</Button>}>A run trains a student from a scripted teacher and measures it against the teacher and a plain replay on starts it never trained on.</Empty>
          : <div className="list-detail tc-layout">
            <RunList runs={runs} selected={run?.id} status={status} onSelect={next => { swap('teach', next); requestAnimationFrame(() => document.querySelector('.tc-detail')?.scrollIntoView({ block: 'start' })); }} onNew={() => go('teach', 'new')} />
            {run ? <RunDetail key={run.id} run={run} policies={policies} busy={busy} cancelling={cancelling.includes(run.id)} onCancel={() => void cancel(run.id)} onActivate={policyId => void activate(policyId)} />
              : unknown ? <Loading label="Looking for this run…" /> : id && <Empty title="This run is not in the records">It may belong to another data folder. Pick a run from the list.</Empty>}
          </div>)}
    </Page>
  );
}
