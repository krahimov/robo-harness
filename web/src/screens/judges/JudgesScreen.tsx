/** Judges: what each version looks for, how well it agrees with people, and how it is revised. */
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { ArrowLeft, Check, ClipboardCheck, Copy, Plus, RefreshCw } from 'lucide-react';
import { Badge, Button, Empty, IconButton, More, Tabs, useToast, type Choice } from '../../ui';
import { modelName, plural } from '../../ui/format';
import { api, type Judge, type TaskSpec } from '../../types';
import { useRecords, useStudio } from '../../studio/store';
import { JudgeDialog } from '../../dialogs/JudgeDialog';
import { TaskSpecDialog } from '../../dialogs/TaskSpecDialog';
import { Page } from '../../shell/Page';
import { go, ifStillHere, swap, to, useRoute } from '../../shell/router';
import { CalibrationTab } from './CalibrationTab';
import { JudgeList, Rules } from './JudgeList';
import { Overview } from './Overview';
import { Proposals } from './Proposals';
import { CaseList, Review, type Draft } from './Review';
import { Samples } from './Samples';
import { casesOf, familiesOf, kindName, latestLabels, useLab, useRequirementNames, type FrozenSample, type HumanLabel, type JudgeRecord, type Proposal, type ReviewItem } from './records';
import './judges.css';

type TabId = 'overview' | 'calibration' | 'review' | 'samples' | 'proposals';
const TAB_IDS: TabId[] = ['overview', 'calibration', 'review', 'samples', 'proposals'];
const compact = matchMedia('(max-width: 860px)');
const useCompact = () => useSyncExternalStore(notify => { compact.addEventListener('change', notify); return () => compact.removeEventListener('change', notify); }, () => compact.matches);

export default function JudgesScreen() {
  const { judges: records, tasks = [] } = useRecords();
  const judges = records as JudgeRecord[];
  const { setup, change, perform, refresh, setError } = useStudio();
  const toast = useToast();
  const narrow = useCompact();
  const { parts: [id, wantedTab, caseId] } = useRoute();
  const tab = TAB_IDS.find(item => item === wantedTab) ?? 'overview';
  const families = useMemo(() => familiesOf(judges), [judges]);
  const judge = id ? judges.find(item => item.id === id) : narrow ? undefined : judges.find(item => item.kind === 'vlm') ?? judges[0];
  const family = families.find(item => item.versions.some(version => version.id === judge?.id));
  const lab = useLab(judge?.id);

  const [editing, setEditing] = useState<Partial<Judge>>();
  const [task, setTask] = useState<TaskSpec>();
  const [working, setWorking] = useState('');
  const [hide, setHide] = useState(true);
  const [labels, setLabels] = useState<Record<string, Draft>>({});
  const [saved, setSaved] = useState<Record<string, ReviewItem>>({});
  const [rubrics, setRubrics] = useState<Record<string, string>>({});
  const [proposalId, setProposalId] = useState('');

  const cases = useMemo(() => casesOf(lab, saved), [lab.queue.value, lab.samples.value, lab.calibration.value, saved]); // eslint-disable-line react-hooks/exhaustive-deps
  // The tasks this judge has seen name its requirements; other tasks may use the same id for something else.
  const known = useMemo(() => (cases.length ? cases.map(entry => entry.item.task) : tasks), [tasks, cases]);
  const names = useRequirementNames(known);

  const { reload } = lab;

  // Another section starts at its top.
  const detail = useRef<HTMLDivElement>(null);
  useEffect(() => { detail.current?.closest('.page-scroll')?.scrollTo(0, 0); }, [tab, narrow, judge?.id]);

  // The page shows a failure at its top, which may be scrolled away from the button that caused it. The shared busy flag is
  // not used: drafting a rubric takes a minute, and the other screens stay usable meanwhile.
  const act = async (name: string, action: () => Promise<void>) => { setWorking(name); setError(''); try { await action(); } catch (problem) { setError((problem as Error).message); toast((problem as Error).message, 'fail'); } finally { setWorking(''); } };
  const showTask = useCallback(() => perform(async () => { const next = await api<{ task: TaskSpec }>('/scene/preview' + (setup.taskId ? '?task_id=' + encodeURIComponent(setup.taskId) : ''), setup.scene); setTask(next.task); }), [perform, setup.taskId, setup.scene]);
  const saveLabels = (item: ReviewItem, outcomes: HumanLabel[]) => act('labels', async () => {
    const key = item.evaluation.id, still = ifStillHere();
    const { created_at } = await api<{ created_at: string }>(`/evaluations/${key}/labels`, { outcomes: outcomes.map(({ id, status, note }) => ({ id, status, note })) });
    setSaved(current => ({ ...current, [key]: { ...item, labels: latestLabels(item.labels, outcomes.map(outcome => ({ ...outcome, created_at }))) } }));
    setLabels(current => { const { [key]: _, ...rest } = current; return rest; });
    if (judge) still(() => swap('judges', judge.id, 'review', key));
    reload();
  });
  const freeze = () => act('freeze', async () => { const sample = await api<FrozenSample>(`/judges/${judge!.id}/calibration-sets`, {}); reload(); toast(`Froze ${plural(sample.items.length, 'case')} for review.`); });
  const propose = () => act('propose', async () => { const next = await api<Proposal>(`/judges/${judge!.id}/rubric-proposals`, {}); reload(); setProposalId(next.id); toast('Rubric draft saved. Read the changes before accepting it.'); });
  const accept = (proposal: Proposal, rubric: string) => act('accept', async () => { const still = ifStillHere(); const next = await api<JudgeRecord>(`/rubric-proposals/${proposal.id}/accept`, { rubric }); await refresh(); reload(); still(() => go('judges', next.id)); toast(`Saved ${next.name} v${next.version}. Run fresh evaluations to measure its agreement.`); });
  const newJudge = () => setEditing({ name: 'New evaluator', kind: 'vlm', rubric: judges[0]?.rubric ?? '', tools: ['inspect_state', 'replay_frames'], require_review: true });

  const tabs: Choice<TabId>[] = [
    { id: 'overview', label: 'Overview' },
    { id: 'calibration', label: 'Calibration' },
    { id: 'review', label: 'Review', count: lab.queue.value?.pending },
    { id: 'samples', label: 'Frozen samples', count: lab.samples.value?.length || undefined },
    { id: 'proposals', label: 'Rubric proposals', count: lab.proposals.value?.length || undefined },
  ];
  const list = <JudgeList families={families} openId={judge?.id} tab={tab === 'overview' ? [] : [tab]} />;
  const openCase = caseId ?? cases.find(entry => entry.item.labels.length < entry.item.task.requirements.length)?.item.evaluation.id ?? cases[0]?.item.evaluation.id;
  const caseList = judge && cases.length > 0 && <CaseList judge={judge} cases={cases} lab={lab} openId={openCase} hide={hide} />;
  const chosen = judge?.id === setup.judgeId;
  return (
    <Page screen="judges" actions={<>
      <IconButton icon={RefreshCw} label="Read the labels and queue again" onClick={() => { reload(); void refresh(); }} disabled={!judge} />
      <Button variant={tab === 'review' || tab === 'proposals' ? 'secondary' : 'primary'} icon={Plus} onClick={newJudge}>Create judge</Button>
    </>}>
      {!judges.length ? <Empty icon={ClipboardCheck} title="No judge yet" action={<Button icon={Plus} onClick={newJudge}>Create judge</Button>}>A judge reads the evidence of a recorded attempt against the task requirements. A run needs one.</Empty>
        : <div className="jd-split">
          {!(narrow && id) && <div className="jd-side">{list}{tab === 'review' && !narrow ? caseList : <Rules onTask={showTask} />}</div>}
          {(!narrow || id) && <div className="jd-pane">{judge && family ? <div className="jd-detail" ref={detail}>
            {narrow && <a className="btn link" href={to('judges')}><ArrowLeft size={13} />All judges</a>}
            <header className="jd-head">
              <div className="grow"><h2>{judge.name}</h2><div className="row wrap"><Badge outline>v{judge.version}</Badge><Badge outline>{kindName(judge)}</Badge>{judge.kind === 'vlm' && <Badge outline>{modelName(judge.model)}</Badge>}<Badge outline>{judge.require_review ? 'human review on every attempt' : 'review on uncertainty'}</Badge>{chosen && <Badge tone="accent">used for the next run</Badge>}</div></div>
              <div className="row wrap">
                {!chosen && <Button icon={Check} title="Choose this version in the workspace" onClick={() => { change({ judgeId: judge.id }); toast(`The next run will use ${judge.name} v${judge.version}.`); }}>Use for the next run</Button>}
                <Button icon={Copy} onClick={() => setEditing(judge)}>New version</Button>
              </div>
            </header>
            <Tabs label="Judge sections" items={tabs} value={tab} onChange={next => swap('judges', judge.id, ...(next === 'overview' ? [] : [next]))} />
            {tab === 'overview' && <Overview key={judge.id} judge={judge} family={family} onTask={setTask} />}
            {tab === 'calibration' && <CalibrationTab judge={judge} family={family} lab={lab} names={names} />}
            {tab === 'review' && <>{narrow && caseList && <More summary={`All ${cases.length} cases`}>{caseList}</More>}<Review judge={judge} lab={lab} cases={cases} wanted={caseId} hide={hide} onHide={setHide} drafts={labels} onDraft={(key, next) => setLabels(current => ({ ...current, [key]: next }))} working={working === 'labels'} onSave={saveLabels} onTask={setTask} /></>}
            {tab === 'samples' && <Samples judge={judge} lab={lab} working={working === 'freeze'} onFreeze={freeze} />}
            {tab === 'proposals' && <Proposals key={judge.id} judge={judge} lab={lab} drafts={rubrics} setDraft={(key, text) => setRubrics(current => ({ ...current, [key]: text }))} chosen={proposalId} onChoose={setProposalId} working={working} onPropose={propose} onAccept={accept} />}
          </div> : <Empty icon={ClipboardCheck} title="This judge version is not saved here" action={<a className="btn" href={to('judges')}>Show the judges</a>}>No record has the id in the address. The studio holds {plural(judges.length, 'judge version')}.</Empty>}</div>}
        </div>}
      {task && <TaskSpecDialog task={task} onClose={() => setTask(undefined)} />}
      {editing && <JudgeDialog judge={editing} onClose={() => setEditing(undefined)} onSaved={next => { change({ judgeId: next.id }); setEditing(undefined); go('judges', next.id); toast(`Saved ${next.name} v${next.version}, chosen for the next run. Past evaluations keep the version they used.`); }} />}
    </Page>
  );
}
