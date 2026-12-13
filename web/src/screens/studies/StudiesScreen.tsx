/** `#/studies` lists the studies, `#/studies/new` writes a protocol, `#/studies/<id>` runs and reports one. */
import { Microscope, Plus } from 'lucide-react';
import { Badge, Button, Card, Empty, Loading, Notice, Table } from '../../ui';
import { IntervalBar } from '../../ui/charts';
import { dateTime } from '../../ui/format';
import { useLoad } from '../../studio/records';
import { Page } from '../../shell/Page';
import { go, to, useRoute } from '../../shell/router';
import { NewStudy } from './NewStudy';
import { StudyPage } from './StudyPage';
import { DECISIONS, PHASE_PURPOSE, phaseState, STUDY_STATUS, whoIs, type Study } from './studies';
import './studies.css';

export default function StudiesScreen() {
  const { parts: [id] } = useRoute();
  return !id ? <StudyList /> : id === 'new' ? <NewStudy /> : <StudyPage key={id} id={id} />;
}

/** Four marks for the four phases, each with its state in words for a screen reader. */
function Progress({ study }: { study: Study }) {
  const steps = [...study.phases.map(phase => ({ title: phase.title, tone: phaseState(phase)[0], label: phaseState(phase)[1] })), { title: 'Lock', tone: study.status === 'locked' ? 'pass' : 'neutral', label: study.status === 'locked' ? 'Locked' : 'Not locked' }];
  return <ol className="st-steps">{steps.map(step => <li key={step.title} className={step.tone} title={`${step.title}: ${step.label}`}><i />{step.title}{step.tone === 'fail' || step.tone === 'warn' ? <small>{step.label.toLowerCase()}</small> : <span className="sr-only">: {step.label}</span>}</li>)}</ol>;
}

function StudyList() {
  const { value: studies, error, reload } = useLoad<Study[]>('/studies');
  return (
    <Page screen="studies" sub="A study answers one question with a protocol that is written down and hashed before anything runs. Its result comes from one confirm phase on seeds nobody has looked at."
      actions={<Button variant="primary" icon={Plus} onClick={() => go('studies', 'new')}>New study</Button>}>
      {error ? <Notice tone="fail" title="Could not load the studies." actions={<Button size="sm" onClick={reload}>Try again</Button>}>{error}</Notice>
        : !studies ? <Loading label="Loading studies…" />
        : !studies.length ? <>
          <Card><Empty icon={Microscope} title="No studies yet" action={<Button icon={Plus} onClick={() => go('studies', 'new')}>Write a protocol</Button>}>Start with a question you can answer by counting passes, such as whether a second demonstration helps on new starts.</Empty></Card>
          <div className="st-phases">{(['qualify', 'pilot', 'confirm', 'lock'] as const).map((phase, index) => <Card key={phase} title={<><span className="num muted">{index + 1}</span> {phase[0].toUpperCase() + phase.slice(1)}</>}><p className="soft">{PHASE_PURPOSE[phase]}</p></Card>)}</div>
        </>
        : <Card flush label="Studies">
          <Table label="Studies" rows={studies} rowKey={study => study.id} onOpen={study => go('studies', study.id)} columns={[
            { key: 'name', header: 'Study', sort: study => study.name.toLowerCase(), render: study => <div className="st-title"><a className="row-link" href={to('studies', study.id)}>{study.name}</a><p className="hint clamp-2">{study.question}</p><p className="hint">Registered {dateTime(study.created_at)}</p></div> },
            { key: 'status', header: 'State', sort: study => study.status, render: study => <Badge dot tone={STUDY_STATUS[study.status][0]}>{STUDY_STATUS[study.status][1]}</Badge> },
            { key: 'phases', header: 'Phases', render: study => <Progress study={study} /> },
            { key: 'result', header: 'Confirm result, 0 to 100%', width: 330, render: study => study.result ? <ul className="st-mini">{study.result.arms.map(arm => <li key={arm.name}><span className="truncate" title={arm.name}>{arm.name}</span><IntervalBar rate={arm.rate} ci={arm.ci95} who={whoIs(arm.adapter)} label={arm.name} /><span className="num">{arm.passes}/{arm.resolved}</span></li>)}</ul> : <span className="muted">{study.status === 'inconclusive' ? 'None, confirm did not finish' : 'Not run yet'}</span> },
            { key: 'decision', header: 'Decision', render: study => <div className="stack tight" style={{ gap: 4, alignItems: 'flex-start' }}>{study.result?.arms.filter(arm => arm.decision).map(arm => <Badge key={arm.name} tone={DECISIONS[arm.decision!][0]} title={arm.sentence}>{DECISIONS[arm.decision!][1]}</Badge>) ?? <span className="muted">—</span>}</div> },
          ]} />
        </Card>}
    </Page>
  );
}
