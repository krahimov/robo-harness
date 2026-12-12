/** Adapters: what the studio is connected to, what each connection accepts, and how to add one. */
import { Fragment, useState, type ReactNode } from 'react';
import { ArrowRight, Check, Copy, Minus, RefreshCw } from 'lucide-react';
import { Badge, Button, Card, Hash, IconButton, KeyValues, Notice, Stat, Stats, cx, useToast } from '../../ui';
import { adapterName, dateTime, humanize, plural } from '../../ui/format';
import { useLoad } from '../../studio/records';
import { useRecords, useStudio } from '../../studio/store';
import { Page } from '../../shell/Page';
import { go, to } from '../../shell/router';
import { factsOf, guideOf, paradigmOf, reportedRows, supervisorOf, type Adapter, type Setting } from './adapters';
import './adapters.css';

type JudgeStatus = { providers: { id: string; name: string; configured: boolean; message: string }[] };

function CopyText({ text, label }: { text: string; label: string }) {
  const [done, setDone] = useState(false);
  return <IconButton size="sm" icon={done ? Check : Copy} label={done ? 'Copied' : label} onClick={() => void navigator.clipboard?.writeText(text).then(() => { setDone(true); setTimeout(() => setDone(false), 1400); }, () => {})} />;
}
const Settings = ({ items }: { items: Setting[] }) => <ul className="ad-env">{items.map(item => <li key={item.name}><code>{item.name}</code><CopyText text={item.name} label={`Copy ${item.name}`} /><span>{item.note}</span></li>)}</ul>;
const Command = ({ children }: { children: string }) => <div className="ad-command"><code>{children.split(/(?<=[/=])/).map((part, index) => <Fragment key={index}>{part}<wbr /></Fragment>)}</code><CopyText text={children} label="Copy the command" /></div>;

function Facts({ adapter }: { adapter: Adapter }) {
  const facts = factsOf(adapter);
  if (!facts.length) return null;
  return <dl className="ad-facts">{facts.map(fact => <div key={fact.label} className={fact.state}><dt>{fact.state === 'yes' ? <Check size={13} aria-hidden /> : fact.state === 'no' ? <Minus size={13} aria-hidden /> : <i aria-hidden />}{fact.label}</dt><dd>{fact.value}</dd></div>)}</dl>;
}

function Usage({ adapter }: { adapter: Adapter }) {
  const { experiments } = useRecords();
  const { change } = useStudio();
  const mine = experiments.filter(run => run.adapter === adapter.id);
  const last = mine.map(run => run.created_at).sort().at(-1);
  return (
    <p className="ad-usage">
      <span>{mine.length ? <>Used in <span className="num">{mine.length}</span> {mine.length === 1 ? 'experiment' : 'experiments'}, last <span className="num">{dateTime(last)}</span></> : 'Not used in an experiment yet'}</span>
      {adapter.ready && <Button variant="link" size="sm" title="Choose this model for the next run and open the workspace" onClick={() => { change({ adapter: adapter.id }); go('workspace'); }}>Use in the workspace<ArrowRight size={13} /></Button>}
    </p>
  );
}

function Connection({ adapter, judges }: { adapter: Adapter; judges?: JudgeStatus }) {
  const guide = guideOf(adapter), rows = adapter.ready ? reportedRows(adapter) : [], supervisor = supervisorOf(adapter);
  return (
    <div className="ad-connection">
      {adapter.type === 'judge' && judges ? <ul className="ad-providers">{judges.providers.map(item => <li key={item.id} className={cx(item.configured && 'on')}><i aria-hidden /><div><strong>{item.name}</strong> <span className="small muted">{item.configured ? 'connected' : 'not connected'}</span><p>{item.message}</p></div></li>)}</ul>
        : adapter.ready ? guide.ready && <p className="soft">{guide.ready}</p>
          : <><h4>How to connect</h4><p className="soft">{guide.steps ?? adapter.setup ?? 'The backend gave no setup instruction.'}</p></>}
      {!!guide.env && (!adapter.ready || adapter.type === 'judge') && <Settings items={guide.env} />}
      {rows.length > 0 && <KeyValues items={rows.map(([label, value, hash]) => [label, hash ? <Hash value={value} /> : value] as [ReactNode, ReactNode])} />}
      {supervisor && <p className="hint">Supervisor watches for {supervisor.detectors.map(item => humanize(item).toLowerCase().replace('clip spike', 'clipping spike')).join(', ')} and steps in at most {supervisor.max_interventions} times per episode.</p>}
    </div>
  );
}

function Row({ adapter, judges }: { adapter: Adapter; judges?: JudgeStatus }) {
  const guide = guideOf(adapter), limits = [...(guide.limits ?? []), ...(adapter.limitations ?? [])], paradigm = paradigmOf(adapter);
  const { judges: versions } = useRecords();
  return (
    <li className="ad-row" id={adapter.id}>
      <div className="ad-what">
        <div className="row wrap"><h3>{adapter.id === 'replay' ? adapterName(adapter.id) : adapter.name}</h3><Badge tone={adapter.ready ? 'pass' : 'neutral'} dot>{adapter.ready ? (adapter.id === 'http' ? 'Address set' : 'Connected') : 'Not connected'}</Badge>{paradigm && <Badge tone="accent">{paradigm}</Badge>}</div>
        <p className="soft">{adapter.description}</p>
        {limits.length > 0 && <ul className="ad-limits">{limits.map(limit => <li key={limit}>{limit}</li>)}</ul>}
        {adapter.type === 'model' && <Usage adapter={adapter} />}
        {adapter.type === 'judge' && <p className="ad-usage"><span>{plural(versions.filter(judge => judge.kind === 'vlm').length, 'model judge')} saved</span><a href={to('judges')}>Judges</a></p>}
      </div>
      {adapter.type === 'model' && <Facts adapter={adapter} />}
      <Connection adapter={adapter} judges={judges} />
    </li>
  );
}

const GROUPS: { type: string; title: string; sub: string }[] = [
  { type: 'model', title: 'Robot models', sub: 'They choose the actions in an experiment' },
  { type: 'simulator', title: 'Simulators', sub: 'They run the physics and record the evidence' },
  { type: 'judge', title: 'Judges', sub: 'They read the recording after an episode' },
];

function OwnModel() {
  return (
    <Card title="Bring your own model" sub="One protocol for vision-language-action models, chunked policies (LeRobot, OpenPI, GR00T) and in-context models">
      <ol className="ad-steps">
        <li><strong>Start a server</strong><p>It answers <code>GET /capabilities</code> and says which cameras, actions and context it takes. This template runs as it is.</p><Command>cd backend && uv run python ../integrations/policy_v2/bridge_example.py --port 8792</Command></li>
        <li><strong>Give the studio its address</strong><p>Set it in the environment of the backend, then restart. The studio reads it only when it starts.</p><Command>STUDIO_POLICY_V2_ENDPOINT=http://127.0.0.1:8792 python3 scripts/dev.py</Command></li>
        <li><strong>Check again</strong><p>Policy v2 turns to connected and lists what the server reported.</p></li>
      </ol>
      <p className="hint">Credentials stay on the server. The studio never shows them. The full contract is in <code>docs/adapter-protocol.md</code>.</p>
    </Card>
  );
}

function Paradigms() {
  return (
    <Card title="Keep two kinds of model apart">
      <dl className="ad-kinds">
        <div><dt>Fixed weights, in context</dt><dd>The demonstrations go into the prompt. Nothing is trained, so a better score comes from the context. The server reports <code>fixed_weights: true</code>.</dd></div>
        <div><dt>Fine-tuned</dt><dd>Training changed the weights. Export demonstrations as a LeRobot ZIP, train outside the studio and serve the result. The server reports <code>paradigm: fine-tuned</code>, and every run keeps that label.</dd></div>
      </dl>
      <p className="ad-links"><a href={to('demonstrations')}>Export demonstrations</a><a href={to('checkpoints')}>Students trained here</a></p>
    </Card>
  );
}

export default function AdaptersScreen() {
  const { adapters } = useRecords();
  const { refresh, perform, busy } = useStudio();
  const toast = useToast();
  const { value: judges, error: judgesError, reload } = useLoad<JudgeStatus>('/judge-lab/status');
  const on = (list: Adapter[]) => list.filter(item => item.ready).length;
  const known = new Set(GROUPS.map(group => group.type));
  const groups = [...GROUPS, ...[...new Set(adapters.map(item => item.type))].filter(type => !known.has(type)).map(type => ({ type, title: humanize(type), sub: '' }))]
    .map(group => ({ ...group, items: (adapters as Adapter[]).filter(item => item.type === group.type) })).filter(group => group.items.length);
  const check = () => void perform(async () => {
    const next = await refresh(); reload();
    const ready = next.adapters.filter(item => item.ready).length;
    toast(`${ready} of ${next.adapters.length} adapters are connected.`);
  });
  return (
    <Page screen="adapters" sub="Choosing actions, running physics and judging the result are separate connections." actions={<Button icon={RefreshCw} busy={busy} onClick={check} title="Ask every adapter for its status now">Check again</Button>}>
      <Stats label="Connections">{groups.map(group => <Stat key={group.type} label={group.title} value={on(group.items)} unit={`of ${group.items.length} connected`} sub={group.sub} />)}</Stats>
      {judgesError && <Notice tone="warn" title="The judge connections could not be read.">{judgesError}</Notice>}
      <div className="ad-layout">
        <div className="stack">{groups.map(group => <Card key={group.type} title={group.title} tools={<span className="small muted"><span className="num">{on(group.items)}</span> of <span className="num">{group.items.length}</span> connected</span>} flush><ul>{[...group.items].sort((a, b) => Number(b.ready) - Number(a.ready)).map(adapter => <Row key={adapter.id} adapter={adapter} judges={judges} />)}</ul></Card>)}</div>
        <aside className="stack" aria-label="Connecting a model"><OwnModel /><Paradigms /></aside>
      </div>
    </Page>
  );
}
