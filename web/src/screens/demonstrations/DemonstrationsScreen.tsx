/** Demonstrations: recorded episodes a run can be given as context, and what they were used for. */
import { useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { ArrowRight, ChevronDown, Download, FileJson, Layers3, Package, Plus, Upload } from 'lucide-react';
import { Button, Card, Checkbox, Empty, Popover, SearchInput, useToast } from '../../ui';
import { Meter, Sparkline } from '../../ui/charts';
import { embodimentName, plural } from '../../ui/format';
import { download } from '../../studio/records';
import { MAX_CONTEXT, useContextDemos, useRecords, useStudio } from '../../studio/store';
import { AuthorDemoDialog } from '../../dialogs/AuthorDemoDialog';
import { Page } from '../../shell/Page';
import { go, to, useRoute } from '../../shell/router';
import { DemoDetail, NoDemo } from './DemoDetail';
import { importDemo, importSkillPack, profileOf, sourceName, type DemoRecord } from './library';
import './demonstrations.css';

const compact = matchMedia('(max-width: 860px)');
const useCompact = () => useSyncExternalStore(notify => { compact.addEventListener('change', notify); return () => compact.removeEventListener('change', notify); }, () => compact.matches);
/** The export endpoint takes this many demonstrations in one bundle. */
const MAX_EXPORT = 64;

function DemoList({ demos, openId }: { demos: DemoRecord[]; openId?: string }) {
  const { setup, change } = useStudio();
  const [text, setText] = useState('');
  const words = text.toLowerCase().trim();
  const shown = demos.filter(demo => !words || `${demo.name} ${sourceName(demo.source)} ${embodimentName(demo.embodiment)} ${demo.task?.name ?? ''} seed ${demo.scene.seed}`.toLowerCase().includes(words));
  return (
    <Card title="Library" tools={<span className="num muted">{words ? `${shown.length} of ${demos.length}` : demos.length}</span>} flush className="dm-library">
      {demos.length > 4 && <div className="dm-search"><SearchInput value={text} onChange={setText} placeholder="Name, source or seed" label="Search demonstrations" /></div>}
      {!shown.length && <Empty compact title="No demonstration matches" action={<Button size="sm" onClick={() => setText('')}>Clear the search</Button>} />}
      <ul className="dm-list">{shown.map(demo => {
        const on = setup.demoIds.includes(demo.id), profile = profileOf(demo);
        return (
          <li key={demo.id} aria-current={demo.id === openId || undefined}>
            <a href={to('demonstrations', demo.id)} aria-current={demo.id === openId ? 'page' : undefined}>
              <strong>{demo.name}</strong>
              <span className="small muted">{sourceName(demo.source)}, {embodimentName(demo.embodiment)}</span>
              {profile && <Sparkline values={profile} height={24} who="neutral" label="Gripper speed over the recording, relative to its own peak" />}
            </a>
            <div className="row between small"><Checkbox checked={on} disabled={!on && setup.demoIds.length >= MAX_CONTEXT} onChange={next => change({ demoIds: next ? [...setup.demoIds, demo.id] : setup.demoIds.filter(id => id !== demo.id) })}>In context<span className="sr-only">: {demo.name}</span></Checkbox><span className="num muted">{demo.frames} frames · {demo.duration.toFixed(1)} s</span></div>
          </li>);
      })}</ul>
    </Card>
  );
}

function ContextCard() {
  const chosen = useContextDemos();
  const { change } = useStudio();
  return (
    <Card title="Context of the next run" tools={<span className="num muted">{chosen.length} of {MAX_CONTEXT}</span>}>
      <div className="stack" style={{ gap: 11 }}>
        <Meter label="Demonstrations in context" value={chosen.length} max={MAX_CONTEXT} who="run" />
        {chosen.length ? <ol className="dm-context">{chosen.map((demo, index) => <li key={demo.id} className="row small"><span className="num muted">{index + 1}</span><a className="truncate grow" href={to('demonstrations', demo.id)}>{demo.name}</a><span className="num muted">{demo.duration.toFixed(1)} s</span></li>)}</ol> : <p className="hint">Nothing is selected. A model would get no examples, and trajectory replay cannot run.</p>}
        <p className="hint">A run gives these to the model in this order. The model’s weights do not change. Reorder them in the workspace.</p>
        <div className="row wrap"><a className="btn sm" href={to('workspace')}>Open workspace<ArrowRight size={13} /></a>{chosen.length > 1 && <Button size="sm" variant="ghost" onClick={() => change({ demoIds: [] })}>Clear</Button>}</div>
      </div>
    </Card>
  );
}

export default function DemonstrationsScreen() {
  const { parts: [id] } = useRoute();
  const demos = useRecords().demos as DemoRecord[];
  const { setup, busy, perform, refresh } = useStudio();
  const toast = useToast();
  const narrow = useCompact();
  const [authoring, setAuthoring] = useState(false);
  const json = useRef<HTMLInputElement>(null), pack = useRef<HTMLInputElement>(null);
  const open = id ? demos.find(demo => demo.id === id) : narrow ? undefined : demos[0];
  const inContext = useMemo(() => setup.demoIds.filter(item => demos.some(demo => demo.id === item)), [setup.demoIds, demos]);

  const exportZip = (ids: string[]) => perform(async () => { await download('/datasets/export', { name: 'demonstration-dataset', demo_ids: ids }, 'demonstration-dataset.zip'); toast(`Exported ${plural(ids.length, 'demonstration')} as a LeRobot-compatible bundle.`); });
  const take = (input: HTMLInputElement, read: (file: File) => Promise<string | undefined>, done: string) => {
    const file = input.files?.[0];
    input.value = ''; // the same file can be chosen again after an error
    if (file) void perform(async () => { const added = await read(file); await refresh(); if (added) go('demonstrations', added); toast(done); });
  };
  const choices = [
    { label: 'In context', ids: inContext, why: 'Nothing is in the context' },
    ...(open ? [{ label: 'Only the open one', ids: [open.id], why: '' }] : []),
    { label: 'Whole library', ids: demos.map(demo => demo.id), why: 'The library is empty' },
  ];

  return (
    <Page screen="demonstrations" actions={<>
      <Popover label="Export a dataset" align={narrow ? 'left' : 'right'} trigger={props => <Button icon={Download} disabled={busy || !demos.length} {...props}>Export LeRobot ZIP<ChevronDown size={13} /></Button>}>
        {close => <div className="dm-menu">
          {choices.map(choice => { const many = choice.ids.length > MAX_EXPORT; return <button type="button" key={choice.label} disabled={!choice.ids.length || many} title={!choice.ids.length ? choice.why : undefined} onClick={() => { close(); void exportZip(choice.ids); }}><span>{choice.label}</span><span className="num muted">{many ? `${choice.ids.length}, limit ${MAX_EXPORT}` : choice.ids.length}</span></button>; })}
          <p>Recorded states and actions for training outside the studio. A model trained on them is fine-tuned; do not report it as in-context learning.</p>
        </div>}
      </Popover>
      <Popover label="Import" align={narrow ? 'left' : 'right'} trigger={props => <Button icon={Upload} busy={busy} {...props}>Import<ChevronDown size={13} /></Button>}>
        {close => <div className="dm-menu">
          <button type="button" onClick={() => { close(); pack.current?.click(); }}><Package size={14} /><span>Skill Pack</span><span className="muted">ZIP, up to 32 MB</span></button>
          <button type="button" onClick={() => { close(); json.current?.click(); }}><FileJson size={14} /><span>Demonstration</span><span className="muted">JSON, up to 5 MB</span></button>
          <p>Actions are replayed here in MuJoCo, and that replay is what gets saved. A Skill Pack also adds its task and judge.</p>
        </div>}
      </Popover>
      <Button variant="primary" icon={Plus} onClick={() => setAuthoring(true)}>Author demonstration</Button>
    </>}>
      <input ref={pack} type="file" accept=".zip,application/zip" hidden aria-label="Skill Pack file" onChange={event => take(event.currentTarget, importSkillPack, 'Imported the Skill Pack: its task, its judge and the replayed demonstrations.')} />
      <input ref={json} type="file" accept=".json,application/json" hidden aria-label="Demonstration file" onChange={event => take(event.currentTarget, importDemo, 'Imported the demonstration and replayed it in MuJoCo.')} />
      {!demos.length ? <Empty icon={Layers3} title="No demonstrations yet" action={<Button icon={Plus} onClick={() => setAuthoring(true)}>Author one</Button>}>Record the scripted task or your own keyframes, or import a file. A run can then be given the recording as context.</Empty>
        : <div className="dm-split">
          {!(narrow && id) && <div className="dm-side"><DemoList demos={demos} openId={open?.id} /><ContextCard /></div>}
          {(!narrow || id) && <div className="dm-pane">{open ? <DemoDetail key={open.id} demo={open} onBack={narrow ? () => go('demonstrations') : undefined} /> : <NoDemo count={demos.length} />}</div>}
        </div>}
      {authoring && <AuthorDemoDialog onClose={() => setAuthoring(false)} onSaved={() => { setAuthoring(false); toast('Demonstration recorded and saved.'); go('workspace'); }} />}
    </Page>
  );
}
