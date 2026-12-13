/** Requests and answers along this scene's line of revisions, with the build each one produced. */
import { useEffect, useRef, useState } from 'react';
import { ArrowRight, Box, Pencil, RotateCcw, Sparkles } from 'lucide-react';
import { Badge, Button, Loading, More, Notice, cx } from '../../ui';
import { SeedGrid } from '../../ui/charts';
import { dateTime, plural } from '../../ui/format';
import type { ReferenceImage } from '../../types';
import { activeScene, authorName, builderName, connectionName, familyOf, providerModel, requestName, sceneState, stepsOf, stoppedScene, EXAMPLES, type SceneRecord } from './scene';
import type { SceneStudio } from './useSceneStudio';

export function Conversation({ studio: s, onShowScene, onEditRequest }: { studio: SceneStudio; onShowScene: () => void; onEditRequest: () => void }) {
  const scroller = useRef<HTMLDivElement>(null);
  const atEnd = useRef(false);
  const turns = s.conversation.filter(turn => turn.status !== 'draft');
  const family = s.current ? familyOf(s.current, s.scenes) : [];
  const later = s.current ? family.filter(scene => scene.created_at > s.current!.created_at && !turns.some(turn => turn.id === scene.id)) : [];
  // A scene opens at its own request. While it is being built, follow the newest line unless the reader has scrolled up.
  useEffect(() => {
    const box = scroller.current, last = box && [...box.querySelectorAll<HTMLElement>('.bl-turn')].pop();
    if (box && last) box.scrollTop = last.offsetTop - box.offsetTop - 14;
    atEnd.current = !!box && box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  }, [s.current?.id, turns.length]);
  // Keep the end in view when the composer grows, for example when a photo is attached.
  useEffect(() => { const box = scroller.current; if (!box) return; const watch = new ResizeObserver(() => { if (atEnd.current) box.scrollTop = box.scrollHeight; }); watch.observe(box); return () => watch.disconnect(); }, []);
  useEffect(() => { const box = scroller.current; if (box && s.running && atEnd.current) box.scrollTop = box.scrollHeight; }, [s.running, s.conversation]);
  return (
    <div className="bl-talk" ref={scroller} tabIndex={0} role="region" aria-label="Conversation" onScroll={() => { const box = scroller.current!; atEnd.current = box.scrollHeight - box.scrollTop - box.clientHeight < 40; }}>
      {s.loading ? <Loading compact label="Loading your scenes…" />
        : turns.length ? <>
          {s.truncated && <p className="hint">Earlier revisions are not listed here. Find them under Scenes.</p>}
          {turns.map(turn => <Turn key={turn.id} turn={turn} studio={s} revision={family.findIndex(scene => scene.id === turn.id) + 1} onShowScene={onShowScene} onEditRequest={onEditRequest} />)}
          {later.length > 0 && <div className="bl-later"><p className="hint">{later.length === 1 ? 'One other revision was made later.' : `${later.length} other revisions were made later.`}</p>{later.slice(-3).map(scene => <BuildCard key={scene.id} scene={scene} revision={family.indexOf(scene) + 1} disabled={!!s.busy} onOpen={() => { void s.open(scene.id); onShowScene(); }} />)}</div>}
        </> : s.current ? <div className="bl-welcome"><h2>This draft has not been sent</h2><p>Its request is in the box below. Change it if you like, then send it to build the scene.</p></div>
        : <Welcome studio={s} onShowScene={onShowScene} />}
    </div>
  );
}

function Welcome({ studio: s, onShowScene }: { studio: SceneStudio; onShowScene: () => void }) {
  return (
    <div className="bl-welcome">
      <h2>Describe a robot and its task</h2>
      <p>{s.usesCode ? 'The model writes the scene as Python and MuJoCo MJCF with its own controller, runs it, and repairs it until its checks pass or its attempts run out.' : 'The model fills in the tabletop schema. The studio simulates it and checks it against your task.'}</p>
      <h3>Or start from an example</h3>
      <Examples studio={s} onRun={onShowScene} />
    </div>
  );
}

export function Examples({ studio: s, onRun }: { studio: SceneStudio; onRun?: () => void }) {
  return <>
    <ul className="bl-examples">{EXAMPLES.map(example => <li key={example.embodiment}><button type="button" disabled={s.blocked} onClick={async () => { if (await s.template(true, example.embodiment)) onRun?.(); }}><span className="grow"><strong>{example.name}</strong><small>{example.note}</small></span><ArrowRight size={14} /></button></li>)}</ul>
    <p className="hint" role="status">{s.busy === 'template' ? 'Simulating the example in MuJoCo…' : 'Examples are simulated on this machine. No model is called.'}</p>
  </>;
}

function Turn({ turn, studio: s, revision, onShowScene, onEditRequest }: { turn: SceneRecord; studio: SceneStudio; revision: number; onShowScene: () => void; onEditRequest: () => void }) {
  const working = activeScene(turn), stopped = stoppedScene(turn), open = turn.id === s.current?.id;
  const steps = stepsOf(turn.progress);
  const photos = turn.image_ids.map(id => s.references.find(photo => photo.id === id)).filter((photo): photo is ReferenceImage => !!photo);
  const last = steps[steps.length - 1];
  return (
    <article className="bl-turn">
      <div className="bl-ask">
        <header><strong>{requestName(turn)}</strong><time className="num" dateTime={turn.created_at}>{dateTime(turn.created_at)}</time></header>
        {photos.length > 0 && <div className="bl-photos">{photos.map(photo => <a key={photo.id} href={photo.url} target="_blank" rel="noreferrer" title={photo.name}><img src={photo.url} alt={photo.name} loading="lazy" /></a>)}</div>}
        <p>{turn.prompt}</p>
      </div>
      <div className="bl-answer">
        <header><Sparkles size={13} /><strong>{authorName(turn)}</strong>{!!turn.builds && turn.builds > 1 && <span className="muted">{turn.builds} build attempts</span>}</header>
        {working ? <p className="bl-live" role="status">{last?.message ?? 'Queued.'}{last?.seconds !== undefined && <span className="num muted"> {last.seconds} s</span>}</p>
          : stopped ? <Notice tone={turn.status === 'failed' ? 'fail' : 'warn'} title={turn.status === 'failed' ? 'The build failed.' : turn.status === 'cancelled' ? 'Stopped.' : 'Interrupted.'}>{turn.error ?? 'No reason was recorded.'}</Notice>
          : <LongText text={turn.summary ?? 'Simulated and recorded in MuJoCo.'} />}
        {stopped && open && <NextStep studio={s} scene={turn} onEditRequest={onEditRequest} />}
        {steps.length > 0 && <More key={String(working)} open={working} summary={working ? 'What it is doing' : plural(steps.length, 'step')}><ol className="bl-steps">{steps.map((step, index) => <li key={index}><span className="num">{index + 1}</span><span>{step.message}{step.seconds !== undefined && <span className="num muted"> {step.seconds} s</span>}</span></li>)}</ol></More>}
        {turn.status === 'ready' && <BuildCard scene={turn} revision={revision} current={open} disabled={!!s.busy} onOpen={() => { if (!open) void s.open(turn.id); onShowScene(); }} />}
      </div>
    </article>
  );
}

/** What to do after a build that did not finish. The request itself is always kept. */
function NextStep({ studio: s, scene, onEditRequest }: { studio: SceneStudio; scene: SceneRecord; onEditRequest: () => void }) {
  const provider = scene.provider ?? 'openai';
  const connection = s.author?.providers.find(item => item.id === provider);
  return (
    <div className="stack tight">
      <div className="row wrap">
        <Button size="sm" icon={RotateCcw} busy={s.busy === 'retry'} disabled={s.blocked || !connection?.configured} onClick={() => void s.retry()}>Try again</Button>
        <Button size="sm" icon={Pencil} disabled={s.blocked} onClick={onEditRequest}>Edit the request</Button>
      </div>
      <p className="hint">{connection && !connection.configured ? `${connectionName(provider)} is not connected. Edit the request to send it to another model.` : `Trying again sends the same request and photos to ${providerModel(s.author, provider)}. To use another model, edit the request and choose one.`}</p>
    </div>
  );
}

function BuildCard({ scene, revision, current, disabled, onOpen }: { scene: SceneRecord; revision: number; current?: boolean; disabled: boolean; onOpen: () => void }) {
  const state = sceneState(scene);
  const outcomes = scene.verification?.outcomes ?? [];
  return (
    <div className={cx('bl-build', current && 'current')}>
      <button type="button" disabled={disabled} aria-current={current ? 'true' : undefined} onClick={onOpen}>
        <Box size={16} /><span className="grow"><strong className="truncate">{scene.name}</strong><small>Revision {revision || 1}, {builderName(scene)}</small></span>{!current && <ArrowRight size={14} />}
      </button>
      <div className="row between"><Badge tone={state.tone} dot>{state.label}</Badge>{outcomes.length > 0 && <span className="row small muted"><span className="num">{outcomes.filter(outcome => outcome.status === 'pass').length}/{outcomes.length}</span><SeedGrid size="sm" label="Checks" cells={outcomes.map(outcome => ({ key: outcome.id, status: outcome.status, title: `${outcome.id.replaceAll('_', ' ')}: ${outcome.status}` }))} /></span>}</div>
    </div>
  );
}

function LongText({ text }: { text: string }) {
  const [all, setAll] = useState(false);
  const long = text.length > 300;
  return <><p className={cx('bl-text', long && !all && 'short')}>{text}</p>{long && <Button variant="link" size="sm" aria-expanded={all} onClick={() => setAll(!all)}>{all ? 'Show less' : 'Show all'}</Button>}</>;
}
