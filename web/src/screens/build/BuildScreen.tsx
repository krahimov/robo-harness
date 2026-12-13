/** Author a robot scene in conversation, watch its recording, and inspect what was measured on it. */
import { useEffect, useMemo, useRef, useState } from 'react';
import { Download, Layers3, Plus, Upload } from 'lucide-react';
import { Badge, Button, Segmented, Tabs } from '../../ui';
import { Page } from '../../shell/Page';
import type { ViewId } from '../../workbench/engine';
import { useWorkbench } from '../../workbench/model';
import { CameraCard, GripperCard, JointsCard, ObjectsCard, TimingCard } from '../../workbench/Readouts';
import { Signals } from '../../workbench/Signals';
import { Stage } from '../../workbench/Stage';
import { Transport } from '../../workbench/Transport';
import { ChecksPanel } from './ChecksPanel';
import { Composer, PHOTO_TYPES } from './Composer';
import { Conversation } from './Conversation';
import { ObjectsPanel } from './ObjectsPanel';
import { PhotoCamera } from './PhotoCamera';
import { RecordDialog } from './RecordDialog';
import { checkLabel, familyOf, isGeneralEmbodiment, sceneState } from './scene';
import { SceneSwitcher } from './SceneSwitcher';
import { SettingsPanel } from './SettingsPanel';
import { SourcePane, sourceKind } from './SourcePane';
import { StageCover } from './StageCover';
import { useSceneStudio } from './useSceneStudio';
import './build.css';

type Mode = 'recording' | 'edit' | 'source';
type Side = 'checks' | 'values' | 'objects' | 'settings';

export default function BuildScreen() {
  const s = useSceneStudio();
  const [source, setSource] = useState(false);
  /** Unsaved changes to the open scene's program. Kept here, so looking at the recording does not drop them. */
  const [draft, setDraft] = useState<{ sceneId: string; text: string }>();
  const [side, setSide] = useState<Side>('checks');
  /** On a narrow window the conversation and the scene take turns. */
  const [pane, setPane] = useState<'talk' | 'scene'>('talk');
  const [recording, setRecording] = useState(false);
  const [camera, setCamera] = useState(false);
  const [view, setView] = useState<ViewId>('free');
  const [inset, setInset] = useState<HTMLCanvasElement | null>(null);
  // The engine draws the robot camera through a corner of the main canvas, so this one has to fit inside it at any width.
  const [eye, setEye] = useState('robot_view');
  const [body, setBody] = useState<string | null>(null);
  const request = useRef<HTMLTextAreaElement>(null), photoFile = useRef<HTMLInputElement>(null), packageFile = useRef<HTMLInputElement>(null);

  const model = useWorkbench({ artifact: s.artifact, artifactId: s.current?.artifact_id, outcomes: s.current?.verification?.outcomes });
  const checks = useMemo(() => model.checks.map(check => ({ ...check, label: checkLabel(check.id, check.label) })), [model.checks]);
  const wb = { ...model, checks };
  const { playback } = wb;
  const editing = s.editing && !!s.ready && s.objects.length > 0;
  const mode: Mode = source ? 'source' : editing ? 'edit' : 'recording';
  const shown = wb.cameras.includes(eye) ? eye : wb.cameras[0] ?? null;

  // A recording that was just opened plays once, unless the reader asked for less motion.
  useEffect(() => { if (s.artifact && s.artifact.frames.length > 1 && !s.editing && !matchMedia('(prefers-reduced-motion: reduce)').matches) playback.toggle(); }, [s.artifact]); // eslint-disable-line react-hooks/exhaustive-deps
  // Objects are edited on the first frame. Moving through the recording leaves the editor.
  useEffect(() => { if (editing && (playback.index > 0 || playback.playing)) s.setEditing(false); }, [editing, playback.index, playback.playing]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (!s.loading && !s.current) setSide('settings'); else if (s.running && s.current?.source !== 'manual') setSide('checks'); }, [s.loading, s.current?.id, s.running]); // eslint-disable-line react-hooks/exhaustive-deps

  const startEditing = () => { setSource(false); playback.seek(0); s.setEditing(true); setSide('objects'); setPane('scene'); };
  const choose = (next: Mode) => { setPane('scene'); if (next === 'edit') startEditing(); else { setSource(next === 'source'); if (next === 'recording') s.setEditing(false); } };
  const write = () => { setPane('talk'); requestAnimationFrame(() => { const box = request.current; if (box) { box.focus(); box.setSelectionRange(box.value.length, box.value.length); } }); };
  const editRequest = () => { if (s.current && !s.prompt.trim()) s.setPrompt(s.current.prompt); write(); };
  const takePhoto = () => { if (typeof navigator.mediaDevices?.getUserMedia === 'function') setCamera(true); else photoFile.current?.click(); };
  const showScene = () => { setPane('scene'); setSource(false); };

  const scene = s.current;
  const state = scene && sceneState(scene);
  const family = scene ? familyOf(scene, s.scenes) : [];
  const revision = scene ? family.findIndex(item => item.id === scene.id) + 1 : 0;
  const kind = sourceKind(s);
  const exported = scene?.spec?.code ? 'The scene program, as a Python file' : scene && !isGeneralEmbodiment(scene.embodiment) ? 'A scene package with its task and photos. It can be imported again' : undefined;
  return (
    <Page screen="build" fill title={scene?.name ?? (s.loading ? undefined : 'New scene')}
      badge={scene && <><Badge tone={state!.tone} dot>{state!.label}</Badge>{revision > 0 && <Badge outline title="Revisions made from the same first scene, by time">Revision {revision} of {family.length}</Badge>}</>}
      views={<Segmented label="What the middle shows" value={mode} onChange={choose} items={[
        { id: 'recording', label: 'Recording' },
        { id: 'edit', label: 'Edit objects', disabled: !s.ready || s.blocked || !s.objects.length, title: s.ready && !s.objects.length ? 'This scene has no objects that can be edited directly' : undefined },
        { id: 'source', label: kind === 'code' ? 'Code' : 'Specification' },
      ]} />}
      actions={<>
        <Button icon={Download} busy={s.busy === 'export'} disabled={!s.ready || s.blocked || !exported} title={!s.ready ? 'Build the scene before exporting it' : exported ?? 'Only tabletop and code scenes can be exported'} onClick={() => void s.exportScene()}>Export</Button>
        <Button variant="primary" icon={Layers3} disabled={!s.ready || s.blocked} title={s.ready ? undefined : 'Needs a recording'} onClick={() => setRecording(true)}>Save as demonstration</Button>
      </>}>
      <div className={'bl on-' + pane}>
        <div className="bl-panes"><Segmented block label="Pane" value={pane} onChange={setPane} items={[{ id: 'talk', label: 'Conversation' }, { id: 'scene', label: 'Scene' }]} /></div>
        <section className="bl-left" aria-label="Scene author">
          <div className="bl-bar"><SceneSwitcher scenes={s.scenes} currentId={scene?.id} disabled={s.loading || !!s.busy} onOpen={id => { if (id !== scene?.id) void s.open(id); }} />
            <span className="bl-start">
              <Button size="sm" variant="ghost" icon={Upload} busy={s.busy === 'import'} disabled={s.loading || !!s.busy} title="Open a scene package (.zip)" onClick={() => packageFile.current?.click()}>Import</Button>
              <Button size="sm" icon={Plus} disabled={s.loading || !!s.busy} onClick={() => { s.newScene(); setSource(false); write(); }}>New scene</Button>
            </span>
          </div>
          <Conversation studio={s} onShowScene={showScene} onEditRequest={editRequest} />
          <Composer studio={s} input={request} onCamera={takePhoto} onSettings={() => { setSide('settings'); setPane('scene'); }} />
        </section>
        <section className="bl-main" aria-label={mode === 'source' ? 'Scene source' : 'Scene recording'}>
          {source && <SourcePane studio={s} draft={draft && draft.sceneId === scene?.id ? draft.text : undefined} onDraft={text => setDraft(text === undefined || !scene ? undefined : { sceneId: scene.id, text })} onRan={() => setSource(false)} />}
          {/* The picture stays mounted behind the source, so it keeps its camera and its WebGL context. */}
          <div className="bl-picture" hidden={source}>
            <Stage wb={wb} sceneKey={scene?.root_id ?? scene?.id} objects={s.objects} selectedObjectId={s.selectedId} onSelectObject={s.setSelectedId} onMoveObject={(id, position) => void s.editObject(id, { position })} editing={editing} disabled={s.blocked} focusBody={body} view={view} onView={setView} inset={{ canvas: side === 'values' && !editing ? inset : null, camera: shown }}><StageCover studio={s} onEditRequest={editRequest} /></Stage>
            {s.artifact && <><Transport wb={wb} name={scene?.name} /><div className="bl-signals"><Signals wb={wb} height={104} /></div></>}
          </div>
        </section>
        <aside className="bl-side" aria-label="Scene details">
          <Tabs label="Scene details" value={side} onChange={setSide} items={[{ id: 'checks', label: 'Checks', count: scene?.verification?.outcomes.length }, { id: 'values', label: 'Read-outs' }, { id: 'objects', label: 'Objects' }, { id: 'settings', label: 'Settings' }]} />
          <div className={'bl-tab ' + side} role="tabpanel" aria-label={side}>
            {side === 'checks' && <ChecksPanel studio={s} wb={wb} onCode={() => choose('source')} />}
            {side === 'values' && <>
              {!editing && <CameraCard wb={wb} setCanvas={setInset} camera={shown} onCamera={setEye} view={view} onView={setView} />}
              <GripperCard wb={wb} /><ObjectsCard wb={wb} /><JointsCard wb={wb} onFocus={setBody} /><TimingCard wb={wb} />
              {!s.artifact && <p className="hint bl-pad">Values at the playhead appear here once the scene has a recording.</p>}
            </>}
            {side === 'objects' && <ObjectsPanel studio={s} onEdit={startEditing} onAsk={write} onCode={() => choose('source')} />}
            {side === 'settings' && <SettingsPanel studio={s} onCamera={takePhoto} onBuilt={showScene} />}
          </div>
        </aside>
        <input ref={photoFile} type="file" hidden accept={PHOTO_TYPES} capture="environment" onChange={event => { void s.upload(Array.from(event.target.files ?? [])); event.target.value = ''; }} />
        <input ref={packageFile} type="file" hidden accept=".zip" onChange={event => { const file = event.target.files?.[0]; if (file) void s.importPackage(file); event.target.value = ''; }} />
        {camera && <PhotoCamera onClose={() => setCamera(false)} onCapture={file => { setCamera(false); void s.upload([file]); }} onFallback={() => { setCamera(false); photoFile.current?.click(); }} />}
        {recording && scene && <RecordDialog scene={scene} seconds={playback.end} onClose={() => setRecording(false)} />}
      </div>
    </Page>
  );
}
