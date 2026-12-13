/** The 3D picture with its view switcher, layers, callouts and editing hints. */
import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react';
import { Box, ChevronDown, Layers, LockKeyhole, Maximize2, Minus, Move, Plus, RotateCcw, Video } from 'lucide-react';
import { Checkbox, IconButton, Loading, Popover, cx } from '../ui';
import { embodimentName, fixed } from '../ui/format';
import { createEngine, type EditableSceneObject, type Engine, type EngineConfig, type Overlays, type Path, type Preset, type ViewId } from './engine';
import { cameraName, hasGripper, mm, type Workbench } from './model';
import './workbench.css';

export type { EditableSceneObject } from './engine';
type LayerId = 'labels' | 'objectPath' | 'gripperPath' | 'commanded' | 'zones' | 'cameras' | 'grid' | 'axes' | 'mechanism' | 'object' | 'static';
const DEFAULTS: Record<LayerId, boolean> = { labels: true, objectPath: false, gripperPath: true, commanded: false, zones: true, cameras: false, grid: true, axes: false, mechanism: true, object: true, static: true };
const STORE = 'studio.layers';
const readLayers = (): Record<LayerId, boolean> => { try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(STORE) ?? '{}') }; } catch { return DEFAULTS; } };

export type StageProps = {
  wb: Workbench;
  sceneKey?: string;
  className?: string;
  /** Outline the geoms of this body, for example while a joint row is under the pointer. */
  focusBody?: string | null;
  objects?: EditableSceneObject[]; selectedObjectId?: string | null; onSelectObject?: (id: string | null) => void; onMoveObject?: (id: string, position: number[]) => void; editing?: boolean; disabled?: boolean;
  /** The canvas that shows a scene camera next to the main picture, with the camera's name. */
  inset?: { canvas: HTMLCanvasElement | null; camera: string | null };
  view?: ViewId; onView?: (view: ViewId) => void;
  /** The recording is on its way; say so instead of saying that there is none. */
  loading?: boolean;
  children?: ReactNode;
};
const NO_OBJECTS: EditableSceneObject[] = [];

export function Stage({ wb, sceneKey, className, focusBody, objects = NO_OBJECTS, selectedObjectId = null, onSelectObject, onMoveObject, editing = false, disabled = false, inset, view: wanted, onView, loading, children }: StageProps) {
  const root = useRef<HTMLDivElement>(null), host = useRef<HTMLDivElement>(null), labels = useRef<HTMLDivElement>(null), engine = useRef<Engine | null>(null);
  const [failure, setFailure] = useState('');
  const [dragging, setDragging] = useState(false);
  const [layers, setLayers] = useState(readLayers);
  const [ownView, setOwnView] = useState<ViewId>('free');
  const [picked, setPicked] = useState<string | null>(null);
  const hintId = useId();
  const { frame, layout, playback, cameras } = wb;
  const requested = wanted ?? ownView;
  const view: ViewId = !editing && requested !== 'free' && cameras.includes(requested.slice(7)) ? requested : 'free';
  const setView = (next: ViewId) => { setOwnView(next); onView?.(next); };
  const pickedBody = layout?.available && picked ? layout.geoms[picked]?.body ?? null : null;

  const config = useRef<EngineConfig>({ objects, selectedObjectId, editing, disabled });
  config.current = { objects, selectedObjectId, editing, disabled, meshLibrary: wb.artifact?.mesh_library, sceneKey: sceneKey ?? wb.artifactId, onSelectObject, onMoveObject, onPick: setPicked, onDragging: setDragging };

  const geoms = layout?.available ? layout.geoms : null;
  const roles = useMemo(() => { const groups: Record<'mechanism' | 'object' | 'static', string[]> = { mechanism: [], object: [], static: [] }; for (const [name, geom] of Object.entries(geoms ?? {})) groups[geom.role].push(name); return groups; }, [geoms]);
  const hidden = useMemo(() => new Set((['mechanism', 'object', 'static'] as const).flatMap(role => (editing || layers[role] ? [] : roles[role]))), [roles, editing, layers.mechanism, layers.object, layers.static]);
  const movable = useMemo(() => new Set(roles.object.length ? roles.object : frame?.geoms.filter(geom => geom.name === 'block' || geom.name.startsWith('object_')).map(geom => geom.name) ?? []), [roles, sceneKey, wb.artifactId, !frame]); // eslint-disable-line react-hooks/exhaustive-deps
  const paths = useMemo<Path[]>(() => editing ? [] : [
    ...(layers.objectPath ? wb.objects.map(track => ({ id: 'object-' + track.id, points: track.points, color: track.color })) : []),
    ...(layers.gripperPath && wb.gripper ? [{ id: 'gripper', points: wb.gripper.path, color: '#e8ece7' }] : []),
    ...(layers.commanded && wb.gripper ? [{ id: 'commanded', points: wb.gripper.commanded, color: '#e5b869', dashed: true }] : []),
  ], [editing, layers.objectPath, layers.gripperPath, layers.commanded, wb.objects, wb.gripper]);
  const zones = useMemo(() => layers.zones ? wb.zones.map(zone => ({ id: zone.id, bounds: zone.bounds, color: '#86caa1' })) : [], [layers.zones, wb.zones]);
  const focus = useMemo(() => { const body = focusBody ?? pickedBody; return body && geoms ? Object.keys(geoms).filter(name => geoms[name].body === body) : []; }, [focusBody, pickedBody, geoms]);

  const overlays = useMemo<Overlays>(() => {
    const callouts: Overlays['callouts'] = [];
    if (frame && !editing) {
      for (const track of wb.objects) { const state = frame.objects?.[track.id]; if (state) callouts.push({ id: 'object-' + track.id, title: track.label, detail: `${state.speed.toFixed(2)} m/s`, position: state.position, tone: track.color }); }
      if (hasGripper(frame)) { const held = wb.objects.find(track => frame.objects?.[track.id]?.attached); callouts.push({ id: 'gripper', title: 'Gripper', detail: held ? `holding ${held.label.toLowerCase()}` : frame.closed ? 'closed' : 'open', position: frame.ee, tone: '#e8ece7' }); }
      if (layers.cameras && view === 'free') for (const [name, eye] of Object.entries(frame.cameras ?? {})) callouts.push({ id: 'camera-' + name, title: cameraName(name), detail: `${eye.fovy.toFixed(0)}°`, position: eye.position, tone: '#e5b869' });
      if (zones.length) for (const zone of wb.zones) callouts.push({ id: 'zone-' + zone.id, title: zone.label, position: [(zone.bounds[0] + zone.bounds[1]) / 2, (zone.bounds[2] + zone.bounds[3]) / 2, zone.bounds[5]], tone: '#86caa1' });
    }
    return { grid: layers.grid, axes: layers.axes, cameras: layers.cameras && !editing, labels: layers.labels, hidden, focus, movable, paths, zones, callouts, at: playback.index };
  }, [frame, editing, wb.objects, wb.zones, layers, view, zones, hidden, focus, movable, paths, playback.index]);

  useEffect(() => {
    try { engine.current = createEngine(host.current!, labels.current!, () => config.current); } catch { setFailure('WebGL is unavailable. Recorded states and judge evidence are still accessible.'); return; }
    return () => { engine.current?.dispose(); engine.current = null; };
  }, []);
  useEffect(() => { engine.current?.setOverlays(overlays); }, [overlays]);
  useEffect(() => { engine.current?.setFrame(frame); }, [frame, wb.artifact?.mesh_library, sceneKey]);
  useEffect(() => { engine.current?.syncEditing(); }, [objects, selectedObjectId, editing, disabled]);
  useEffect(() => { engine.current?.setView(view); }, [view]);
  useEffect(() => { engine.current?.setInset(inset?.canvas ?? null, inset?.camera ?? null); }, [inset?.canvas, inset?.camera]);
  useEffect(() => { try { localStorage.setItem(STORE, JSON.stringify(layers)); } catch { /* private window */ } }, [layers]);
  useEffect(() => setPicked(null), [wb.artifactId, editing]);

  const preset = (which: Preset) => { setView('free'); engine.current?.setView('free'); engine.current?.preset(which); };
  const selected = objects.find(object => object.id === selectedObjectId);
  const layer = (id: LayerId, label: string, available = true, why?: string) => <div key={id} className={cx('layer', !available && 'off')} title={available ? undefined : why}><Checkbox checked={available && layers[id]} disabled={!available} onChange={on => setLayers(current => ({ ...current, [id]: on }))}>{label}</Checkbox>{!available && <small>{why}</small>}</div>;

  return (
    <div ref={root} className={cx('stage', editing && 'editing', dragging && 'dragging', className)}>
      <div ref={host} className="stage-canvas" inert={!frame} aria-describedby={editing ? hintId : undefined} />
      <div ref={labels} className="stage-labels" />
      {failure && <div className="stage-failure">{failure}</div>}
      {!frame && !failure && <div className="stage-failure">{loading ? <Loading compact label="Loading the recording…" /> : 'No recording is open.'}</div>}
      <div className="stage-top" inert={!frame}>
        <Popover label="View" trigger={props => <button type="button" className="chip" {...props}>{view === 'free' ? <Box size={13} /> : <Video size={13} />}{view === 'free' ? 'Free view' : cameraName(view.slice(7))}<ChevronDown size={12} /></button>}>
          {close => <div className="menu">
            {([['home', 'Three-quarter'], ['top', 'Top'], ['front', 'Front'], ['side', 'Side']] as [Preset, string][]).map(([id, label]) => <button type="button" key={id} onClick={() => { preset(id); close(); }}><Box size={14} />{label}</button>)}
            <h4>Cameras in the scene</h4>
            {cameras.map(name => <button type="button" key={name} disabled={editing} aria-current={view === `camera:${name}` || undefined} onClick={() => { setView(`camera:${name}`); close(); }}><Video size={14} />{cameraName(name)}<small>{fixed(frame?.cameras?.[name]?.fovy, 0)}° tall</small></button>)}
            {!cameras.length && <p>This recording stores no camera poses.</p>}
          </div>}
        </Popover>
        <Popover label="Layers" trigger={props => <button type="button" className="chip" {...props}><Layers size={13} />Layers<ChevronDown size={12} /></button>}>
          {() => <div className="menu layers">
            <h4>Show on the picture</h4>
            {layer('labels', 'Labels')}
            {layer('objectPath', 'Object paths', wb.objects.length > 0, 'no tracked objects')}
            {layer('gripperPath', 'Gripper path', !!wb.gripper, 'not measured in this scene')}
            {layer('commanded', 'Commanded path', !!wb.gripper?.commanded.length, 'no Cartesian commands')}
            {layer('zones', 'Placement zone', wb.zones.length > 0, 'task has no zone')}
            {layer('cameras', 'Camera positions', cameras.length > 0, 'no cameras stored')}
            {layer('grid', 'Grid')}
            {layer('axes', 'World axes')}
            <h4>Scene parts</h4>
            {layer('mechanism', 'Robot and mechanisms', roles.mechanism.length > 0, layout && !layout.available ? 'parts are not named' : 'none')}
            {layer('object', 'Movable objects', roles.object.length > 0, layout && !layout.available ? 'parts are not named' : 'none')}
            {layer('static', 'Fixtures', roles.static.length > 0, layout && !layout.available ? 'parts are not named' : 'none')}
          </div>}
        </Popover>
        <span className="stage-kind">{embodimentName(frame?.embodiment)}</span>
      </div>
      <div className="stage-tools" inert={!frame}>
        <IconButton size="sm" icon={Plus} label="Zoom in" disabled={view !== 'free'} onClick={() => engine.current?.zoom(0.8)} />
        <IconButton size="sm" icon={Minus} label="Zoom out" disabled={view !== 'free'} onClick={() => engine.current?.zoom(1.25)} />
        <IconButton size="sm" icon={RotateCcw} label="Reset view" onClick={() => preset('home')} />
        <IconButton size="sm" icon={Maximize2} label="Fullscreen" onClick={() => { if (document.fullscreenElement) void document.exitFullscreen(); else root.current?.requestFullscreen().catch(() => {}); }} />
      </div>
      {editing && selected && <div className="stage-note" aria-live="polite">{selected.editable ? <Move size={13} /> : <LockKeyhole size={13} />}<strong>{selected.label}</strong><span>{disabled ? 'Updating scene…' : dragging ? 'Release to apply' : selected.editable ? 'Drag an axis to move' : 'Fixed object'}</span></div>}
      {!editing && pickedBody && <div className="stage-note"><Box size={13} /><strong>{pickedBody}</strong><span>{layout?.available ? { mechanism: 'robot or mechanism', object: 'movable', static: 'fixture' }[layout.geoms[picked!].role] : ''}</span><button type="button" onClick={() => setPicked(null)}>Clear</button></div>}
      <div className="stage-hint" id={hintId}>{editing ? 'Select an object, then drag its coloured axes. Esc cancels.' : view !== 'free' ? (view === 'camera:robot_view' ? 'Seen through the robot’s own camera' : 'Seen through a camera in the scene') : 'Drag to orbit, scroll to zoom, click a part to name it'}</div>
      {children}
    </div>
  );
}
export const positionMm = (position: number[]) => position.map(mm);
