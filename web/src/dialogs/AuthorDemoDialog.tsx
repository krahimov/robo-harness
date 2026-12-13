/** Record a demonstration in MuJoCo, from the task's script or from keyframes. */
import { useState } from 'react';
import { CircleDot, Plus, X } from 'lucide-react';
import { Badge, Button, Checkbox, Dialog, Empty, Field, IconButton, KeyValues, Notice, Segmented, useToast } from '../ui';
import { embodimentName } from '../ui/format';
import { api, type Demo, type Waypoint } from '../types';
import { MAX_CONTEXT, useStudio } from '../studio/store';

const AXES = { x: [-0.5, 0.5], y: [-0.35, 0.35], z: [0.025, 0.45] } as const;

export function AuthorDemoDialog({ onClose, onSaved }: { onClose: () => void; onSaved: (demo: Demo) => void }) {
  const { setup, change, refresh, openRecording } = useStudio();
  const toast = useToast();
  const { scene, taskId } = setup;
  const [name, setName] = useState('Block to tray / new demonstration');
  const [mode, setMode] = useState<'scripted' | 'keyframes'>('scripted');
  const [clearance, setClearance] = useState(0.2);
  const [waypoints, setWaypoints] = useState<Waypoint[]>([]);
  const [point, setPoint] = useState<Waypoint>({ x: scene.cube_x, y: scene.cube_y, z: 0.2, closed: false, seconds: 1 });
  const [problem, setProblem] = useState('');
  const [busy, setBusy] = useState(false);
  const attempt = async (action: () => Promise<void>) => { setBusy(true); setProblem(''); try { await action(); } catch (error) { setProblem((error as Error).message); } finally { setBusy(false); } };
  const save = () => attempt(async () => {
    const demo = await api<Demo>('/demos', { name, scene, task_id: taskId || null, clearance, ...(mode === 'keyframes' ? { waypoints } : {}) });
    await refresh();
    const room = setup.demoIds.length < MAX_CONTEXT;
    if (room) change({ demoIds: [...setup.demoIds, demo.id] });
    await openRecording(demo.artifact_id, demo.name);
    toast(room ? 'Demonstration recorded, saved and added to the context.' : `Demonstration recorded and saved. The context already holds ${MAX_CONTEXT}, so it was not added.`);
    onSaved(demo);
  });
  return (
    <Dialog keepOpen title="Author a demonstration" sub="Records observations and actions together at the simulator’s control rate." onClose={onClose} onSubmit={save}
      footer={<><Button onClick={onClose}>Cancel</Button><Button type="submit" variant="primary" icon={CircleDot} busy={busy} disabled={mode === 'keyframes' && waypoints.length < 2}>Record and save</Button></>}>
      {problem && <Notice tone="fail">{problem}</Notice>}
      <Field label="Name"><input required value={name} maxLength={100} onChange={event => setName(event.target.value)} /></Field>
      <Segmented block label="How to record" items={[{ id: 'scripted', label: 'Scripted task' }, { id: 'keyframes', label: 'Keyframes' }]} value={mode} onChange={setMode} />
      {mode === 'scripted' ? <>
        <Field label="Transport height" value={`${Math.round(clearance * 100)} cm`} hint="The script approaches, grasps, lifts, transports and releases from this scene’s starting position. Changing the scene later tests whether a replay still works."><input type="range" min={0.04} max={0.35} step={0.01} value={clearance} onChange={event => setClearance(+event.target.value)} /></Field>
      </> : <>
        <div className="form-grid">{(Object.keys(AXES) as (keyof typeof AXES)[]).map(axis => <Field key={axis} label={`${axis.toUpperCase()} position (m)`}><input type="number" min={AXES[axis][0]} max={AXES[axis][1]} step={0.005} value={point[axis]} onChange={event => setPoint({ ...point, [axis]: +event.target.value })} /></Field>)}<Field label="Move duration (s)"><input type="number" min={0.2} max={3} step={0.1} value={point.seconds} onChange={event => setPoint({ ...point, seconds: +event.target.value })} /></Field></div>
        <div className="row wrap"><Checkbox checked={point.closed} onChange={closed => setPoint({ ...point, closed })}>Close the gripper</Checkbox><span className="grow" /><Button size="sm" onClick={() => attempt(async () => { const result = await api<{ waypoints: Waypoint[] }>('/scene/preview' + (taskId ? '?task_id=' + encodeURIComponent(taskId) : ''), scene); setWaypoints(result.waypoints); })}>Load task path</Button><Button size="sm" icon={Plus} disabled={waypoints.length >= 30} onClick={() => setWaypoints([...waypoints, { ...point }])}>Add keyframe</Button></div>
        {waypoints.length ? <ol style={{ border: '1px solid var(--line)', borderRadius: 10, maxHeight: 210, overflowY: 'auto' }}>{waypoints.map((waypoint, index) => <li key={index} className="row" style={{ padding: '5px 8px 5px 14px', borderBottom: '1px solid var(--line)' }}><span className="num muted">{String(index + 1).padStart(2, '0')}</span><span className="num grow">{waypoint.x.toFixed(3)}, {waypoint.y.toFixed(3)}, {waypoint.z.toFixed(3)}</span><Badge outline>{waypoint.closed ? 'closed' : 'open'}</Badge><span className="num muted">{waypoint.seconds} s</span><IconButton size="sm" icon={X} label={`Remove keyframe ${index + 1}`} onClick={() => setWaypoints(waypoints.filter((_, other) => other !== index))} /></li>)}</ol> : <Empty compact title="No keyframes yet">Add at least two, or load the path the task supplies.</Empty>}
      </>}
      <KeyValues items={[['Robot', embodimentName(scene.embodiment)], ['Grasp', scene.embodiment === 'franka-panda-v1' ? 'Finger contact' : 'Idealised'], ['Scene seed', <span className="num">{scene.seed}</span>], ['Position variation', <span className="num">±{Math.round(scene.variation * 100)} cm</span>]]} />
    </Dialog>
  );
}
