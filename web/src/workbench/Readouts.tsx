/** Side cards with the values at the playhead. Each card is absent when the recording does not measure its subject. */
import { useState, type ReactNode } from 'react';
import { Eye, EyeOff } from 'lucide-react';
import { Card, IconButton, Segmented, StatusGlyph, cx } from '../ui';
import { fixed, integer } from '../ui/format';
import type { ViewId } from './engine';
import { cameraName, hasGripper, jointName, mm, type Workbench } from './model';
import './workbench.css';

const Line = ({ label, children }: { label: ReactNode; children: ReactNode }) => <div className="line"><dt>{label}</dt><dd>{children}</dd></div>;
const Point = ({ value }: { value: number[] }) => <span className="num xyz">{value.map((part, index) => <span key={index}>{mm(part)}</span>)}<span className="unit">mm</span></span>;

/** The scene seen by one of its own cameras, drawn from the same recording. It is a render, not a stored photograph. */
export function CameraCard({ wb, setCanvas, camera, onCamera, view, onView }: { wb: Workbench; setCanvas: (canvas: HTMLCanvasElement | null) => void; camera: string | null; onCamera: (name: string) => void; view: ViewId; onView: (view: ViewId) => void }) {
  if (!wb.cameras.length || !camera) return null;
  const through = view === `camera:${camera}`;
  return (
    <Card className="readout" title={cameraName(camera)} tools={<IconButton size="sm" icon={through ? EyeOff : Eye} aria-pressed={through} label={through ? 'Back to the free view' : 'Look through this camera'} onClick={() => onView(through ? 'free' : `camera:${camera}`)} />}>
      <canvas ref={setCanvas} width={560} height={420} className="camera-inset" role="img" aria-label={`The scene from the ${cameraName(camera).toLowerCase()} at ${wb.playback.t.toFixed(2)} seconds`} />
      {wb.cameras.length > 1 && <Segmented block size="sm" label="Camera" items={wb.cameras.map(name => ({ id: name, label: cameraName(name).replace(' camera', '') }))} value={camera} onChange={onCamera} />}
    </Card>
  );
}

export function GripperCard({ wb }: { wb: Workbench }) {
  const { frame } = wb;
  if (!frame || !hasGripper(frame)) return null;
  const held = wb.objects.find(track => frame.objects?.[track.id]?.attached);
  const franka = frame.embodiment === 'franka-panda-v1';
  return (
    <Card className="readout" title="Gripper" sub={franka ? 'Simulated two-finger contact' : 'Idealised: an object sticks when it is close'}>
      <dl>
        <Line label="Position"><Point value={frame.ee} /></Line>
        {franka && frame.gripper !== undefined && <Line label="Closed"><span className="num">{fixed(frame.gripper * 100, 0)}<span className="unit">%</span></span></Line>}
        <Line label="Command">{frame.closed ? 'Close' : 'Open'}</Line>
        <Line label="Holding">{held ? <span style={{ color: 'var(--pass)' }}>{held.label}</span> : 'Nothing'}</Line>
        {frame.ik_position_error !== undefined && <Line label="Tracking error"><span className="num">{fixed(frame.ik_position_error * 1000, 2)}<span className="unit">mm</span></span></Line>}
      </dl>
    </Card>
  );
}

export function ObjectsCard({ wb }: { wb: Workbench }) {
  const { frame, artifact, objects } = wb;
  if (!frame?.objects || !objects.length) return null;
  const first = artifact?.frames[0].objects;
  return (
    <Card className="readout" title="Objects" sub="Position in world axes, speed, distance from the start">
      <ul className="poses">{objects.map(track => {
        const state = frame.objects?.[track.id], start = first?.[track.id]?.position;
        if (!state) return null;
        return <li key={track.id}><div><span className="key-dot" style={{ background: track.color }} /><strong className="truncate">{track.label}</strong><span className="num">{state.speed.toFixed(3)}<span className="unit">m/s</span></span></div><div><Point value={state.position} />{start && <span className="num muted">{mm(Math.hypot(...state.position.map((part, axis) => part - start[axis])))}<span className="unit">mm away</span></span>}</div></li>;
      })}</ul>
    </Card>
  );
}

export function JointsCard({ wb, onFocus }: { wb: Workbench; onFocus?: (body: string | null) => void }) {
  const { frame, joints, layout } = wb;
  const [degrees, setDegrees] = useState(true);
  if (!frame?.qpos) return null;
  if (layout && !layout.available) return <Card className="readout" title="Joints"><p className="hint">{layout.reason}</p></Card>;
  if (!joints.length) return null;
  const angular = joints.some(joint => joint.type === 'hinge');
  return (
    <Card className="readout" title="Joints" sub={`${joints.length} in the recorded model`} tools={angular && <Segmented size="sm" label="Angle unit" items={[{ id: 'deg', label: 'deg' }, { id: 'rad', label: 'rad' }]} value={degrees ? 'deg' : 'rad'} onChange={unit => setDegrees(unit === 'deg')} />}>
      <ul className="joints">{joints.map(joint => {
        const value = frame.qpos![joint.qpos];
        const share = joint.range ? (value - joint.range[0]) / (joint.range[1] - joint.range[0]) : null;
        const slide = joint.type === 'slide';
        const atLimit = share !== null && (share < 0.02 || share > 0.98);
        return <li key={joint.name} onPointerEnter={() => onFocus?.(joint.body)} onPointerLeave={() => onFocus?.(null)} title={`${joint.name} on ${joint.body}${joint.range ? '' : ', no limits in the model'}`}>
          <span className="truncate">{jointName(joint.name)}</span>
          <span className={cx('travel', share === null && 'open')} aria-hidden>{share !== null && <i className={atLimit ? 'limit' : undefined} style={{ left: Math.min(1, Math.max(0, share)) * 100 + '%' }} />}</span>
          <span className="num">{slide ? (value * 1000).toFixed(1) : degrees ? ((value * 180) / Math.PI).toFixed(1) : value.toFixed(3)}<span className="unit">{slide ? 'mm' : degrees ? '°' : 'rad'}</span></span>
        </li>;
      })}</ul>
    </Card>
  );
}

export function ChecksCard({ wb, title = 'Task checks', sub, tools }: { wb: Workbench; title?: string; sub?: ReactNode; tools?: ReactNode }) {
  const { checks, playback } = wb;
  if (!checks.length) return null;
  const judged = checks.filter(check => check.status), passed = judged.filter(check => check.status === 'pass').length;
  return (
    <Card className="readout" title={title} sub={sub ?? (judged.length ? `${passed} of ${checks.length} passed on this recording` : 'Not evaluated on this recording')} tools={tools} edge={judged.length ? (judged.some(check => check.status === 'fail') ? 'fail' : passed === checks.length ? 'pass' : 'warn') : undefined}>
      <ul className="checks">{checks.map(check => <li key={check.id}>
        {check.status ? <StatusGlyph status={check.status} size={14} /> : <span className="ring" aria-label="Not evaluated" />}
        <div className="grow"><strong title={check.definition}>{check.label}{!check.required && <small> optional</small>}</strong>{(check.explanation || check.definition) && <p>{check.explanation || check.definition}</p>}
          {check.timestamps.length > 0 && <div className="row wrap" style={{ gap: 4 }}>{check.timestamps.map((t, index) => <button type="button" key={index} className="stamp num" onClick={() => playback.seekTime(t)} aria-label={`Go to ${t.toFixed(2)} seconds`}>{t.toFixed(2)} s</button>)}</div>}</div>
      </li>)}</ul>
    </Card>
  );
}

export function TimingCard({ wb }: { wb: Workbench }) {
  const { artifact, playback } = wb;
  if (!artifact) return null;
  const { telemetry } = artifact;
  return (
    <Card className="readout" title="Recording">
      <dl>
        <Line label="Time"><span className="num">{playback.t.toFixed(3)}<span className="unit">s</span></span></Line>
        <Line label="Length"><span className="num">{playback.end.toFixed(2)}<span className="unit">s</span></span></Line>
        <Line label="Frames"><span className="num">{integer(artifact.frames.length)} at {artifact.frequency}<span className="unit">Hz</span></span></Line>
        {telemetry?.nq !== undefined && <Line label="Model"><span className="num">{telemetry.nbody} bodies, {telemetry.ngeom} geoms, {telemetry.nu} actuators</span></Line>}
        {telemetry?.total_contacts !== undefined && <Line label="Contacts, whole episode"><span className="num">{integer(telemetry.total_contacts)}</span></Line>}
        {telemetry?.max_body_motion !== undefined && <Line label="Largest body motion"><span className="num">{integer(telemetry.max_body_motion * 1000)}<span className="unit">mm</span></span></Line>}
      </dl>
    </Card>
  );
}
