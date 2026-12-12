import { useMemo, type RefObject } from 'react';
import { Activity, Aperture, Box, ListChecks, SlidersHorizontal } from 'lucide-react';
import { Badge, Card, Source } from './Studio';
import type { Artifact, Frame, Evaluation } from './types';
import { trackedObject } from './recording';

export function robotName(id?: string) {
  switch (id) {
    case 'cartesian-gripper-v1':
      return 'Cartesian gripper · idealized grasp';
    case 'franka-freeform-v1':
    case 'franka-panda-v1':
      return 'Franka Panda';
    case 'unitree-go2-quadruped-v1':
      return 'Unitree Go2';
    case 'unitree-g1-humanoid-v1':
      return 'Unitree G1';
    case 'code-world-v1':
      return 'MuJoCo code scene';
    case 'general-world-v1':
      return 'MuJoCo scene';
    default:
      return id || 'Recording';
  }
}

// qpos also contains free-body poses and ball quaternions. Derive offsets from
// this recording's MJCF, including inherited defaults, never from a robot name.
type Joint = { name: string; offset: number; type: 'slide' | 'hinge' };
export function jointLayout(xml?: string, length?: number): Joint[] {
  if (!xml || !length) return [];
  const model = new DOMParser().parseFromString(xml, 'application/xml');
  const world = model.querySelector('worldbody');
  if (!world || model.querySelector('parsererror, include, replicate, attach, composite, flexcomp')) return [];
  const defaults = new Map<string, string>();
  for (const def of model.querySelectorAll('default')) {
    const inherited = defaults.get(def.parentElement?.getAttribute('class') || 'main') || 'hinge';
    defaults.set(
      def.getAttribute('class') || 'main',
      def.querySelector(':scope > joint')?.getAttribute('type') || inherited,
    );
  }
  const joints: Joint[] = [];
  let offset = 0;
  for (const j of world.querySelectorAll('joint,freejoint')) {
    const cls = j.getAttribute('class') || j.closest('[childclass]')?.getAttribute('childclass') || 'main';
    const type = j.tagName === 'freejoint' ? 'free' : j.getAttribute('type') || defaults.get(cls) || 'hinge';
    if (type === 'hinge' || type === 'slide') {
      joints.push({ name: j.getAttribute('name') || 'qpos[' + offset + ']', offset, type });
    }
    offset += type === 'free' ? 7 : type === 'ball' ? 4 : 1;
  }
  return offset === length ? joints : [];
}

const mm = (m: number) => Math.round(m * 1000);
export function MotionTrace({ artifact, frame, index }: { artifact: Artifact; frame: Frame; index: number }) {
  const key = trackedObject(artifact);
  const path = useMemo(() => {
    const frames = artifact.frames;
    const z = frames.map((f) => (key ? f.objects?.[key]?.position[2] : f.ee?.[2]));
    if (z.length < 2 || z.some((n) => n == null)) return;
    const heights = z as number[];
    const max = heights.reduce((a, b) => Math.max(a, b)),
      min = heights.reduce((a, b) => Math.min(a, b));
    const points = heights.map((h, i) => [(i / (z.length - 1)) * 300, 40 - ((h - min) / (max - min || 1)) * 36]);
    return { points, polyline: points.map((p) => p.join(',')).join(' '), heights };
  }, [artifact, key]);
  if (!path || !path.points[index]) return null;
  return (
    <div className="trace">
      <div className="between">
        <span>{key || 'Tool'} · height</span>
        <code>{mm(path.heights[index])} mm</code>
      </div>
      <svg
        viewBox="0 0 300 46"
        preserveAspectRatio="none"
        role="img"
        aria-label={`Height through the recording, cursor at ${frame.t.toFixed(2)} seconds`}
      >
        <polygon points={'0,46 ' + path.polyline + ' 300,46'} fill="currentColor" opacity=".1" />
        <polyline
          points={path.polyline}
          fill="none"
          stroke="currentColor"
          strokeWidth="1.6"
          vectorEffect="non-scaling-stroke"
        />
        <line
          x1={path.points[index][0]}
          x2={path.points[index][0]}
          y1="0"
          y2="46"
          stroke="var(--text)"
          strokeDasharray="3 2"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
    </div>
  );
}

export function ImportedFrames({ artifact, index }: { artifact: Artifact; index: number }) {
  const shots = artifact.camera_frames?.filter((c) => c.frame === index) ?? [];
  return (
    <div className="empty-state">
      <p>Imported episode · {shots.length ? 'recorded camera images' : 'no camera image at this frame'}</p>
      {shots.map((c) => (
        <figure key={c.camera}>
          <img className="camera-image" src={'data:image/jpeg;base64,' + c.image} alt={c.camera} />
          <figcaption>{c.camera}</figcaption>
        </figure>
      ))}
    </div>
  );
}

type Props = {
  artifact?: Artifact;
  frame: Frame;
  index: number;
  artifactId?: string;
  cameraRef?: RefObject<HTMLCanvasElement | null>;
  checks?: Pick<Evaluation, 'status' | 'outcomes'>;
};
export function Telemetry({ artifact, frame, index, cameraRef, checks, artifactId }: Props) {
  const joints = useMemo(() => jointLayout(artifact?.xml, frame.qpos?.length), [artifact?.xml, frame.qpos?.length]);
  const fixture =
    !artifact?.real_episode && (frame.embodiment === 'cartesian-gripper-v1' || frame.embodiment === 'franka-panda-v1');
  const hasTool = fixture || artifact?.real_episode;
  const objects = Object.entries(frame.objects ?? {});
  const fingers = joints.filter((j) => j.type === 'slide' && /^finger_joint[12]$/.test(j.name));
  const opening =
    fingers.length === 2 && frame.qpos ? fingers.reduce((sum, j) => sum + frame.qpos![j.offset], 0) : undefined;
  return (
    <div className="readouts">
      {cameraRef && frame.cameras?.robot_view && (
        <Card
          title={
            <>
              <Aperture size={15} />
              Robot camera
            </>
          }
          actions={<small>Simulated</small>}
          className="feed"
        >
          <canvas
            ref={cameraRef}
            width="480"
            height="270"
            aria-label="Robot view rendered from the current camera pose"
          />
        </Card>
      )}
      {joints.length > 0 && frame.qpos && (
        <Card
          title={
            <>
              <SlidersHorizontal size={15} />
              Joint positions
            </>
          }
          actions={
            <small>
              {joints.length} {joints.length === 1 ? 'axis' : 'axes'}
            </small>
          }
        >
          <dl className="joint-grid">
            {joints.map(({ offset, name, type }) => (
              <div key={offset}>
                <dt title={name}>{name.replace(/^joint(\d+)$/, 'Joint $1').replace(/^finger_joint/, 'Finger ')}</dt>
                <dd>
                  {type === 'slide'
                    ? mm(frame.qpos![offset]) + ' mm'
                    : ((frame.qpos![offset] * 180) / Math.PI).toFixed(1) + '°'}
                </dd>
              </div>
            ))}
          </dl>
        </Card>
      )}
      {(hasTool || objects.length > 0 || opening !== undefined) && (
        <Card
          title={
            <>
              <Box size={15} />
              State
            </>
          }
          actions={<small>XYZ · mm</small>}
        >
          <dl className="state-list">
            {hasTool && frame.ee && (
              <div>
                <dt>Tool</dt>
                <dd>{frame.ee.map(mm).join(' · ')}</dd>
              </div>
            )}
            {opening !== undefined && (
              <div>
                <dt>Finger travel · total</dt>
                <dd>{mm(opening)} mm</dd>
              </div>
            )}
            {hasTool && typeof frame.closed === 'boolean' && (
              <div>
                <dt>Gripper</dt>
                <dd>{frame.closed ? 'Closed' : 'Open'}</dd>
              </div>
            )}
            {objects.map(([key, obj]) => (
              <div key={key}>
                <dt>
                  {key}
                  {fixture && obj.attached ? ' · held' : ''}
                </dt>
                <dd>
                  {obj.position.map(mm).join(' · ')}
                  {obj.speed != null && <small>{(obj.speed * 1000).toFixed(1)} mm/s</small>}
                </dd>
              </div>
            ))}
            {fixture && !objects.length && frame.cube && (
              <div>
                <dt>Block</dt>
                <dd>
                  {frame.cube.map(mm).join(' · ')}
                  <small>{(frame.cube_speed * 1000).toFixed(1)} mm/s</small>
                </dd>
              </div>
            )}
            {fixture && (
              <div>
                <dt>Grasp</dt>
                <dd>{frame.attached || objects.some(([, obj]) => obj.attached) ? 'Attached' : 'Released'}</dd>
              </div>
            )}
          </dl>
        </Card>
      )}
      {checks && (
        <Card
          title={
            <>
              <ListChecks size={15} />
              Episode checks
            </>
          }
          actions={<Badge value={checks.status} />}
        >
          <dl className="state-list">
            {checks.outcomes.map((o) => (
              <div key={o.id} title={o.explanation}>
                <dt>{o.id.replaceAll('_', ' ')}</dt>
                <dd>
                  <Badge value={o.status} />
                </dd>
              </div>
            ))}
          </dl>
        </Card>
      )}
      {artifact && (
        <Card
          title={
            <>
              <Activity size={15} />
              Recording
            </>
          }
          actions={<small>{artifact.frequency} Hz</small>}
        >
          <dl className="state-list">
            <div>
              <dt>Frame</dt>
              <dd>
                {index + 1} / {artifact.frames.length}
              </dd>
            </div>
            <div>
              <dt>Time</dt>
              <dd>{frame.t.toFixed(2)} s</dd>
            </div>
          </dl>
          <MotionTrace artifact={artifact} frame={frame} index={index} />
          {artifactId && <Source href="artifacts" id={artifactId} label="Artifact" />}
        </Card>
      )}
    </div>
  );
}
