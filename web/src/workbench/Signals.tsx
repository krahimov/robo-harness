/** Recorded signals under the picture, on the same playhead. */
import { useMemo, useState } from 'react';
import { Empty, Segmented, type Choice } from '../ui';
import { TimeChart, type Series } from '../ui/charts';
import { jointName, SERIES_COLORS, type Workbench } from './model';

type SignalId = 'height' | 'speed' | 'travel' | 'joints' | 'gripper' | 'tracking';
const distance = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

export function Signals({ wb, height = 112 }: { wb: Workbench; height?: number }) {
  const { artifact, objects, joints, playback, checks } = wb;
  const [chosen, choose] = useState<SignalId>('height');
  const [firstJoint, setFirstJoint] = useState(0);
  const frames = artifact?.frames;
  const tracking = frames?.some(frame => frame.ik_position_error !== undefined);
  const choices: Choice<SignalId>[] = [
    ...(objects.length ? [{ id: 'height' as const, label: 'Object height' }, { id: 'speed' as const, label: 'Object speed' }, { id: 'travel' as const, label: 'Travel' }] : []),
    ...(joints.length ? [{ id: 'joints' as const, label: 'Joints' }] : []),
    ...(wb.gripper ? [{ id: 'gripper' as const, label: 'Gripper' }] : []),
    ...(tracking ? [{ id: 'tracking' as const, label: 'Tracking error' }] : []),
  ];
  const active = choices.some(choice => choice.id === chosen) ? chosen : choices[0]?.id;
  // Angles and lengths cannot share an axis, so each page of joints holds one unit.
  const pages = useMemo(() => (['hinge', 'slide'] as const).flatMap(type => { const same = joints.filter(joint => joint.type === type); return Array.from({ length: Math.ceil(same.length / 6) }, (_, index) => same.slice(index * 6, index * 6 + 6)); }), [joints]);
  const page = pages[Math.min(firstJoint, pages.length - 1)] ?? [];
  const { series, unit, zero } = useMemo<{ series: Series[]; unit: string; zero?: boolean }>(() => {
    if (!frames) return { series: [], unit: '' };
    const each = (read: (id: string, index: number) => number | null): Series[] => objects.map(track => ({ name: track.label, color: track.color, values: frames.map((_, index) => read(track.id, index)) }));
    switch (active) {
      case 'height': return { unit: 'mm', series: each((id, index) => { const z = frames[index].objects?.[id]?.position[2]; return z === undefined ? null : z * 1000; }) };
      case 'speed': return { unit: 'm/s', zero: true, series: each((id, index) => frames[index].objects?.[id]?.speed ?? null) };
      case 'travel': return { unit: 'mm', zero: true, series: each((id, index) => { const a = frames[index].objects?.[id]?.position, b = frames[0].objects?.[id]?.position; return a && b ? distance(a, b) * 1000 : null; }) };
      case 'joints': { const scale = page[0]?.type === 'slide' ? 1000 : 180 / Math.PI; return { unit: page[0]?.type === 'slide' ? 'mm' : '°', series: page.map((joint, index) => ({ name: jointName(joint.name), color: SERIES_COLORS[index % SERIES_COLORS.length], values: frames.map(frame => { const value = frame.qpos?.[joint.qpos]; return value === undefined ? null : value * scale; }) })) }; }
      case 'gripper': return { unit: 'mm', series: (['x', 'y', 'z'] as const).map((axis, index) => ({ name: axis, color: `var(--axis-${axis})`, values: frames.map(frame => frame.ee[index] * 1000) })) };
      case 'tracking': return { unit: 'mm', zero: true, series: [{ name: 'Distance from the commanded pose', color: SERIES_COLORS[1], values: frames.map(frame => (frame.ik_position_error === undefined ? null : frame.ik_position_error * 1000)) }] };
      default: return { series: [], unit: '' };
    }
  }, [frames, active, objects, page]);
  const marks = checks.flatMap(check => check.timestamps.map(t => ({ t, title: check.label, color: check.status === 'fail' ? 'var(--fail)' : check.status === 'pass' ? 'var(--pass)' : 'var(--warn)' })));
  if (!frames) return null;
  if (!active) return <Empty compact title="No signals to plot">This recording stores geometry only.</Empty>;
  return (
    <div className="signals">
      <div className="row wrap between"><Segmented label="Signal" size="sm" items={choices} value={active} onChange={choose} />{active === 'joints' && pages.length > 1 && <label className="speed"><span className="sr-only">Joint group</span><select value={Math.min(firstJoint, pages.length - 1)} onChange={event => setFirstJoint(+event.target.value)}>{pages.map((group, index) => <option key={index} value={index}>{jointName(group[0].name)}{group.length > 1 && ` to ${jointName(group[group.length - 1].name)}`}</option>)}</select></label>}</div>
      <TimeChart label={choices.find(choice => choice.id === active)!.label as string} times={playback.times} series={series} unit={unit} zero={zero} playhead={playback.index} onSeek={playback.seek} marks={marks} height={height} />
    </div>
  );
}
