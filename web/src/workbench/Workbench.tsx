/** Picture, transport and signals in the middle, live read-outs beside them. Screens choose which cards to show. */
import { useState, type ReactNode } from 'react';
import type { ViewId } from './engine';
import type { Workbench as Model } from './model';
import { CameraCard, ChecksCard, GripperCard, JointsCard, ObjectsCard, TimingCard } from './Readouts';
import { Signals } from './Signals';
import { Stage, type StageProps } from './Stage';
import { Transport } from './Transport';
import './workbench.css';

type Props = Omit<StageProps, 'wb' | 'inset' | 'view' | 'onView' | 'focusBody'> & {
  wb: Model; name?: string;
  /** Cards above and below the live read-outs. */
  before?: ReactNode; after?: ReactNode;
  /** Leave the task checks out when the screen shows the verdict itself. */
  checks?: boolean; signals?: boolean;
  /** Content under the signals, in the middle column. */
  below?: ReactNode;
  /** `fill` uses the height the screen gives it; `flow` sets its own height and lets the page scroll. */
  layout?: 'fill' | 'flow';
};

export function Workbench({ wb, name, before, after, checks = true, signals = true, below, layout = 'flow', ...stage }: Props) {
  const [view, setView] = useState<ViewId>('free');
  const [canvas, setCanvas] = useState<HTMLCanvasElement | null>(null);
  const [wanted, setCamera] = useState('robot_view');
  const [body, setBody] = useState<string | null>(null);
  const camera = wb.cameras.includes(wanted) ? wanted : wb.cameras[0] ?? null;
  return (
    <div className={'workbench ' + layout}>
      <div className="wb-main">
        <div className="wb-view"><Stage wb={wb} {...stage} view={view} onView={setView} focusBody={body} inset={{ canvas, camera }} /><Transport wb={wb} name={name} /></div>
        {signals && wb.artifact && <section className="card wb-signals" aria-label="Recorded signals"><Signals wb={wb} /></section>}
        {below}
      </div>
      <div className="wb-side">
        {before}
        {!stage.editing && <CameraCard wb={wb} setCanvas={setCanvas} camera={camera} onCamera={setCamera} view={view} onView={setView} />}
        {checks && <ChecksCard wb={wb} />}
        <GripperCard wb={wb} />
        <ObjectsCard wb={wb} />
        <JointsCard wb={wb} onFocus={setBody} />
        <TimingCard wb={wb} />
        {after}
      </div>
    </div>
  );
}
