/** What the picture says when there is no recording to show: nothing built, working, or why it stopped. */
import { useEffect, useState } from 'react';
import { Box, FileText, Pencil, RotateCcw, Square } from 'lucide-react';
import { Badge, Button, Empty, Loading, StatusGlyph } from '../../ui';
import { Meter } from '../../ui/charts';
import { duration } from '../../ui/format';
import { attemptOf, sceneState, stepsOf, stoppedScene } from './scene';
import type { SceneStudio } from './useSceneStudio';

export function StageCover({ studio: s, onEditRequest }: { studio: SceneStudio; onEditRequest: () => void }) {
  const scene = s.current;
  if (s.artifact) return null;
  if (s.loading || s.busy === 'open' || s.busy === 'template' || s.busy === 'import') return <div className="bl-cover"><Loading label={s.busy === 'template' ? 'Simulating the example in MuJoCo…' : s.busy === 'import' ? 'Simulating the imported scene…' : 'Loading the recording…'} /></div>;
  if (!scene) return <div className="bl-cover"><Empty icon={Box} title="No scene yet">Describe one on the left, or open an example. Its recording plays here.</Empty></div>;
  if (s.running) return <div className="bl-cover"><Progress studio={s} /></div>;
  if (stoppedScene(scene)) return (
    <div className="bl-cover"><div className="bl-halt">
      <StatusGlyph status={scene.status} size={22} />
      <h3>{scene.status === 'failed' ? 'This build failed' : scene.status === 'cancelled' ? 'This build was stopped' : 'This build was interrupted'}</h3>
      <p>{scene.error ?? 'No reason was recorded.'}</p>
      <p className="muted">There is no recording. The request is saved in the conversation.</p>
      <div className="row wrap narrow-only"><Button size="sm" icon={RotateCcw} busy={s.busy === 'retry'} disabled={s.blocked || !s.author?.providers.find(item => item.id === (scene.provider ?? 'openai'))?.configured} onClick={() => void s.retry()}>Try again</Button><Button size="sm" icon={Pencil} disabled={s.blocked} onClick={onEditRequest}>Edit the request</Button></div>
    </div></div>
  );
  if (scene.status === 'draft') return <div className="bl-cover"><Empty icon={FileText} title="A draft, not built yet" action={<Button onClick={onEditRequest}>Go to the request</Button>}>Send the request on the left to build this scene.</Empty></div>;
  return <div className="bl-cover"><Empty icon={Box} title="This scene has no recording">Open another scene, or ask for a change to build a new revision.</Empty></div>;
}

function Progress({ studio: s }: { studio: SceneStudio }) {
  const scene = s.current!;
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(timer); }, []);
  const steps = stepsOf(scene.progress), last = steps[steps.length - 1], attempt = attemptOf(scene.progress), state = sceneState(scene);
  return (
    <div className="bl-progress" role="status" aria-live="off">
      <div className="row between"><Badge tone={state.tone} dot>{state.label}</Badge>{scene.started_at && <span className="num muted">{duration(Math.max(0, (now - Date.parse(scene.started_at)) / 1000))}</span>}</div>
      <p>{last?.message ?? 'Waiting for the scene author.'}{last?.seconds !== undefined && <span className="num muted"> {last.seconds} s</span>}</p>
      {attempt && <><Meter who="run" label="Build attempts used" value={attempt.at} max={attempt.of} /><div className="row between small muted"><span>Build attempt</span><span className="num">{attempt.at} of {attempt.of}</span></div></>}
      <div className="row between"><span className="hint">You can leave this page. The build keeps running.</span><Button size="sm" icon={Square} busy={s.busy === 'cancel'} disabled={!!s.busy} onClick={() => void s.cancel()}>Stop</Button></div>
    </div>
  );
}
