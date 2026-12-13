/** Put this recording in the demonstration library, and set the workspace up with it. */
import { useState } from 'react';
import { Layers3 } from 'lucide-react';
import { Button, Dialog, Field, KeyValues, Notice, useToast } from '../../ui';
import { embodimentName } from '../../ui/format';
import { api, type Demo } from '../../types';
import { go } from '../../shell/router';
import { useStudio } from '../../studio/store';
import { sceneState, type SceneRecord } from './scene';

export function RecordDialog({ scene, seconds, onClose }: { scene: SceneRecord; seconds: number; onClose: () => void }) {
  const { refresh, startFrom, setRun, openRecording } = useStudio();
  const toast = useToast();
  const [name, setName] = useState(scene.spec?.name ?? scene.name);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');
  const state = sceneState(scene);
  async function save() {
    setBusy(true); setProblem('');
    try {
      const demo = await api<Demo>('/scenes/' + scene.id + '/record', { name: name.trim() });
      await refresh(); startFrom(demo); setRun(undefined);
      await openRecording(demo.artifact_id, demo.name);
      toast('Demonstration saved and selected. Run an experiment to measure a model on it.');
      go('workspace');
    } catch (reason) { setProblem((reason as Error).message); setBusy(false); }
  }
  return (
    <Dialog keepOpen title="Save as demonstration" sub="Adds this recorded operation to the library and opens Workspace with it selected." onClose={() => { if (!busy) onClose(); }} onSubmit={() => void save()}
      footer={<><Button disabled={busy} onClick={onClose}>Cancel</Button><Button type="submit" variant="primary" icon={Layers3} busy={busy} disabled={!name.trim()}>Save and open Workspace</Button></>}>
      {problem && <Notice tone="fail">{problem}</Notice>}
      {scene.demo_id && <Notice>This recording is already in the library. The saved demonstration is opened and keeps its name.</Notice>}
      {!scene.demo_id && scene.verification && scene.verification.status !== 'pass' && <Notice tone="warn" title="Not every check passed on this recording.">A demonstration of a failed operation shows a model the wrong motion.</Notice>}
      <Field label="Demonstration name"><input value={name} maxLength={100} disabled={busy} onChange={event => setName(event.target.value)} /></Field>
      <KeyValues items={[['Robot', embodimentName(scene.embodiment)], ['Length', <span className="num">{seconds.toFixed(1)}<span className="unit">s</span></span>], ['Checks', state.label]]} />
      <p className="hint">A saved recording is not evidence that a model learned anything. That is measured in a separate experiment.</p>
    </Dialog>
  );
}
