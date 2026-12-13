/** Create a judge, or save a changed one as a new version. Past evaluations keep the version they used. */
import { useState } from 'react';
import { Save } from 'lucide-react';
import { Button, Checkbox, Dialog, Field, Notice, Segmented } from '../ui';
import { api, type Judge } from '../types';
import { useStudio } from '../studio/store';

const CODEX_MODEL = 'gpt-6-astra';
export function JudgeDialog({ judge, onClose, onSaved }: { judge: Partial<Judge>; onClose: () => void; onSaved: (judge: Judge) => void }) {
  const { data, refresh } = useStudio();
  const connected = !!data?.adapters.find(adapter => adapter.id === 'vlm')?.ready;
  const [name, setName] = useState(judge.name || '');
  const [kind, setKind] = useState<'state' | 'vlm'>(judge.kind || 'vlm');
  const [rubric, setRubric] = useState(judge.rubric || '');
  const [tools, setTools] = useState(judge.tools || []);
  const [review, setReview] = useState(judge.require_review ?? true);
  const [model, setModel] = useState(judge.model || CODEX_MODEL);
  const [provider, setProvider] = useState<'codex' | 'openai'>(judge.provider || (judge.id ? 'openai' : 'codex'));
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState('');
  const save = async () => {
    setBusy(true); setProblem('');
    try {
      const saved = await api<Judge>(judge.id ? `/judges/${judge.id}/versions` : '/judges', { name, kind, rubric, tools, require_review: review, model: kind === 'vlm' && provider === 'codex' ? CODEX_MODEL : model, provider });
      await refresh(); onSaved(saved);
    } catch (error) { setProblem((error as Error).message); } finally { setBusy(false); }
  };
  return (
    <Dialog wide keepOpen title={judge.id ? `${judge.name}, new version` : 'Create a judge'} sub={judge.id ? `Saving adds a version after v${judge.version}. Past experiments keep the one they used.` : 'A judge decides how evidence is inspected. The task decides what counts as success.'} onClose={onClose} onSubmit={save}
      footer={<><Button onClick={onClose}>Cancel</Button><Button type="submit" variant="primary" icon={Save} busy={busy}>{judge.id ? 'Save new version' : 'Save judge'}</Button></>}>
      {problem && <Notice tone="fail">{problem}</Notice>}
      <Segmented block label="Kind of judge" items={[{ id: 'state', label: 'State checks' }, { id: 'vlm', label: 'VLM judge' }]} value={kind} onChange={next => { setKind(next); if (next === 'state' && !tools.includes('inspect_state')) setTools([...tools, 'inspect_state']); }} />
      <div className="form-grid">
        <Field label="Name"><input required maxLength={100} value={name} onChange={event => setName(event.target.value)} /></Field>
        {kind === 'vlm' && <Field label="Connection"><select value={provider} onChange={event => { setProvider(event.target.value as 'codex' | 'openai'); if (event.target.value === 'codex') setModel(CODEX_MODEL); }}><option value="codex">Codex subscription</option><option value="openai">External VLM endpoint</option></select></Field>}
        {kind === 'vlm' && <Field label="Model"><input required disabled={provider === 'codex'} placeholder="Model your endpoint serves" value={model} onChange={event => setModel(event.target.value)} maxLength={150} /></Field>}
      </div>
      {kind === 'vlm' && (provider === 'codex' ? <p className="hint">Uses the Codex login saved on the backend machine, with GPT-6 Astra.</p> : !connected && <Notice tone="warn">You can save this judge now. Connect <code>STUDIO_JUDGE_ENDPOINT</code> before evaluating with it.</Notice>)}
      <Field label="Rubric (Markdown)" hint={kind === 'state' ? 'State checks use fixed task measurements. The rubric becomes instructions only for a VLM judge.' : undefined}><textarea className="mono" required minLength={10} maxLength={16000} rows={13} value={rubric} onChange={event => setRubric(event.target.value)} spellCheck={false} /></Field>
      <fieldset style={{ border: 0, padding: 0, margin: 0 }} className="stack tight"><legend className="field-label" style={{ marginBottom: 8 }}>Evidence it may use</legend>
        {([['inspect_state', 'Recorded simulator state'], ['replay_frames', 'Rendered camera frames']] as const).map(([tool, label]) => <Checkbox key={tool} checked={tools.includes(tool)} disabled={kind === 'state' && tool === 'inspect_state'} onChange={() => setTools(tools.includes(tool) ? tools.filter(item => item !== tool) : [...tools, tool])}>{label} <code className="muted">{tool}</code></Checkbox>)}
      </fieldset>
      <Checkbox checked={review} onChange={setReview}>Ask for human review on every attempt</Checkbox>
    </Dialog>
  );
}
