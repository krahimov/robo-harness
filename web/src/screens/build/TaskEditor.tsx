/** Save a changed task as a new version. Recordings keep the version they were made with. */
import { useState } from 'react';
import { Save } from 'lucide-react';
import { Button, Dialog, Field, Notice } from '../../ui';
import { api, type TaskSpec } from '../../types';

const parse = (text: string, name: string) => { try { return JSON.parse(text) as unknown; } catch (reason) { throw new Error(`${name} is not valid JSON. ${(reason as Error).message}`); } };

export function TaskEditor({ task, onClose, onSave }: { task: TaskSpec; onClose: () => void; onSave: (task: TaskSpec) => void }) {
  const [name, setName] = useState(task.name);
  const [description, setDescription] = useState(task.description);
  const [requirements, setRequirements] = useState(JSON.stringify(task.requirements, null, 2));
  const [operations, setOperations] = useState(JSON.stringify(task.operations ?? [], null, 2));
  const [problem, setProblem] = useState('');
  const [saving, setSaving] = useState(false);
  async function save() {
    setSaving(true); setProblem('');
    try { onSave(await api<TaskSpec>('/tasks', { name, description, requirements: parse(requirements, 'Outcome checks'), operations: parse(operations, 'Teacher operations'), parent_id: task.id })); } catch (reason) { setProblem((reason as Error).message); setSaving(false); }
  }
  return (
    <Dialog wide keepOpen title="New task version" sub="You own these success criteria. The scene author and the judge cannot edit them. Existing recordings keep the previous version." onClose={() => { if (!saving) onClose(); }} onSubmit={() => void save()}
      footer={<><Button disabled={saving} onClick={onClose}>Cancel</Button><Button type="submit" variant="primary" icon={Save} busy={saving} disabled={!name.trim() || !description.trim()}>Save task version</Button></>}>
      {problem && <Notice tone="fail">{problem}</Notice>}
      <Field label="Task name"><input value={name} maxLength={100} disabled={saving} onChange={event => setName(event.target.value)} /></Field>
      <Field label="What should happen"><textarea value={description} maxLength={3000} rows={3} disabled={saving} onChange={event => setDescription(event.target.value)} /></Field>
      <Field label="Outcome checks, JSON" hint="Object IDs, numerical regions and thresholds. Unsupported fields are rejected."><textarea className="bl-json" spellCheck={false} value={requirements} rows={12} disabled={saving} onChange={event => setRequirements(event.target.value)} /></Field>
      <Field label="Teacher operations, JSON" hint="Up to two transfers in sequence, or one lift and hold."><textarea className="bl-json" spellCheck={false} value={operations} rows={6} disabled={saving} onChange={event => setOperations(event.target.value)} /></Field>
    </Dialog>
  );
}
