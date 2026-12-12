import { Badge, Dialog } from '../ui';
import type { TaskSpec } from '../types';

/** The task's requirements. A judge reads evidence against them and cannot change them. */
export function TaskSpecDialog({ task, onClose }: { task: TaskSpec; onClose: () => void }) {
  return (
    <Dialog title={task.name} sub={`Task specification, version ${task.version || 1}`} onClose={onClose}>
      <p className="soft">{task.description}</p>
      <ul className="list" style={{ border: '1px solid var(--line)', borderRadius: 10 }}>
        {task.requirements.map(requirement => <li key={requirement.id} style={{ padding: '11px 14px', borderBottom: '1px solid var(--line)' }}><div className="row between"><strong>{requirement.label}</strong><Badge outline>{requirement.required ? 'required' : 'optional'}</Badge></div><p className="hint">{requirement.definition}</p></li>)}
      </ul>
      <p className="hint">Placement bounds follow the current scene. Every required outcome must pass, an unknown outcome needs review, and the judge’s rubric cannot change these requirements.</p>
    </Dialog>
  );
}
