/** Objects that can be moved or resized directly. Each change is a new revision that is simulated again. */
import { useEffect, useState } from 'react';
import { Code2, LockKeyhole, MessageSquare, Plus, X } from 'lucide-react';
import { Badge, Button, Empty, IconButton, cx } from '../../ui';
import { plural } from '../../ui/format';
import type { EditableSceneObject } from '../../workbench/Stage';
import type { SceneStudio } from './useSceneStudio';

const AXES = ['X', 'Y', 'Z'];
const swatch = (color?: number[] | null) => (color ? `rgb(${color.slice(0, 3).map(part => Math.round(part * 255)).join(' ')})` : 'var(--ink-4)');

export function ObjectsPanel({ studio: s, onEdit, onAsk, onCode }: { studio: SceneStudio; onEdit: () => void; onAsk: () => void; onCode: () => void }) {
  const [adding, setAdding] = useState(false);
  const code = s.current?.builder === 'code';
  if (!s.current || (!s.ready && !s.objects.length)) return <Empty compact title="No objects yet">Objects appear here after the scene is built.</Empty>;
  if (!s.objects.length) return (
    <Empty compact title={code ? 'This scene is a program' : 'Nothing to edit directly'} action={<div className="row wrap" style={{ justifyContent: 'center' }}>{code && <Button size="sm" icon={Code2} onClick={onCode}>Open the code</Button>}<Button size="sm" icon={MessageSquare} onClick={onAsk}>Ask for a change</Button></div>}>
      {code ? 'Its objects are defined in code, so they are changed in the code or by asking the model.' : s.constraints[0] ?? 'Ask the model for a change instead.'}
    </Empty>
  );
  return (
    <div className="bl-objects">
      <section className="bl-section">
        <header><h3>{plural(s.objects.length, 'object')}</h3>{s.components.length > 0 && <Button size="sm" icon={adding ? X : Plus} disabled={!s.ready || s.blocked} aria-expanded={adding} onClick={() => setAdding(!adding)}>{adding ? 'Close' : 'Add a part'}</Button>}</header>
        {adding && <ul className="bl-examples">{s.components.map(item => { const reason = typeof item.constraint === 'string' ? item.constraint : ''; return <li key={item.id}><button type="button" disabled={s.blocked || item.available === false} onClick={() => { void s.insertComponent(item.id); setAdding(false); }}><span className="grow"><strong>{item.label ?? item.name ?? item.id}</strong><small>{reason || item.description}</small></span><Plus size={14} /></button></li>; })}</ul>}
        <ul className="bl-list">{s.objects.map(item => <li key={item.id}><button type="button" aria-pressed={item.id === s.selectedId} disabled={s.blocked} onClick={() => { s.setSelectedId(item.id); onEdit(); }}><span className="key-dot" style={{ background: swatch(item.color) }} /><span className="truncate grow">{item.label}</span><small>{item.kind.replaceAll('_', ' ')}</small>{!item.editable && <LockKeyhole size={12} aria-label="Fixed" />}</button></li>)}</ul>
      </section>
      {s.selected ? <Properties key={s.selected.id} object={s.selected} blocked={s.blocked} busy={s.busy === 'edit'} onClose={() => s.setSelectedId(null)} onApply={changes => void s.editObject(s.selected!.id, changes)} onAsk={onAsk} />
        : <p className="hint bl-pad">Choose an object here or in the picture. Drag its arrows, type a position, or ask the model about it.</p>}
    </div>
  );
}

function Properties({ object, blocked, busy, onClose, onApply, onAsk }: { object: EditableSceneObject; blocked: boolean; busy: boolean; onClose: () => void; onApply: (changes: { position?: number[]; size?: number[] }) => void; onAsk: () => void }) {
  const [position, setPosition] = useState(object.position.map(String));
  const [size, setSize] = useState(object.size.map(value => String(value * 2)));
  const [touched, setTouched] = useState({ position: false, size: false });
  useEffect(() => { setPosition(object.position.map(String)); setSize(object.size.map(value => String(value * 2))); setTouched({ position: false, size: false }); }, [object]);
  const allowed = object.position_axes ?? [0, 1, 2];
  const valid = position.every(value => value.trim() !== '' && Number.isFinite(Number(value))) && size.every(value => value.trim() !== '' && Number(value) > 0);
  const changed = position.some((value, index) => Math.abs(Number(value) - object.position[index]) > 1e-6) || size.some((value, index) => Math.abs(Number(value) / 2 - object.size[index]) > 1e-6);
  const set = (which: 'position' | 'size', index: number, next: string) => { setTouched(current => ({ ...current, [which]: true })); (which === 'position' ? setPosition : setSize)(current => current.map((value, other) => (other === index ? next : value))); };
  const row = (which: 'position' | 'size', values: string[], open: (index: number) => boolean) => <div className="bl-xyz">{AXES.map((axis, index) => <label key={axis} className={cx('axis-' + axis.toLowerCase(), !open(index) && 'off')}><span>{axis}</span><input type="number" step={0.01} min={which === 'size' ? 0.01 : undefined} aria-label={`${object.label} ${which} ${axis}, metres`} value={values[index]} disabled={blocked || !open(index)} onChange={event => set(which, index, event.target.value)} /></label>)}</div>;
  return (
    <form noValidate className="bl-section" aria-label={`Properties of ${object.label}`} onSubmit={event => { event.preventDefault(); if (!blocked && object.editable && valid && changed) onApply({ ...(touched.position && { position: position.map(Number) }), ...(object.dimensions_editable && touched.size && { size: size.map(value => Number(value) / 2) }) }); }}>
      <header><h3>{object.label}</h3><Badge outline>{object.editable ? object.kind.replaceAll('_', ' ') : 'fixed'}</Badge><IconButton size="sm" icon={X} label="Deselect object" onClick={onClose} /></header>
      <div className="stack tight"><div className="field-label">Position, centre<span className="unit">m</span></div>{row('position', position, index => object.editable && allowed.includes(index))}</div>
      {object.dimensions_editable && <div className="stack tight"><div className="field-label">Size, edge to edge<span className="unit">m</span></div>{row('size', size, () => object.editable)}</div>}
      {!!object.constraints?.length && <p className="hint">{object.constraints.join(' ')}</p>}
      <div className="row wrap"><Button size="sm" type="submit" busy={busy} disabled={blocked || !object.editable || !valid || !changed}>Apply and simulate</Button><Button size="sm" variant="ghost" icon={MessageSquare} disabled={blocked} onClick={onAsk}>Ask about this</Button></div>
      <p className="hint">Applying makes a new revision and simulates it again. A valid change can still fail its checks.</p>
    </form>
  );
}
