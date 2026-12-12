/** ⌘K: jump to any screen, scene, run, checkpoint or judge by name. */
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Search } from 'lucide-react';
import { StatusBadge, cx } from '../ui';
import { dateTime } from '../ui/format';
import { useLoad, type RunRow } from '../studio/records';
import { useRecords } from '../studio/store';
import { NAV } from './nav';
import { recordHref, to } from './router';

type Entry = { key: string; label: string; group: string; href: string; meta?: string; status?: string };
const KIND: Record<string, string> = { experiment: 'Experiment', comparison: 'Comparison', 'teacher-student': 'Teacher → Student', scene: 'Scene', study: 'Study' };

export function CommandMenu({ onClose }: { onClose: () => void }) {
  const data = useRecords();
  const { value: runs } = useLoad<RunRow[]>('/runs');
  const [query, setQuery] = useState('');
  const [at, setAt] = useState(0);
  const dialog = useRef<HTMLDialogElement>(null);
  useLayoutEffect(() => { const element = dialog.current!; element.showModal(); return () => element.close(); }, []);
  const entries = useMemo<Entry[]>(() => [
    ...NAV.flatMap(group => group.items.map(item => ({ key: 'go-' + item.id, label: item.label, group: group.area, href: to(item.id) }))),
    ...data.demos.map(demo => ({ key: demo.id, label: demo.name, group: 'Demonstration', href: to('demonstrations', demo.id), meta: dateTime(demo.created_at) })),
    ...data.judges.map(judge => ({ key: judge.id, label: `${judge.name} v${judge.version}`, group: 'Judge', href: to('judges', judge.id) })),
    ...(runs ?? []).map(run => ({ key: run.id, label: run.name, group: KIND[run.kind] ?? run.kind, href: recordHref(run.kind, run.id) ?? to('runs'), meta: dateTime(run.created_at), status: run.status })),
  ], [data, runs]);
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const matches = entries.filter(entry => { const text = `${entry.label} ${entry.group} ${entry.key}`.toLowerCase(); return words.every(word => text.includes(word)); });
  const shown = matches.slice(0, 40);
  const open = (entry?: Entry) => { if (!entry) return; location.hash = entry.href; onClose(); };
  useEffect(() => { document.getElementById('find-' + at)?.scrollIntoView({ block: 'nearest' }); }, [at]);
  return (
    <dialog ref={dialog} className="find" aria-label="Find a screen or record" onCancel={event => { event.preventDefault(); onClose(); }} onMouseDown={event => { if (event.target === dialog.current) onClose(); }}>
      <div className="find-input"><Search size={16} /><input autoFocus role="combobox" aria-expanded aria-controls="find-list" aria-activedescendant={shown.length ? 'find-' + at : undefined} placeholder="Screen, scene, run, checkpoint, record id…" value={query}
        onChange={event => { setQuery(event.target.value); setAt(0); }}
        onKeyDown={event => {
          if (event.key === 'ArrowDown' || event.key === 'ArrowUp') { event.preventDefault(); setAt(value => Math.max(0, Math.min(shown.length - 1, value + (event.key === 'ArrowDown' ? 1 : -1)))); }
          else if (event.key === 'Enter') { event.preventDefault(); open(shown[at]); }
        }} /></div>
      <ul id="find-list" role="listbox" aria-label="Results">
        {shown.map((entry, index) => <li key={entry.key} id={'find-' + index} role="option" aria-selected={index === at} className={cx(index === at && 'on')} onMouseMove={() => setAt(index)} onClick={() => open(entry)}><span className="truncate">{entry.label}</span>{entry.status && entry.status !== 'ready' && entry.status !== 'completed' && <StatusBadge status={entry.status} />}<small>{entry.group}{entry.meta && ` · ${entry.meta}`}</small></li>)}
        {!shown.length && <li className="none">Nothing matches “{query}”.</li>}
      </ul>
      <div className="find-foot"><span><kbd>↑</kbd><kbd>↓</kbd> move</span><span><kbd>↵</kbd> open</span><span><kbd>esc</kbd> close</span>{matches.length > shown.length && <span className="right">First {shown.length} of {matches.length}</span>}</div>
    </dialog>
  );
}
