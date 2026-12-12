/** Pick the code-native scene whose controller will teach. Moving through the list does not select: a selection starts a scene check. */
import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { RefreshCw } from 'lucide-react';
import { Badge, Button, Empty, IconButton, SearchInput, cx } from '../../ui';
import { embodimentName } from '../../ui/format';
import type { CodeSceneOption } from '../../types';
import { to } from '../../shell/router';
import { ownChecksFailed, revisionOf, sceneDate } from '../../studio/teacher';

function SceneLine({ scene }: { scene: CodeSceneOption }) {
  return (
    <>
      <span className="row"><strong className="truncate">{scene.name}</strong>{ownChecksFailed(scene) && <Badge tone="warn">own checks: {scene.verification_status}</Badge>}{scene.checks_changed && <Badge tone="warn">task checks changed</Badge>}</span>
      <span className="small muted">{[revisionOf(scene), embodimentName(scene.embodiment), sceneDate(scene)].filter(Boolean).join(', ')}{!scene.selectable && <span className="tc-reason">. {scene.reason || 'Cannot be used'}</span>}</span>
    </>
  );
}

export function ScenePicker({ scenes, selected, onSelect, onReload }: { scenes: CodeSceneOption[]; selected?: CodeSceneOption; onSelect: (id: string) => void; onReload: () => void }) {
  const [open, setOpen] = useState(!selected);
  const [query, setQuery] = useState('');
  const [at, setAt] = useState(0);
  const id = useId(), box = useRef<HTMLDivElement>(null);
  useEffect(() => { setOpen(!selected); }, [selected?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  const found = useMemo(() => { const words = query.toLowerCase().split(/\s+/).filter(Boolean); return scenes.filter(scene => { const text = `${scene.name} ${embodimentName(scene.embodiment)} ${scene.outcome_ids.join(' ')}`.toLowerCase(); return words.every(word => text.includes(word)); }); }, [scenes, query]);
  const active = Math.min(at, found.length - 1);
  useEffect(() => { box.current?.querySelector('[data-active]')?.scrollIntoView({ block: 'nearest' }); }, [active]);
  if (selected && !open) return <div className="tc-picked"><div className="grow"><SceneLine scene={selected} /></div><a className="small" href={to('build', selected.id)}>Open</a><Button size="sm" onClick={() => setOpen(true)}>Change scene</Button></div>;
  const choose = (scene?: CodeSceneOption) => { if (!scene?.selectable) return; onSelect(scene.id); setOpen(false); };
  const keys = (event: KeyboardEvent) => {
    const step = { ArrowDown: 1, ArrowUp: -1, PageDown: 5, PageUp: -5 }[event.key];
    if (step) { event.preventDefault(); setAt(Math.max(0, Math.min(found.length - 1, active + step))); }
    else if (event.key === 'Enter' || (event.key === ' ' && event.target === box.current)) { event.preventDefault(); choose(found[active]); }
    else if (event.key === 'Escape' && selected) setOpen(false);
  };
  return (
    <div className="stack tight" onKeyDown={keys}>
      <div className="row"><div className="grow"><SearchInput label="Search scenes" placeholder={`Search ${scenes.length} code scenes`} value={query} onChange={next => { setQuery(next); setAt(0); }} /></div><IconButton icon={RefreshCw} label="Refresh scenes" onClick={onReload} />{selected && <Button size="sm" variant="ghost" onClick={() => setOpen(false)}>Keep selection</Button>}</div>
      {found.length ? <div ref={box} className="tc-scenes" role="listbox" aria-label="Code scenes" tabIndex={0} aria-activedescendant={`${id}-${active}`}>{found.map((scene, index) => (
        <div key={scene.id} id={`${id}-${index}`} role="option" aria-selected={scene.id === selected?.id} aria-disabled={!scene.selectable} data-active={index === active || undefined} className={cx('tc-scene', !scene.selectable && 'off')} onClick={() => { setAt(index); choose(scene); }}><SceneLine scene={scene} /></div>
      ))}</div> : <Empty compact title={scenes.length ? 'No scene matches' : 'No code scenes yet'}>{scenes.length ? 'Try a shorter search.' : 'Author one in Scene builder, or add an example below.'}</Empty>}
    </div>
  );
}
