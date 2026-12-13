/** Scenes and revisions in this workspace, one search away from the conversation. */
import { useMemo, useState } from 'react';
import { ChevronDown, GitBranch, History } from 'lucide-react';
import { Badge, Empty, Popover, SearchInput } from '../../ui';
import { dateTime, embodimentName, plural } from '../../ui/format';
import { to } from '../../shell/router';
import { sceneState, type SceneRecord } from './scene';

export function SceneSwitcher({ scenes, currentId, disabled, onOpen }: { scenes: SceneRecord[]; currentId?: string; disabled: boolean; onOpen: (id: string) => void }) {
  return (
    <Popover label="Scenes and revisions" trigger={props => <button type="button" className="btn sm" {...props}><History size={13} />Scenes<span className="num muted">{scenes.length}</span><ChevronDown size={12} /></button>}>
      {close => <SceneList scenes={scenes} currentId={currentId} disabled={disabled} onOpen={id => { close(); onOpen(id); }} />}
    </Popover>
  );
}

function SceneList({ scenes, currentId, disabled, onOpen }: { scenes: SceneRecord[]; currentId?: string; disabled: boolean; onOpen: (id: string) => void }) {
  const [query, setQuery] = useState('');
  const found = useMemo(() => { const words = query.toLowerCase().split(/\s+/).filter(Boolean); return scenes.filter(scene => { const text = `${scene.name} ${embodimentName(scene.embodiment)} ${sceneState(scene).label}`.toLowerCase(); return words.every(word => text.includes(word)); }); }, [scenes, query]);
  return (
    <div className="bl-switch">
      {/* eslint-disable-next-line jsx-a11y/no-autofocus -- the popover was opened to find something */}
      <div ref={node => { if (node && !node.contains(document.activeElement)) node.querySelector('input')?.focus(); }}><SearchInput label="Find a scene" placeholder="Name, robot or result" value={query} onChange={setQuery} /></div>
      {found.length ? <ul className="bl-scenes">{found.map(scene => {
        const state = sceneState(scene);
        return <li key={scene.id}><button type="button" disabled={disabled} aria-current={scene.id === currentId ? 'true' : undefined} onClick={() => onOpen(scene.id)}>
          <span className="grow"><strong className="truncate">{scene.name}</strong><small>{scene.parent_id && <GitBranch size={11} aria-label="Revision" />}{scene.parent_id ? 'Revision' : 'Original'}, {dateTime(scene.created_at)}</small></span>
          <Badge tone={state.tone} dot>{state.label}</Badge>
        </button></li>;
      })}</ul> : <Empty compact title={scenes.length ? 'No scene matches' : 'No scenes yet'}>{scenes.length ? 'Try a shorter name.' : 'Scenes you build appear here.'}</Empty>}
      <div className="bl-switch-foot"><span className="muted">{query ? `${found.length} of ${plural(scenes.length, 'scene')}` : 'Newest first'}</span><a href={to('scenes')}>Open scene library</a></div>
    </div>
  );
}
