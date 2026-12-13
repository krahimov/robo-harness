/** The next request: text, photos, the object it is about, and who will author it. */
import { useEffect, useRef, useState, type RefObject } from 'react';
import { ArrowUp, Camera, Loader2, MousePointer2, Paperclip, Square, X } from 'lucide-react';
import { IconButton, cx } from '../../ui';
import type { AuthorProvider, ReferenceImage, SceneEmbodiment } from '../../types';
import { connectionName, PROVIDERS, authorOption, robotChoices } from './scene';
import type { SceneStudio } from './useSceneStudio';

const PHOTO_TYPES = 'image/jpeg,image/png,image/webp';

export function Composer({ studio: s, input, onCamera, onSettings }: { studio: SceneStudio; input: RefObject<HTMLTextAreaElement | null>; onCamera: () => void; onSettings: () => void }) {
  const files = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  useEffect(() => { const box = input.current; if (!box) return; box.style.height = 'auto'; box.style.height = Math.min(190, Math.max(66, box.scrollHeight)) + 'px'; }, [s.prompt, input]);
  const photos = s.config.imageIds.map(id => s.references.find(photo => photo.id === id)).filter((photo): photo is ReferenceImage => !!photo);
  const connected = !!s.connection?.configured;
  const tooShort = s.prompt.trim().length < 3;
  const noBlender = !s.usesCode && s.config.builder === 'blender' && !s.author?.blender?.configured;
  const reason = s.running ? '' : s.author && !connected ? `${connectionName(s.config.provider)} is not connected` : noBlender ? 'Blender is not installed for this builder' : tooShort ? 'Type at least 3 characters' : '';
  const stuck = s.blocked || !connected || noBlender || tooShort;
  const full = photos.length >= (s.author?.max_images ?? 4);
  return (
    <div className="bl-compose">
      <div className={cx('bl-box', dragging && 'dragging')} onDragOver={event => { event.preventDefault(); if (!s.blocked) setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={event => { event.preventDefault(); setDragging(false); if (!s.blocked) void s.upload(Array.from(event.dataTransfer.files)); }}>
        {s.selected && <div className="bl-about"><MousePointer2 size={12} /><span className="truncate grow">About {s.selected.label}</span><IconButton size="sm" icon={X} label="Do not refer to this object" onClick={() => s.setSelectedId(null)} /></div>}
        {photos.length > 0 && <ul className="bl-attached">{photos.map(photo => <li key={photo.id}><img src={photo.url} alt={photo.name} title={photo.name} /><IconButton size="sm" icon={X} label={'Remove ' + photo.name} disabled={s.blocked} onClick={() => s.patchConfig({ imageIds: s.config.imageIds.filter(id => id !== photo.id) })} /></li>)}</ul>}
        <textarea ref={input} aria-label="Message to the scene author" placeholder={s.parent ? 'Ask for a change to the robot, objects, physics or controller' : 'Describe the robot, the objects and what should happen'} value={s.prompt} maxLength={8000} readOnly={s.loading || !!s.busy} onChange={event => s.setPrompt(event.target.value)}
          onKeyDown={event => { if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing) return; event.preventDefault(); if (!stuck) void s.send(); }} />
        <div className="bl-tools">
          <IconButton icon={Paperclip} label={full ? 'Four photos are attached' : 'Attach photos'} disabled={s.blocked || full} onClick={() => files.current?.click()} />
          <IconButton icon={Camera} label="Take a photo" disabled={s.blocked || full} onClick={onCamera} />
          <select aria-label="Author model" disabled={s.blocked} value={s.config.provider} onChange={event => s.patchConfig({ provider: event.target.value as AuthorProvider })}>{PROVIDERS.map(id => <option key={id} value={id}>{authorOption(s.author, id).replace(/^Claude /, '')}</option>)}</select>
          <select aria-label="Robot" disabled={s.blocked} value={s.config.embodiment} onChange={event => s.patchConfig({ embodiment: event.target.value as SceneEmbodiment })}>{robotChoices(s.config).map(robot => <option key={robot.id} value={robot.id}>{robot.label}</option>)}</select>
          {s.running ? <button type="button" className="bl-send stop" aria-label="Stop this build" title="Stop this build" disabled={!!s.busy} onClick={() => void s.cancel()}><Square size={12} fill="currentColor" /></button>
            : <button type="button" className="bl-send" aria-label="Send to the scene author" title={reason || 'Send (Enter)'} disabled={stuck} onClick={() => void s.send()}>{s.busy === 'send' ? <Loader2 size={16} className="spin" /> : <ArrowUp size={17} />}</button>}
        </div>
      </div>
      <p className="bl-status" role="status">
        <span className={cx('dot', connected ? 'up' : s.author && 'down')} aria-hidden />
        {!s.author ? 'Checking the author connection…' : !connected ? <>{connectionName(s.config.provider)} is not connected. <button type="button" onClick={onSettings}>See connections</button></>
          : s.prompt.trim() && reason ? reason
          : s.running ? 'Building. You can open other scenes while it runs.'
          : s.current && !s.parent ? 'Another builder: this starts a new scene.'
          : <>{connectionName(s.config.provider)} connected<span className="muted">{s.parent && s.parent.status !== 'draft' ? 'Adds a revision' : 'Starts a new scene'}</span></>}
      </p>
      <input ref={files} type="file" hidden accept={PHOTO_TYPES} multiple onChange={event => { void s.upload(Array.from(event.target.files ?? [])); event.target.value = ''; }} />
    </div>
  );
}
export { PHOTO_TYPES };
