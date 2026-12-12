/** The scene's source: its Python and MJCF program, or the resolved specification of a tabletop scene. */
import { useMemo, useRef, useState } from 'react';
import { Check, Code2, Copy, Play, RotateCcw } from 'lucide-react';
import { Badge, Button, Empty, Notice } from '../../ui';
import { integer } from '../../ui/format';
import { isGeneralEmbodiment } from './scene';
import type { SceneStudio } from './useSceneStudio';

export const sourceKind = (s: Pick<SceneStudio, 'current' | 'usesCode'>): 'code' | 'spec' => ((s.current ? s.current.builder === 'code' : s.usesCode) ? 'code' : 'spec');

export function SourcePane({ studio: s, draft, onDraft, onRan }: { studio: SceneStudio; draft?: string; onDraft: (text: string | undefined) => void; onRan: () => void }) {
  const kind = sourceKind(s);
  const saved = useMemo(() => (kind === 'code' ? s.current?.spec?.code ?? '' : s.current?.spec ? JSON.stringify(s.current.spec, null, 2) : ''), [kind, s.current?.id, s.current?.status, s.current?.spec]); // eslint-disable-line react-hooks/exhaustive-deps
  const text = draft ?? saved;
  const [copied, setCopied] = useState(false);
  if (!saved) return <Empty icon={Code2} title={kind === 'code' ? 'No code yet' : 'No specification yet'} action={!s.current && <Button disabled={s.blocked} busy={s.busy === 'template'} onClick={() => void s.template(true, 'franka-freeform-v1')}>Open the Franka example</Button>}>{s.running ? 'The program appears here when the build finishes.' : s.current ? 'This request has not produced a scene. Send it, or open another scene.' : 'Describe a scene, or open an example to read and edit its program.'}</Empty>;
  // Worlds made in the older general format are described by a specification the server only accepts from its own builder.
  const readOnly = kind === 'spec' && isGeneralEmbodiment(s.current?.embodiment);
  const edited = text !== saved, running = s.busy === 'run-code' || s.busy === 'source';
  const run = async () => { if (kind === 'code' ? await s.runCode(text) : await s.applySpec(text)) { onDraft(undefined); onRan(); } };
  return (
    <div className="bl-source">
      <header>
        <div className="grow"><strong>{kind === 'code' ? 'Scene program' : 'Scene specification'}</strong><p>{kind === 'code' ? 'Python and MJCF. Running it saves a revision.' : readOnly ? 'Read only. Use the object controls, or ask the model for a change.' : 'Applying it saves a new MuJoCo revision.'}</p></div>
        {edited && <Badge tone="warn">Edited</Badge>}
        <Button size="sm" icon={copied ? Check : Copy} onClick={() => navigator.clipboard?.writeText(text).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1400); }).catch(() => {})}>{copied ? 'Copied' : 'Copy'}</Button>
        {edited && <Button size="sm" icon={RotateCcw} disabled={running} onClick={() => { onDraft(undefined); s.setCodeError(''); }}>Undo edits</Button>}
        {!readOnly && <Button size="sm" icon={Play} busy={running} disabled={s.blocked || (kind === 'code' ? text.trim().length < 20 : !text.trim())} onClick={() => void run()}>{kind === 'code' ? 'Run in MuJoCo' : 'Apply and simulate'}</Button>}
      </header>
      {s.codeError && kind === 'code' && <div className="bl-source-error"><Notice tone="fail" title="The program did not run." onDismiss={() => s.setCodeError('')}><pre>{s.codeError}</pre></Notice></div>}
      <Editor label={kind === 'code' ? 'Scene program in Python and MJCF' : 'Scene specification, JSON'} language={kind === 'code' ? 'python' : 'json'} value={text} readOnly={readOnly || running} onChange={next => onDraft(next === saved ? undefined : next)} />
      <footer className="num"><span>{integer(text.split('\n').length)} lines</span><span>{integer(text.length)} characters</span></footer>
    </div>
  );
}

/** A plain text area over a coloured copy of the same text. Both use the same metrics, so typing stays native. */
function Editor({ label, language, value, readOnly, onChange }: { label: string; language: 'python' | 'json'; value: string; readOnly: boolean; onChange: (next: string) => void }) {
  const area = useRef<HTMLTextAreaElement>(null);
  const parts = useMemo(() => tokens(value, language), [value, language]);
  const lines = useMemo(() => Array.from({ length: value.split('\n').length }, (_, index) => index + 1).join('\n'), [value]);
  return (
    <div className="bl-editor">
      <div className="bl-lines" aria-hidden>{lines}</div>
      <div className="bl-sheet">
        <pre aria-hidden>{parts.map((part, index) => (part.kind ? <span key={index} className={'tk-' + part.kind}>{part.text}</span> : part.text))}{'\n'}</pre>
        <textarea ref={area} aria-label={label} spellCheck={false} autoCapitalize="off" autoCorrect="off" wrap="off" value={value} readOnly={readOnly} onChange={event => onChange(event.target.value)} />
      </div>
    </div>
  );
}

const PYTHON = /("""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$))|(#[^\n]*)|("(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?)|\b(def|return|if|elif|else|for|while|in|not|and|or|is|import|from|as|with|class|lambda|None|True|False|try|except|finally|raise|pass|break|continue|global|nonlocal|yield|assert|del)\b|\b(\d[\d_]*\.?\d*(?:[eE][+-]?\d+)?)\b/g;
const JSON_TEXT = /()()("(?:\\.|[^"\\\n])*"?)|\b(true|false|null)\b|(-?\b\d+\.?\d*(?:[eE][+-]?\d+)?)\b/g;
const KINDS = ['text', 'note', 'text', 'word', 'number'] as const;
function tokens(source: string, language: 'python' | 'json') {
  const parts: { text: string; kind?: (typeof KINDS)[number] }[] = [];
  let at = 0;
  for (const match of source.matchAll(language === 'python' ? PYTHON : JSON_TEXT)) {
    if (!match[0]) continue;
    if (match.index > at) parts.push({ text: source.slice(at, match.index) });
    parts.push({ text: match[0], kind: KINDS[match.slice(1).findIndex(Boolean)] });
    at = match.index + match[0].length;
  }
  if (at < source.length) parts.push({ text: source.slice(at) });
  return parts;
}
