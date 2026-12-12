/** A rubric as readable text, and the difference between two rubrics. */
import { useMemo, type ReactNode } from 'react';
import { cx } from '../../ui';
import { plural } from '../../ui/format';
import { lineDiff } from './records';

const inline = (text: string) => text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g).map((part, index) => part.startsWith('`') && part.length > 2 ? <code key={index}>{part.slice(1, -1)}</code> : part.startsWith('**') && part.length > 4 ? <strong key={index}>{part.slice(2, -2)}</strong> : part);

/** Headings, lists and paragraphs. Anything else in the Markdown is shown as it was written. */
export function RubricText({ text }: { text: string }) {
  const blocks = useMemo(() => {
    const out: ReactNode[] = [];
    let items: string[] = [];
    const flush = () => { if (items.length) out.push(<ul key={out.length}>{items.map((item, index) => <li key={index}>{inline(item)}</li>)}</ul>); items = []; };
    for (const line of text.split('\n')) {
      const bullet = /^\s*[-*]\s+(.*)/.exec(line), heading = /^(#{1,4})\s+(.*)/.exec(line);
      if (bullet) { items.push(bullet[1]); continue; }
      flush();
      if (heading) out.push(heading[1].length === 1 ? <h3 key={out.length}>{inline(heading[2])}</h3> : <h4 key={out.length}>{inline(heading[2])}</h4>);
      else if (line.trim()) out.push(<p key={out.length}>{inline(line)}</p>);
    }
    flush();
    return out;
  }, [text]);
  return <div className="jd-rubric">{blocks}</div>;
}

export function RubricDiff({ before, after, label }: { before: string; after: string; label: string }) {
  const lines = useMemo(() => lineDiff(before, after), [before, after]);
  const added = lines.filter(line => line.kind === 'add').length, cut = lines.filter(line => line.kind === 'cut').length;
  return (
    <div className="stack tight">
      <p className="hint">{added || cut ? `${plural(added, 'line')} added, ${plural(cut, 'line')} removed.` : 'The two rubrics are the same.'}</p>
      <div className="jd-diff" role="group" aria-label={label} tabIndex={0}>
        {lines.map((line, index) => <div key={index} className={cx(line.kind)}><span>{line.kind === 'add' ? '+' : line.kind === 'cut' ? '−' : ''}</span>{line.kind !== 'same' && <span className="sr-only">{line.kind === 'add' ? 'Added: ' : 'Removed: '}</span>}<code>{line.text || ' '}</code></div>)}
      </div>
    </div>
  );
}
