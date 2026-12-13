/** How the stored records follow from each other, left to right. Lines are drawn from the laid-out boxes. */
import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { StatusGlyph, cx, statusLabel } from '../../ui';
import type { Lineage, LineageNode } from './evidence';

type Line = { key: string; path: string; lit: boolean };

export function LineagePicture({ lineage, lit, number, onNumber }: { lineage: Lineage; lit: Set<string>; number: number | null; onNumber: (index: number) => void }) {
  const root = useRef<HTMLDivElement>(null);
  const [lines, setLines] = useState<Line[]>([]);
  const marked = useMemo(() => {
    const ids = new Set<string>();
    for (const column of lineage.columns) for (const cell of column.cells) for (const node of cell.nodes) if (lit.has(node.id) || node.number === number || node.rows?.some(row => lit.has(row.id))) ids.add(node.id);
    return ids;
  }, [lineage, lit, number]);
  useLayoutEffect(() => {
    const box = root.current!;
    const draw = () => {
      const origin = box.getBoundingClientRect();
      const at = new Map([...box.querySelectorAll<HTMLElement>('[data-node]')].map(element => [element.dataset.node!, element.getBoundingClientRect()]));
      setLines(lineage.edges.flatMap(([from, to]) => {
        const a = at.get(from), b = at.get(to);
        if (!a || !b || b.left <= a.right) return [];
        const x1 = a.right - origin.left, y1 = a.top + a.height / 2 - origin.top, x2 = b.left - origin.left, y2 = b.top + b.height / 2 - origin.top;
        const bend = Math.min(22, (x2 - x1) / 2); // turn in the gap next to the target, so a long line stays level until then
        return [{ key: from + to, path: `M${x1} ${y1}C${x1 + bend} ${y1} ${x1 + bend} ${y2} ${x1 + bend * 2} ${y2}H${x2}`, lit: marked.has(from) && marked.has(to) }];
      }));
    };
    draw();
    const watch = new ResizeObserver(draw);
    watch.observe(box);
    return () => watch.disconnect();
  }, [lineage, marked]);
  return (
    <div className="rl" ref={root} style={{ gridTemplateColumns: lineage.columns.map((_, index) => (index === lineage.columns.length - 1 ? 'minmax(0, 1.15fr)' : 'minmax(0, 1fr)')).join(' ') }}>
      <svg aria-hidden>{[...lines].sort((a, b) => Number(a.lit) - Number(b.lit)).map(line => <path key={line.key} d={line.path} className={line.lit ? 'lit' : undefined} />)}</svg>
      {lineage.columns.map((column, index) => [
        <h3 key={column.title} style={{ gridColumn: index + 1, gridRow: 1 }}>{column.title}</h3>,
        ...column.cells.map(cell => <div key={column.title + cell.row} className="rl-cell" style={{ gridColumn: index + 1, gridRow: `${cell.row + 1} / span ${cell.span}` }}>{cell.nodes.map(node => <Box key={node.id} node={node} lit={marked.has(node.id)} rows={lit} pressed={node.number === number} onNumber={onNumber} />)}</div>),
      ])}
    </div>
  );
}

function Box({ node, lit, rows, pressed, onNumber }: { node: LineageNode; lit: boolean; rows: Set<string>; pressed: boolean; onNumber: (index: number) => void }) {
  const className = cx('rl-node', lit && 'lit', node.current && 'current', node.ghost && 'ghost', node.rows && 'group', node.who && 'tone-' + node.who);
  const body = <>
    <span className="rl-role">{node.who && <i className="key-dot" />}{node.role}</span>
    {node.label && <strong className={node.number === undefined ? undefined : 'num'} title={node.label}>{node.label}</strong>}
    {node.meta && <span className="num rl-meta">{node.meta}</span>}
  </>;
  if (node.number !== undefined) return <button type="button" data-node={node.id} className={className} aria-pressed={pressed} onClick={() => onNumber(node.number!)}>{body}</button>;
  if (node.rows) return <div data-node={node.id} className={className}>{body}<ul className={cx(node.rows.length > 12 && 'two')}>{node.rows.map(row => {
    const line = <><StatusGlyph status={row.status} size={14} /><span className="truncate" title={row.name}>{row.name}</span><span className="rl-state">{statusLabel(row.status)}</span></>;
    return <li key={row.id} className={cx(rows.has(row.id) && 'lit')}>{row.href ? <a href={row.href} title="Open this attempt in the Workspace">{line}</a> : line}</li>;
  })}</ul></div>;
  return node.href ? <a data-node={node.id} className={className} href={node.href}>{body}</a> : <div data-node={node.id} className={className}>{body}</div>;
}
