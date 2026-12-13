import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import {
  ArrowUpRight,
  BookOpen,
  Box,
  Boxes,
  ChevronRight,
  CircleDot,
  Columns2,
  FlaskConical,
  GraduationCap,
  Layers,
  Menu,
  PanelLeft,
  Plug,
  Search,
  ShieldCheck,
  X,
} from 'lucide-react';
import type { Bootstrap } from './types';

const pages = [
  { id: 'builder', label: 'Scene builder', group: 'Authoring', icon: Boxes },
  { id: 'workspace', label: 'Workspace', group: 'Authoring', icon: Box },
  { id: 'library', label: 'Demonstrations', group: 'Learning', icon: Layers },
  { id: 'teacher', label: 'Teacher → Student', group: 'Learning', icon: GraduationCap },
  { id: 'experiments', label: 'Experiments', group: 'Evaluation', icon: FlaskConical },
  { id: 'judges', label: 'Judges', group: 'Evaluation', icon: ShieldCheck },
  { id: 'comparisons', label: 'Compare context', group: 'Evaluation', icon: Columns2 },
  { id: 'adapters', label: 'Adapters', group: 'System', icon: Plug },
] as const;
export type Tab = (typeof pages)[number]['id'];
export const currentPage = () => pages.find((p) => p.id === location.hash.slice(1))?.id ?? 'builder';

const Tools = createContext<HTMLElement | null>(null);
export function PageActions({ children }: { children: ReactNode }) {
  const target = useContext(Tools);
  return target && createPortal(children, target);
}
export function Badge({ value, children }: { value: string; children?: ReactNode }) {
  return <span className={'badge ' + value}>{children ?? value.replaceAll('_', ' ')}</span>;
}
export function Card({
  title,
  actions,
  children,
  className = '',
}: {
  title?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={'card ' + className}>
      {title && (
        <div className="panel-top">
          <h2>{title}</h2>
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}
export function Stats({ items }: { items: [string, ReactNode, ReactNode?][] }) {
  return (
    <dl className="stats">
      {items.map(([name, value, note]) => (
        <div key={name}>
          <dt>{name}</dt>
          <dd>{value}</dd>
          {note && <small>{note}</small>}
        </div>
      ))}
    </dl>
  );
}
export function Switch<T extends string>({
  label,
  value,
  options,
  onChange,
  underline = false,
}: {
  label: string;
  value: T;
  options: readonly (readonly [T, ReactNode])[];
  onChange: (v: T) => void;
  underline?: boolean;
}) {
  return (
    <div className={underline ? 'tabs' : 'switch'} role="group" aria-label={label}>
      {options.map(([id, text]) => (
        <button key={id} aria-pressed={id === value} onClick={() => onChange(id)}>
          {text}
        </button>
      ))}
    </div>
  );
}
export function Source({ href, id, label = 'Source' }: { href: string; id: string; label?: string }) {
  return (
    <a className="source" href={'/api/' + href + '/' + id} target="_blank" rel="noreferrer" title={label + ' · ' + id}>
      {label} <code>{id.slice(0, 8)}</code>
      <ArrowUpRight size={12} />
    </a>
  );
}
export function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="empty-state">
      <CircleDot size={20} />
      <p>{children}</p>
    </div>
  );
}
export function ErrorMessage({ message, onDismiss }: { message: string; onDismiss?: () => void }) {
  return (
    <div className="inline-error" role="alert">
      {message}
      {onDismiss && (
        <button className="icon-button" aria-label="Dismiss error" onClick={onDismiss}>
          <X size={15} />
        </button>
      )}
    </div>
  );
}

type ShellProps = { tab: Tab; go: (key: Tab) => void; data?: Bootstrap; contextCount: number; children: ReactNode };
export function Studio({ tab, go, data, contextCount, children }: ShellProps) {
  const [actions, setActions] = useState<HTMLDivElement | null>(null);
  const [collapsed, setCollapsed] = useState(false);
  const [query, setQuery] = useState('');
  const picker = useRef<HTMLDialogElement>(null);
  const active = pages.find((p) => p.id === tab)!;
  const matches = pages.filter((p) => (p.group + ' ' + p.label).toLowerCase().includes(query.trim().toLowerCase()));
  const openPicker = () => {
    setQuery('');
    picker.current?.showModal();
  };
  const navigate = (id: Tab) => {
    picker.current?.close();
    go(id);
    window.scrollTo(0, 0);
  };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k' && !document.querySelector('dialog[open]')) {
        e.preventDefault();
        openPicker();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
  useEffect(() => {
    document.title = active.label + ' · Robot Harness Studio';
    window.scrollTo(0, 0);
  }, [active]);
  return (
    <div className={'app-shell page-' + tab + (collapsed ? ' collapsed' : '')}>
      <aside className="sidebar">
        <button className="brand" onClick={() => navigate('workspace')} title="Robot Harness Studio">
          <img src="/favicon.svg" width="32" height="32" alt="" />
          <span>
            Robot Harness<small>Studio</small>
          </span>
        </button>
        <button className="quick" aria-label="Jump to screen" onClick={openPicker} title="Jump to a screen">
          <Search size={15} />
          <span>Jump to…</span>
          <kbd>⌘ K</kbd>
        </button>
        <nav aria-label="Studio">
          {pages.map((p, i) => (
            <div key={p.id}>
              {p.group !== pages[i - 1]?.group && <div className="nav-label">{p.group}</div>}
              <button
                title={p.label}
                aria-label={p.label}
                aria-current={tab === p.id ? 'page' : undefined}
                className="nav-item"
                onClick={() => navigate(p.id)}
              >
                <p.icon size={16} />
                <span>{p.label}</span>
                {data && (p.id === 'library' || p.id === 'experiments') && (
                  <small>{p.id === 'library' ? data.demos.length : data.experiments.length}</small>
                )}
              </button>
            </div>
          ))}
        </nav>
        <a
          href="/docs"
          title="API reference"
          className="docs"
          aria-label="API reference"
          target="_blank"
          rel="noreferrer"
        >
          <BookOpen size={16} />
          <span>API reference</span>
          <ArrowUpRight size={14} />
        </a>
      </aside>
      <main>
        <header className="topbar">
          <div className="crumb">
            <button
              className="icon-button collapse"
              title="Toggle sidebar"
              aria-label="Toggle sidebar"
              aria-expanded={!collapsed}
              onClick={() => setCollapsed(!collapsed)}
            >
              <PanelLeft size={16} />
            </button>
            <button className="icon-button menu" onClick={openPicker} aria-label="Open navigation">
              <Menu size={18} />
            </button>
            <span>{active.group}</span>
            <ChevronRight size={14} />
            <h1>{active.label}</h1>
          </div>
          <div className="page-tools" ref={setActions} />
        </header>
        <div className="page">
          <Tools.Provider value={actions}>{children}</Tools.Provider>
        </div>
      </main>
      <footer className="status">
        <span>
          <i className={'dot ' + (data ? '' : 'idle')} />
          {data ? 'Local workspace' : 'Awaiting API'}
        </span>
        {data && (
          <>
            <span>
              Context <b>{contextCount} selected</b>
            </span>
            <span>
              Adapters{' '}
              <b>
                {data.adapters.filter((a) => a.ready).length}/{data.adapters.length} ready
              </b>
            </span>
            <span className="status-end">{tab === 'teacher' ? 'Student training' : 'Fixed-weight inference'}</span>
          </>
        )}
      </footer>
      <dialog
        className="picker"
        ref={picker}
        aria-label="Go to screen"
        onClick={(e) => {
          if (e.target === picker.current) picker.current.close();
        }}
      >
        <div>
          <div className="row">
            <Search size={17} />
            <input
              autoFocus
              aria-label="Find a screen"
              placeholder="Find a screen…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && matches.length) navigate(matches[0].id);
              }}
            />
            <button className="icon-button" aria-label="Close navigation" onClick={() => picker.current?.close()}>
              <X size={16} />
            </button>
          </div>
          {matches.map((p) => (
            <button key={p.id} className="nav-item" onClick={() => navigate(p.id)}>
              <p.icon size={16} />
              {p.label}
              <small>{p.group}</small>
            </button>
          ))}
          {!matches.length && <Empty>No matching screens</Empty>}
          <a className="docs" href="/docs" target="_blank" rel="noreferrer">
            <BookOpen size={16} />
            API reference
            <ArrowUpRight size={14} />
          </a>
        </div>
      </dialog>
    </div>
  );
}
