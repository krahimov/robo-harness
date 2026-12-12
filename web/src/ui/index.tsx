/** Shared components. Styling lives in `ui/base.css`; screens only lay these out. */
import { createContext, useCallback, useContext, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ButtonHTMLAttributes, type KeyboardEvent, type ReactNode } from 'react';
import { AlertTriangle, Check, CheckCircle2, ChevronDown, ChevronUp, Copy, Info, Loader2, Search, X, XCircle, type LucideIcon } from 'lucide-react';

export const cx = (...names: (string | false | null | undefined)[]) => names.filter(Boolean).join(' ');

export type Tone = 'pass' | 'fail' | 'warn' | 'run' | 'accent' | 'neutral';

// --- Buttons -------------------------------------------------------------------------------------------------------

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & { variant?: 'secondary' | 'primary' | 'ghost' | 'danger' | 'link'; size?: 'md' | 'sm'; icon?: LucideIcon; busy?: boolean };
export function Button({ variant = 'secondary', size = 'md', icon: Icon, busy, className, children, disabled, type = 'button', ...rest }: ButtonProps) {
  const glyph = size === 'sm' || variant === 'link' ? 13 : 15;
  return (
    <button type={type} className={cx('btn', variant !== 'secondary' && variant, size === 'sm' && 'sm', className)} disabled={disabled || busy} aria-busy={busy || undefined} {...rest}>
      {busy ? <Loader2 size={glyph} className="spin" /> : Icon && <Icon size={glyph} />}
      {children}
    </button>
  );
}

export function IconButton({ label, icon: Icon, size = 'md', className, ...rest }: Omit<ButtonHTMLAttributes<HTMLButtonElement>, 'children'> & { label: string; icon: LucideIcon; size?: 'md' | 'sm' }) {
  return <button type="button" aria-label={label} title={label} className={cx('icon-btn', size === 'sm' && 'sm', className)} {...rest}><Icon size={size === 'sm' ? 14 : 16} /></button>;
}

// --- Status --------------------------------------------------------------------------------------------------------

export function Badge({ tone = 'neutral', dot = false, outline, children, title }: { tone?: Tone; dot?: boolean; outline?: boolean; children: ReactNode; title?: string }) {
  return <span className={cx('badge', tone !== 'neutral' && tone, outline && 'outline')} title={title}>{dot && <i />}{children}</span>;
}

const STATUS: Record<string, [Tone, string]> = {
  pass: ['pass', 'Passed'], passed: ['pass', 'Passed'], completed: ['pass', 'Completed'], ready: ['pass', 'Ready'], connected: ['pass', 'Connected'], accept: ['pass', 'Accepted'],
  fail: ['fail', 'Failed'], failed: ['fail', 'Failed'], error: ['fail', 'Error'], reject: ['fail', 'Rejected'], blocked: ['fail', 'Blocked'],
  running: ['run', 'Running'], queued: ['run', 'Queued'], judging: ['run', 'Judging'], simulating: ['run', 'Simulating'],
  unknown: ['warn', 'Unknown'], interrupted: ['warn', 'Interrupted'], cancelled: ['warn', 'Cancelled'], revise_context: ['warn', 'Revise context'], warning: ['warn', 'Warning'],
  pending: ['neutral', 'Pending'], draft: ['neutral', 'Draft'], candidate: ['neutral', 'Candidate'], info: ['neutral', 'Info'], not_configured: ['neutral', 'Not configured'],
};
export const statusTone = (status: string): Tone => STATUS[status]?.[0] ?? 'neutral';
export const statusLabel = (status: string) => STATUS[status]?.[1] ?? status.replaceAll('_', ' ').replace(/^./, letter => letter.toUpperCase());
export const StatusBadge = ({ status, label }: { status: string; label?: string }) => <Badge tone={statusTone(status)} dot>{label ?? statusLabel(status)}</Badge>;

export function StatusGlyph({ status, size = 15 }: { status: string; size?: number }) {
  const tone = statusTone(status);
  const Icon = tone === 'pass' ? CheckCircle2 : tone === 'fail' ? XCircle : tone === 'run' ? Loader2 : AlertTriangle;
  return <Icon size={size} aria-label={statusLabel(status)} className={tone === 'run' ? 'spin' : undefined} style={{ color: `var(--${tone === 'neutral' ? 'ink-3' : tone === 'run' || tone === 'accent' ? 'accent' : tone})`, flex: 'none' }} />;
}

export function Notice({ tone = 'neutral', title, children, actions, onDismiss, role }: { tone?: Tone; title?: ReactNode; children?: ReactNode; actions?: ReactNode; onDismiss?: () => void; role?: 'alert' | 'status' }) {
  const Icon = tone === 'fail' ? XCircle : tone === 'warn' ? AlertTriangle : tone === 'pass' ? CheckCircle2 : Info;
  return (
    <div className={cx('notice', tone !== 'neutral' && tone)} role={role ?? (tone === 'fail' ? 'alert' : undefined)}>
      <Icon size={15} />
      <div className="grow">{title && <strong>{title}{children ? ' ' : ''}</strong>}{children}</div>
      {(actions || onDismiss) && <div className="acts">{actions}{onDismiss && <IconButton size="sm" icon={X} label="Dismiss" onClick={onDismiss} />}</div>}
    </div>
  );
}

export function Empty({ icon: Icon, title, children, action, compact }: { icon?: LucideIcon; title: ReactNode; children?: ReactNode; action?: ReactNode; compact?: boolean }) {
  return <div className={cx('empty', compact && 'compact')}>{Icon && <Icon size={compact ? 20 : 26} strokeWidth={1.5} />}<h3>{title}</h3>{children && <p>{children}</p>}{action}</div>;
}

export function Loading({ label = 'Loading…', compact }: { label?: string; compact?: boolean }) {
  return <div className={cx('empty', compact && 'compact')} role="status"><Loader2 className="spin" size={20} /><p>{label}</p></div>;
}

export const Skeleton = ({ height = 16, width }: { height?: number; width?: number | string }) => <div className="skeleton" style={{ height, width }} aria-hidden />;

// --- Surfaces ------------------------------------------------------------------------------------------------------

export function Card({ title, sub, icon: Icon, tools, edge, flush, foot, className, children, label }: { title?: ReactNode; sub?: ReactNode; icon?: LucideIcon; tools?: ReactNode; edge?: 'pass' | 'fail' | 'warn' | 'run'; flush?: boolean; foot?: ReactNode; className?: string; children?: ReactNode; label?: string }) {
  return (
    <section className={cx('card', edge && 'edge-' + edge, className)} aria-label={label ?? (typeof title === 'string' ? title : undefined)}>
      {(title || tools) && <div className="card-head">{Icon && <Icon size={16} style={{ color: 'var(--ink-3)', flex: 'none' }} />}<div className="titles"><h2>{title}</h2>{sub && <p>{sub}</p>}</div>{tools && <div className="tools">{tools}</div>}</div>}
      {children !== undefined && children !== null && <div className={cx('card-body', flush && 'flush')}>{children}</div>}
      {foot && <div className="card-foot">{foot}</div>}
    </section>
  );
}

export const Stats = ({ children, label }: { children: ReactNode; label?: string }) => <dl className="stats" aria-label={label}>{children}</dl>;
export function Stat({ label, value, unit, sub, tone }: { label: ReactNode; value: ReactNode; unit?: ReactNode; sub?: ReactNode; tone?: 'pass' | 'fail' | 'warn' | 'run' }) {
  return <div className={cx('stat', tone)}><dt>{label}</dt><dd>{value}{unit && <span className="unit">{unit}</span>}</dd>{sub && <p>{sub}</p>}</div>;
}

export function KeyValues({ items, left }: { items: ([ReactNode, ReactNode] | false | null | undefined)[]; left?: boolean }) {
  return <dl className={cx('kv', left && 'left')}>{items.filter((item): item is [ReactNode, ReactNode] => !!item).map(([key, value], index) => <div key={index}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>;
}

export function Hash({ value, length = 10 }: { value: string | null | undefined; length?: number }) {
  const [copied, setCopied] = useState(false);
  if (!value) return <span className="muted">—</span>;
  return (
    <span className="hash" title={value}>{value.slice(0, length)}
      <button type="button" aria-label={'Copy ' + value} onClick={event => { event.stopPropagation(); navigator.clipboard?.writeText(value).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1200); }).catch(() => {}); }}>{copied ? <Check size={11} /> : <Copy size={11} />}</button>
    </span>
  );
}

export const More = ({ summary, children, open }: { summary: ReactNode; children: ReactNode; open?: boolean }) => <details className="more" open={open}><summary>{summary}</summary><div style={{ paddingTop: 8 }}>{children}</div></details>;

// --- Choosing ------------------------------------------------------------------------------------------------------

export type Choice<T extends string> = { id: T; label: ReactNode; count?: number; icon?: LucideIcon; disabled?: boolean; title?: string };

/** Arrow keys move between the choices of one group, as the ARIA tab and radio patterns expect. */
function useArrows<T extends string>(items: Choice<T>[], value: T, onChange: (next: T) => void) {
  const root = useRef<HTMLDivElement>(null);
  const onKeyDown = (event: KeyboardEvent) => {
    const step = event.key === 'ArrowRight' || event.key === 'ArrowDown' ? 1 : event.key === 'ArrowLeft' || event.key === 'ArrowUp' ? -1 : 0;
    if (!step && event.key !== 'Home' && event.key !== 'End') return;
    const open = items.filter(item => !item.disabled);
    if (!open.length) return;
    event.preventDefault();
    const at = open.findIndex(item => item.id === value);
    const next = event.key === 'Home' ? open[0] : event.key === 'End' ? open[open.length - 1] : open[(at + step + open.length) % open.length];
    onChange(next.id);
    requestAnimationFrame(() => root.current?.querySelector<HTMLElement>(`[data-choice="${CSS.escape(next.id)}"]`)?.focus());
  };
  return { root, onKeyDown };
}

export function Tabs<T extends string>({ items, value, onChange, label }: { items: Choice<T>[]; value: T; onChange: (next: T) => void; label: string }) {
  const { root, onKeyDown } = useArrows(items, value, onChange);
  // On a narrow screen the strip scrolls sideways. Scroll the strip only, never the page.
  useEffect(() => { const strip = root.current, on = strip?.querySelector<HTMLElement>('[aria-selected=true]'); if (strip && on && strip.scrollWidth > strip.clientWidth) strip.scrollLeft = on.offsetLeft - strip.offsetLeft - (strip.clientWidth - on.offsetWidth) / 2; }, [value]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="tabs" role="tablist" aria-label={label} ref={root} onKeyDown={onKeyDown}>
      {items.map(({ id, label: text, count, icon: Icon, disabled, title }) => <button key={id} type="button" role="tab" data-choice={id} aria-selected={id === value} tabIndex={id === value ? 0 : -1} disabled={disabled} title={title} onClick={() => onChange(id)}>{Icon && <Icon size={14} />}{text}{count !== undefined && <span className="count">{count}</span>}</button>)}
    </div>
  );
}

export function Segmented<T extends string>({ items, value, onChange, label, size = 'md', block }: { items: Choice<T>[]; value: T; onChange: (next: T) => void; label: string; size?: 'md' | 'sm'; block?: boolean }) {
  const { root, onKeyDown } = useArrows(items, value, onChange);
  const focusable = items.some(item => item.id === value && !item.disabled) ? value : items.find(item => !item.disabled)?.id;
  return (
    <div className={cx('seg', size === 'sm' && 'sm', block && 'block')} role="radiogroup" aria-label={label} ref={root} onKeyDown={onKeyDown}>
      {items.map(({ id, label: text, count, icon: Icon, disabled, title }) => <button key={id} type="button" role="radio" data-choice={id} aria-checked={id === value} tabIndex={id === focusable ? 0 : -1} disabled={disabled} title={title} onClick={() => onChange(id)}>{Icon && <Icon size={13} />}{text}{count !== undefined && <span className="count">{count}</span>}</button>)}
    </div>
  );
}

export function Field({ label, value, hint, error, children, className }: { label: ReactNode; value?: ReactNode; hint?: ReactNode; error?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <div className={cx('stack tight', className)} style={{ gap: 5 }}>
      <label className="field"><span>{label}{value !== undefined && <span className="value">{value}</span>}</span>{children}</label>
      {hint && <p className="hint">{hint}</p>}
      {error && <p className="hint" role="alert" style={{ color: 'var(--fail)' }}>{error}</p>}
    </div>
  );
}

export const Checkbox = ({ checked, onChange, disabled, children }: { checked: boolean; onChange: (next: boolean) => void; disabled?: boolean; children: ReactNode }) => <label className="check"><input type="checkbox" checked={checked} disabled={disabled} onChange={event => onChange(event.target.checked)} /><span>{children}</span></label>;

export const SearchInput = ({ value, onChange, placeholder = 'Search', label }: { value: string; onChange: (next: string) => void; placeholder?: string; label?: string }) => <label className="search"><Search size={14} /><span className="sr-only">{label ?? placeholder}</span><input className="input" type="search" value={value} placeholder={placeholder} onChange={event => onChange(event.target.value)} /></label>;

// --- Table ---------------------------------------------------------------------------------------------------------

export type Column<T> = { key: string; header: ReactNode; render: (row: T) => ReactNode; width?: number | string; align?: 'right'; num?: boolean; sort?: (row: T) => number | string | null | undefined };

/** A hairline table. A row with `onOpen` is clickable; keep one real button or link in it so the keyboard reaches it too. */
export function Table<T>({ columns, rows, rowKey, selected, onOpen, empty, dense, label, initialSort }: { columns: Column<T>[]; rows: T[]; rowKey: (row: T) => string; selected?: string | null; onOpen?: (row: T) => void; empty?: ReactNode; dense?: boolean; label: string; initialSort?: { key: string; down?: boolean } }) {
  const [sort, setSort] = useState(initialSort);
  const sorted = useMemo(() => {
    const read = sort && columns.find(column => column.key === sort.key)?.sort;
    if (!read) return rows;
    return [...rows].sort((a, b) => {
      const x = read(a), y = read(b);
      if (x === y) return 0;
      if (x === null || x === undefined) return 1; // rows without a value stay last in both directions
      if (y === null || y === undefined) return -1;
      return (x < y ? -1 : 1) * (sort!.down ? -1 : 1);
    });
  }, [rows, sort, columns]);
  if (!rows.length) return <>{empty ?? <Empty compact title="Nothing here yet" />}</>;
  return (
    <div className="table-wrap">
      <table className={cx('table', dense && 'dense')} aria-label={label}>
        <thead><tr>{columns.map(column => {
          const on = sort?.key === column.key;
          return <th key={column.key} style={{ width: column.width }} className={column.align} aria-sort={on ? (sort!.down ? 'descending' : 'ascending') : undefined}>{column.sort ? <button type="button" onClick={() => setSort({ key: column.key, down: on ? !sort!.down : false })}>{column.header}{on && (sort!.down ? <ChevronDown size={12} /> : <ChevronUp size={12} />)}</button> : column.header}</th>;
        })}</tr></thead>
        <tbody>{sorted.map(row => { const key = rowKey(row); return <tr key={key} className={onOpen && 'clickable'} aria-selected={selected === undefined ? undefined : key === selected} onClick={onOpen && (event => { if (!(event.target as HTMLElement).closest('button, a, input, select')) onOpen(row); })}>{columns.map(column => <td key={column.key} className={cx(column.num && 'num', column.align)}>{column.render(row)}</td>)}</tr>; })}</tbody>
      </table>
    </div>
  );
}

// --- Dialog --------------------------------------------------------------------------------------------------------

/** A native modal dialog: the browser traps focus, closes on Escape and returns focus to the opener.
 *  `keepOpen` is for forms with typed work: a click outside does not close them. */
export function Dialog({ title, sub, onClose, children, footer, wide, keepOpen, onSubmit }: { title: ReactNode; sub?: ReactNode; onClose: () => void; children: ReactNode; footer?: ReactNode; wide?: boolean; keepOpen?: boolean; onSubmit?: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  // A layout effect closes the dialog while it is still in the page; only then does the browser return focus.
  useLayoutEffect(() => { const dialog = ref.current!; if (!dialog.open) dialog.showModal(); return () => dialog.close(); }, []);
  const body = <><div className="dialog-head"><div className="grow"><h2 id={titleId}>{title}</h2>{sub && <p>{sub}</p>}</div><IconButton icon={X} label="Close dialog" onClick={onClose} /></div><div className="dialog-body">{children}</div>{footer && <div className="dialog-foot">{footer}</div>}</>;
  return (
    <dialog ref={ref} className={cx('dialog', wide && 'wide')} aria-labelledby={titleId} onCancel={event => { if (event.target !== ref.current) return; event.preventDefault(); onClose(); }} onMouseDown={event => { if (event.target === ref.current && !keepOpen) onClose(); }}>
      {onSubmit ? <form onSubmit={event => { event.preventDefault(); event.stopPropagation(); onSubmit(); }}>{body}</form> : body}
    </dialog>
  );
}

/** A button that opens a small panel under it. Closes on Escape, on a click outside, and when `close` is called. */
export function Popover({ trigger, children, align = 'left', label }: { trigger: (props: { onClick: () => void; 'aria-expanded': boolean; 'aria-haspopup': 'dialog' }) => ReactNode; children: (close: () => void) => ReactNode; align?: 'left' | 'right'; label: string }) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null), panel = useRef<HTMLDivElement>(null);
  // Slide the panel sideways when it would leave the window.
  useLayoutEffect(() => {
    if (!open || !panel.current) return;
    const { left, right } = panel.current.getBoundingClientRect();
    panel.current.style.translate = `${Math.max(8 - left, Math.min(0, innerWidth - 8 - right))}px 0`;
  }, [open]);
  useEffect(() => {
    if (!open) return;
    const away = (event: PointerEvent) => { if (!root.current?.contains(event.target as Node)) setOpen(false); };
    const escape = (event: globalThis.KeyboardEvent) => { if (event.key === 'Escape') { event.stopPropagation(); setOpen(false); root.current?.querySelector<HTMLElement>('button')?.focus(); } };
    document.addEventListener('pointerdown', away); document.addEventListener('keydown', escape, true);
    return () => { document.removeEventListener('pointerdown', away); document.removeEventListener('keydown', escape, true); };
  }, [open]);
  return <div ref={root} style={{ position: 'relative' }}>{trigger({ onClick: () => setOpen(value => !value), 'aria-expanded': open, 'aria-haspopup': 'dialog' })}{open && <div ref={panel} className="popover" role="dialog" aria-label={label} style={{ top: 'calc(100% + 6px)', [align]: 0 }}>{children(() => setOpen(false))}</div>}</div>;
}

// --- Toasts --------------------------------------------------------------------------------------------------------

type Toast = { id: number; text: string; tone: 'pass' | 'fail' };
const ToastContext = createContext<(text: string, tone?: Toast['tone']) => void>(() => {});
export const useToast = () => useContext(ToastContext);
export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Toast[]>([]);
  const next = useRef(0);
  const drop = useCallback((id: number) => setItems(current => current.filter(item => item.id !== id)), []);
  const push = useCallback((text: string, tone: Toast['tone'] = 'pass') => {
    const id = ++next.current;
    setItems(current => [...current.slice(-3), { id, text, tone }]);
    setTimeout(() => drop(id), tone === 'fail' ? 9000 : 4800);
  }, [drop]);
  return <ToastContext.Provider value={push}>{children}<div className="toasts" aria-live="polite">{items.map(item => <div key={item.id} className={cx('toast', item.tone)} role={item.tone === 'fail' ? 'alert' : 'status'}>{item.tone === 'fail' ? <XCircle size={16} /> : <CheckCircle2 size={16} />}<span className="grow">{item.text}</span><IconButton size="sm" icon={X} label="Dismiss notification" onClick={() => drop(item.id)} /></div>)}</div></ToastContext.Provider>;
}
