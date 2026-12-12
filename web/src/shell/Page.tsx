/** The one page header: where you are, what this is, its views, its actions. */
import { useEffect, type ReactNode } from 'react';
import { ChevronRight, X } from 'lucide-react';
import { IconButton, Notice, cx } from '../ui';
import { useStudio } from '../studio/store';
import { areaOf, labelOf } from './nav';
import { to, useRoute, type ScreenId } from './router';

export function Page({ screen, title, sub, badge, views, actions, children, fill, crumbs = [] }: {
  screen: ScreenId;
  /** Defaults to the screen's name in the sidebar. A record's page passes the record's name. */
  title?: ReactNode;
  sub?: ReactNode;
  badge?: ReactNode;
  views?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  /** The screen manages its own scrolling and uses the full height, like the scene builder. */
  fill?: boolean;
  crumbs?: { label: string; href: string }[];
}) {
  const { error, setError, offline, refreshSystem } = useStudio();
  const { screen: active } = useRoute();
  const name = labelOf(screen);
  useEffect(() => { document.title = `${typeof title === 'string' ? title : name} · Robot Harness Studio`; }, [title, name]);
  useEffect(() => { setError(''); }, [active, setError]);
  const trail = [{ label: areaOf(screen), href: '' }, ...(title ? [{ label: name, href: to(screen) }] : []), ...crumbs];
  return (
    <div className="page">
      <header className="page-head">
        <div className="page-id">
          <nav aria-label="Breadcrumb"><ol>{trail.map((crumb, index) => <li key={index}>{crumb.href ? <a href={crumb.href}>{crumb.label}</a> : <span>{crumb.label}</span>}<ChevronRight size={12} aria-hidden /></li>)}</ol></nav>
          <div className="page-title"><h1 title={typeof title === 'string' ? title : undefined}>{title ?? name}</h1>{badge}</div>
        </div>
        {views && <div className="page-views">{views}</div>}
        {actions && <div className="page-actions">{actions}</div>}
      </header>
      <div className={cx('page-scroll', fill && 'fill')}>
        {offline && <div className="page-alert"><Notice tone="fail" title="The local runtime is not answering." actions={<button type="button" className="btn sm" onClick={() => void refreshSystem()}>Try again</button>}>What you see was loaded earlier. {offline}</Notice></div>}
        {error && <div className="page-alert"><div className="notice fail" role="alert"><div className="grow">{error}</div><IconButton size="sm" icon={X} label="Dismiss error" onClick={() => setError('')} /></div></div>}
        {sub && !fill && <p className="page-sub">{sub}</p>}
        {children}
      </div>
    </div>
  );
}
