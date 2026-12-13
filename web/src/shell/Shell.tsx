import { Suspense, useEffect, useRef, useState, type ReactNode } from 'react';
import { ArrowUpRight, Loader2, Menu, Search } from 'lucide-react';
import { Button, Loading, Notice, cx } from '../ui';
import { bytes } from '../ui/format';
import { useStudio } from '../studio/store';
import { CommandMenu } from './CommandMenu';
import { Mark } from './Mark';
import { NAV } from './nav';
import { to, useRoute, type ScreenId } from './router';
import './shell.css';

function Sidebar({ open, onClose, onSearch }: { open: boolean; onClose: () => void; onSearch: () => void }) {
  const { screen } = useRoute();
  const { data, system } = useStudio();
  const lane = (id: string) => { const found = system?.lanes.find(item => item.id === id); return found ? found.running.length + found.waiting.length : 0; };
  // Only counts the server reported, and only where the number helps choose a screen.
  const active: Partial<Record<ScreenId, number>> = { build: lane('scene-author'), teach: lane('teacher-student'), workspace: lane('experiments') };
  const counts: Partial<Record<ScreenId, number | undefined>> = { demonstrations: data?.demos.length, experiments: data?.experiments.length, judges: data?.judges.length };
  return (
    <>
      <aside id="side" className={cx('side', open && 'open')}>
        <a className="side-brand" href={to('build')} onClick={onClose}><Mark /><span><strong>Robot Harness</strong><small>Studio</small></span></a>
        <button type="button" className="side-search" onClick={onSearch} aria-label="Find a screen or record"><Search size={14} /><span>Find anything</span><kbd>⌘K</kbd></button>
        <nav aria-label="Studio">
          {NAV.map(group => (
            <div className="side-group" key={group.area}>
              <h2>{group.area}</h2>
              {group.items.map(item => (
                <a key={item.id} href={to(item.id)} aria-current={screen === item.id ? 'page' : undefined} title={item.label} onClick={onClose}>
                  <item.icon size={16} strokeWidth={1.75} /><span>{item.label}</span>
                  {active[item.id] ? <em className="live" title={`${active[item.id]} queued or running`}>{active[item.id]}</em> : counts[item.id] !== undefined && <em>{counts[item.id]}</em>}
                </a>
              ))}
            </div>
          ))}
        </nav>
        <a className="side-docs" href="/docs" target="_blank" rel="noreferrer"><span>API reference</span><ArrowUpRight size={13} /></a>
      </aside>
      {open && <button type="button" className="side-veil" aria-label="Close menu" onClick={onClose} />}
    </>
  );
}

function StatusBar({ inert }: { inert?: boolean }) {
  const { system, offline, setup } = useStudio();
  const running = system?.lanes.flatMap(lane => lane.running) ?? [];
  const waiting = system?.lanes.reduce((sum, lane) => sum + lane.waiting.length, 0) ?? 0;
  const runtime = system?.runtime;
  return (
    <footer inert={inert} className="statusbar" aria-label="Runtime status">
      <span className={cx('lamp', offline ? 'down' : system ? 'up' : '')}><i />{offline ? 'Runtime not reachable' : system ? 'Local runtime' : 'Connecting'}</span>
      {runtime && <span className="num">v{system.version}{runtime.revision && ` · ${runtime.revision.slice(0, 7)}${runtime.dirty ? '+' : ''}`}</span>}
      {runtime?.mujoco && <span className="num hide-s">MuJoCo {runtime.mujoco}</span>}
      <a href={to('system')} className="queue">{running.length ? <><Loader2 size={11} className="spin" />{running[0].name}{running[0].progress ? ` · ${running[0].progress}` : ''}{running.length > 1 && ` +${running.length - 1}`}</> : 'Queue idle'}{waiting > 0 && ` · ${waiting} waiting`}</a>
      <span className="right hide-s" title="The robot chosen in Workspace">Next run: {setup.scene.embodiment === 'franka-panda-v1' ? 'Franka, simulated finger contact' : 'Cartesian gripper, idealised grasp'}</span>
      {system?.machine.load_average && <span className="num hide-m" title={`Load average over one minute, on ${system.machine.cpu_count} cores`}>load {system.machine.load_average[0].toFixed(1)} / {system.machine.cpu_count}</span>}
      {system?.machine.data_disk && <span className="num hide-m">{bytes(system.machine.data_disk.free_bytes)} free</span>}
    </footer>
  );
}

export function Shell({ children }: { children: ReactNode }) {
  const { data, offline } = useStudio();
  const [menu, setMenu] = useState(false);
  const [finding, setFinding] = useState(false);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => { if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') { event.preventDefault(); if (!document.querySelector('dialog[open]')) setFinding(true); } };
    addEventListener('keydown', onKey);
    return () => removeEventListener('keydown', onKey);
  }, []);
  // On a narrow window the sidebar lies over the page: the keyboard goes into it and comes back when it closes.
  const opener = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!menu) return;
    const button = opener.current;
    document.querySelector<HTMLElement>('#side a')?.focus();
    const onKey = (event: KeyboardEvent) => { if (event.key === 'Escape') { event.preventDefault(); setMenu(false); } };
    const wide = matchMedia('(min-width: 721px)'), close = () => setMenu(false);
    addEventListener('keydown', onKey); wide.addEventListener('change', close);
    return () => { removeEventListener('keydown', onKey); wide.removeEventListener('change', close); requestAnimationFrame(() => { if (!document.querySelector('dialog[open]')) button?.focus(); }); };
  }, [menu]);
  return (
    <div className="shell">
      <a className="skip" href="#main" onClick={event => { event.preventDefault(); document.getElementById('main')?.focus(); }}>Skip to content</a>
      <Sidebar open={menu} onClose={() => setMenu(false)} onSearch={() => { setMenu(false); setFinding(true); }} />
      <button type="button" className="menu-btn" ref={opener} aria-label="Open menu" aria-expanded={menu} aria-controls="side" inert={menu} onClick={() => setMenu(true)}><Menu size={18} /></button>
      <main id="main" tabIndex={-1} inert={menu}>
        {data ? <Suspense fallback={<Loading />}>{children}</Suspense>
          : offline ? <div className="connect"><Notice tone="fail" title="Could not reach the local runtime." actions={<Button size="sm" onClick={() => location.reload()}>Retry connection</Button>}>{offline}</Notice></div>
          : <Loading label="Connecting to the local runtime…" />}
      </main>
      <StatusBar inert={menu} />
      {finding && data && <CommandMenu onClose={() => setFinding(false)} />}
    </div>
  );
}
