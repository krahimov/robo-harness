/** Hash routes, so every screen and record has an address that survives reload and the back button. */
import { useSyncExternalStore } from 'react';

export type ScreenId = 'build' | 'scenes' | 'demonstrations' | 'teach' | 'checkpoints' | 'workspace' | 'experiments' | 'judges' | 'compare' | 'studies' | 'runs' | 'adapters' | 'system';
export type Route = { screen: ScreenId; parts: string[]; query: URLSearchParams };

const SCREENS = new Set<string>(['build', 'scenes', 'demonstrations', 'teach', 'checkpoints', 'workspace', 'experiments', 'judges', 'compare', 'studies', 'runs', 'adapters', 'system']);

function read(hash: string): Route {
  const [path, query = ''] = hash.replace(/^#\/?/, '').split('?');
  const [screen, ...parts] = path.split('/').filter(Boolean).map(part => { try { return decodeURIComponent(part); } catch { return part; } });
  return { screen: (SCREENS.has(screen) ? screen : 'build') as ScreenId, parts, query: new URLSearchParams(query) };
}

let current = read(location.hash);
const listeners = new Set<() => void>();
addEventListener('hashchange', () => { current = read(location.hash); listeners.forEach(listener => listener()); });

export const useRoute = () => useSyncExternalStore(listener => { listeners.add(listener); return () => listeners.delete(listener); }, () => current);

/** Address of a screen or a record on it, for links: `href={to('runs', 'experiment', id)}`. */
export const to = (screen: ScreenId, ...parts: string[]) => '#/' + [screen, ...parts].map(encodeURIComponent).join('/');
export function go(screen: ScreenId, ...parts: string[]) { const next = to(screen, ...parts); if (location.hash !== next) location.hash = next; }
/** Take the address now; the returned function moves only if the reader is still there when the work is done. */
export function ifStillHere() { const at = location.hash; return (move: () => void) => { if (location.hash === at) move(); }; }
/** Change the address without adding a step to the history, for a selection made by the screen itself. */
export function swap(screen: ScreenId, ...parts: string[]) {
  const next = to(screen, ...parts);
  if (location.hash === next) return;
  history.replaceState(null, '', next);
  current = read(next);
  listeners.forEach(listener => listener());
}

/** Where a record of any kind is shown. */
export function recordHref(kind: string, id: string): string | null {
  switch (kind) {
    case 'experiment': return to('workspace', id);
    case 'comparison': return to('compare', id);
    case 'teacher-student': case 'teacher_student_run': return to('teach', id);
    case 'scene': return to('build', id);
    case 'student_policy': return to('checkpoints', id);
    case 'demo': return to('demonstrations', id);
    case 'judge': return to('judges', id);
    case 'study': return to('studies', id);
    default: return null;
  }
}
