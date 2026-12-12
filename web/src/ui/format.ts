/** Numbers, times and names as the studio prints them. */
export const fixed = (value: number | null | undefined, digits = 2) => (value === null || value === undefined || !Number.isFinite(value) ? '—' : value.toFixed(digits));
export const integer = (value: number | null | undefined) => (value === null || value === undefined ? '—' : Math.round(value).toLocaleString('en-US'));
export const percent = (value: number | null | undefined, digits = 0) => (value === null || value === undefined ? '—' : (value * 100).toFixed(digits) + '%');

export function bytes(value: number | null | undefined) {
  if (value === null || value === undefined) return '—';
  const units = ['B', 'kB', 'MB', 'GB', 'TB'];
  let index = 0;
  while (value >= 1000 && index < units.length - 1) { value /= 1000; index++; }
  return `${index && value < 100 ? value.toFixed(1) : Math.round(value)} ${units[index]}`;
}

export function duration(seconds: number | null | undefined) {
  if (seconds === null || seconds === undefined) return '—';
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  const minutes = Math.floor(seconds / 60);
  return minutes < 60 ? `${minutes} min ${String(Math.round(seconds % 60)).padStart(2, '0')} s` : `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, '0')} min`;
}

export const dateTime = (value: string | null | undefined) => (value ? new Date(value).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '—');
export const shortId = (value: string | null | undefined, length = 8) => (value ? value.slice(0, length) : '—');
/** `task_placed_in_bin` -> `Task placed in bin` */
export const humanize = (value: string) => { const text = value.replace(/[_]+/g, ' ').trim(); return text ? text[0].toUpperCase() + text.slice(1) : text; };
export const plural = (count: number, one: string, many = one + 's') => `${count} ${count === 1 ? one : many}`;

const MODELS: Record<string, string> = { 'default-plan': 'Default plan', 'baseline-single-demo': 'Single-demo baseline' };
/** `claude-opus-5-5` -> `Claude Opus 5.5` */
export function modelName(value: string | null | undefined) {
  if (!value) return '—';
  if (MODELS[value]) return MODELS[value];
  const text = value.replace(/(\d)-(?=\d)/g, '$1.').replace(/-/g, ' ');
  return text.replace(/\bgpt\b/i, 'GPT').replace(/\b[a-z]/g, letter => letter.toUpperCase()).replace('GPT ', 'GPT-');
}

const EMBODIMENTS: Record<string, string> = {
  'cartesian-gripper-v1': 'Cartesian gripper', 'franka-panda-v1': 'Franka Panda', 'franka-freeform-v1': 'Franka Panda, code world',
  'unitree-g1-humanoid-v1': 'Unitree G1', 'unitree-go2-quadruped-v1': 'Unitree Go2', 'general-world-v1': 'General world', 'code-world-v1': 'Code world',
};
export const embodimentName = (value: string | null | undefined) => (value ? EMBODIMENTS[value] ?? humanize(value) : 'Cartesian gripper');

const ADAPTERS: Record<string, string> = { replay: 'Trajectory replay', astra: 'Astra motion program', http: 'HTTP endpoint', icrt: 'ICRT', policy_v2: 'Policy v2', hybrid_v2: 'Hybrid v2' };
export const adapterName = (value: string | null | undefined) => (value ? ADAPTERS[value] ?? humanize(value) : '—');
