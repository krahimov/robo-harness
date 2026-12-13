/** Which stored records and files one reported number rests on, and the picture of how they follow from each other. */
import type { Who } from '../../ui/charts';
import { humanize, plural, shortId } from '../../ui/format';
import { recordHref, to } from '../../shell/router';
import type { RunCell, RunTrace, TraceInput } from '../../studio/records';
import { kindName, outcomeOf } from '../../studio/runs';

export type TraceNumber = RunTrace['numbers'][number];
export type TraceRecord = RunTrace['records'][number];

/** Comparisons repeat the same three numbers per condition: `Replay baseline: passed`. */
export function splitLabel(label: string): { group: string; name: string } {
  const at = label.lastIndexOf(': ');
  return at < 0 ? { group: '', name: label } : { group: label.slice(0, at), name: humanize(label.slice(at + 2)) };
}
export const isInterval = (value: TraceNumber['value']): value is [number, number] => Array.isArray(value);

/** Where a Teacher → Student number is stored, read from its field path. */
export function heldOut(number: TraceNumber): { who: Who; iteration: number | null; name: string } {
  const iteration = /^Iteration (\d+)/.exec(number.label);
  if (iteration) return { who: iteration[1] === '0' ? 'one-demo' : 'student', iteration: Number(iteration[1]), name: `Iteration ${iteration[1]}` };
  return number.label.startsWith('Teacher') ? { who: 'teacher', iteration: null, name: 'Scripted teacher' } : { who: 'replay', iteration: null, name: 'Open-loop replay' };
}
const iterationOf = (role: string) => { const found = /iteration (\d+)/i.exec(role); return found ? Number(found[1]) : null; };

export type Episode = RunCell & { run: string; condition: string };
export const episodesOf = (trace: RunTrace): Episode[] => trace.run.kind === 'comparison' || trace.run.kind === 'study'
  ? (trace.run.arms ?? []).flatMap(arm => arm.cells.map(cell => ({ ...cell, run: arm.experiment_id, condition: arm.name })))
  : trace.run.kind === 'experiment' ? trace.run.cells.map(cell => ({ ...cell, run: trace.run.id, condition: '' })) : [];

export type Support = { inputs: TraceInput[]; records: Set<string>; files: Set<string>; from: string[] };
export function supportOf(trace: RunTrace, number: TraceNumber): Support {
  const { group } = splitLabel(number.label);
  // The interval is computed from the two counts next to it, so it rests on what they rest on.
  const parts = number.inputs.length ? [] : trace.numbers.filter(other => other !== number && other.inputs.length > 0 && splitLabel(other.label).group === group);
  const inputs = number.inputs.length ? number.inputs : parts[0]?.inputs ?? [];
  const records = new Set(inputs.map(input => input.id));
  if (trace.run.kind === 'teacher-student') {
    const { iteration } = heldOut(number);
    for (const record of trace.records) if (record.kind === 'scene' || (iteration !== null && record.kind === 'student_policy' && iterationOf(record.role) === iteration)) records.add(record.id);
  }
  for (const episode of episodesOf(trace)) if ([episode.evaluation_id, episode.episode_id].some(id => id && records.has(id))) { records.add(episode.run); for (const id of [episode.evaluation_id, episode.episode_id]) if (id) records.add(id); }
  if (trace.run.kind === 'study') for (const record of trace.records) { if (record.kind === 'judge' || record.kind === 'study' || record === trace.records.filter(item => item.kind === 'comparison').pop()) records.add(record.id); }
  else if (trace.run.kind === 'experiment' || trace.run.kind === 'comparison') for (const record of judgesOf(trace, records)) records.add(record);
  const files = new Set(trace.files.filter(file => file.record && records.has(file.record.id)).map(file => file.path));
  return { inputs, records, files, from: parts.map(part => part.label) };
}
/** A comparison lists its conditions one after another, each starting with its run. */
function sections(trace: RunTrace): TraceRecord[][] {
  const all: TraceRecord[][] = [];
  for (const record of trace.records) { if (record.kind === 'experiment') all.push([]); all[all.length - 1]?.push(record); }
  return all;
}
const judgesOf = (trace: RunTrace, runs: Set<string>) => sections(trace).filter(section => runs.has(section[0].id)).flatMap(section => section.filter(record => record.kind === 'judge').map(record => record.id));

// --- The picture -------------------------------------------------------------------------------------------------

export type LineageRow = { id: string; name: string; status: string; href?: string };
export type LineageNode = { id: string; role: string; label: string; meta?: string; href?: string | null; who?: Who; current?: boolean; ghost?: boolean; number?: number; rows?: LineageRow[] };
export type LineageCell = { row: number; span: number; nodes: LineageNode[] };
export type Lineage = { columns: { title: string; cells: LineageCell[] }[]; edges: [string, string][]; rows: number };

const nodeOf = (record: TraceRecord, patch: Partial<LineageNode> = {}): LineageNode => ({ id: record.id, role: record.role, label: record.label || shortId(record.id), meta: shortId(record.id), href: recordHref(record.kind, record.id), ...patch });

export function lineageOf(trace: RunTrace): Lineage {
  const { run } = trace;
  return run.kind === 'scene' ? sceneLineage(trace) : run.kind === 'teacher-student' ? teacherLineage(trace) : run.kind === 'study' ? studyLineage(trace) : experimentLineage(trace);
}

const episodeGroup = (id: string, episodes: Episode[], role = ''): LineageNode => ({ id, role: `${role && role + ', '}${plural(episodes.length, 'episode')}${role ? '' : ', first verdicts'}`, label: '', rows: episodes.map(episode => ({ id: episode.evaluation_id ?? episode.episode_id ?? episode.key, name: episode.seed === null ? `Episode ${episode.key}` : `Seed ${episode.seed}`, status: episode.status, href: episode.episode_id ? to('workspace', episode.run, episode.episode_id) : undefined })) });

function experimentLineage(trace: RunTrace): Lineage {
  const { run } = trace;
  const parts = sections(trace);
  const episodes = episodesOf(trace);
  const edges: [string, string][] = [];
  const inputs = new Map<string, LineageNode>();
  for (const section of parts) for (const record of section.filter(item => item.kind === 'demo' || item.kind === 'task' || item.kind === 'judge')) { inputs.set(record.id, nodeOf(record, record.kind === 'task' ? { meta: undefined } : {})); edges.push([record.id, section[0].id]); }
  const order = ['Task', 'Demonstration in context', 'Judge version'];
  const runs: LineageCell[] = [], verdicts: LineageCell[] = [];
  parts.forEach(([record], index) => {
    const mine = episodes.filter(episode => episode.run === record.id);
    const condition = mine[0]?.condition || run.arms?.find(arm => arm.experiment_id === record.id)?.name;
    runs.push({ row: index + 1, span: 1, nodes: [nodeOf(record, { role: condition ? 'Condition' : 'Run', label: condition || record.label || '', current: record.id === run.id })] });
    const group = 'episodes-' + record.id;
    edges.push([record.id, group]);
    verdicts.push({ row: index + 1, span: 1, nodes: [mine.length
      ? episodeGroup(group, mine)
      : { id: group, role: 'Episodes', label: outcomeOf(run) === 'active' ? 'None recorded yet' : 'None was recorded', ghost: true }] });
  });
  const rows = Math.max(1, parts.length);
  const columns = [{ title: 'Given', cells: [{ row: 1, span: rows, nodes: [...inputs.values()].sort((a, b) => order.indexOf(a.role) - order.indexOf(b.role)) }] }, { title: parts.length > 1 ? 'Runs' : 'Run', cells: runs }, { title: 'Episodes and verdicts', cells: verdicts }];
  const comparison = trace.records.find(record => record.kind === 'comparison');
  const parent = comparison ? nodeOf(comparison, { current: true }) : run.parent ? { id: run.parent.id, role: kindName(run.parent.kind), label: shortId(run.parent.id), href: to('runs', run.parent.kind, run.parent.id) } : null;
  if (parent) { columns.push({ title: 'Compared in', cells: [{ row: 1, span: rows, nodes: [parent] }] }); for (const section of parts) edges.push(['episodes-' + section[0].id, parent.id]); }
  return { columns: columns.filter(column => column.cells.some(cell => cell.nodes.length)), edges, rows };
}

/** Only the confirm phase reports numbers, so only its episodes are drawn. The earlier phases are there as comparisons. */
function studyLineage(trace: RunTrace): Lineage {
  const { run } = trace;
  const given = trace.records.filter(record => record.kind === 'demo' || record.kind === 'judge');
  const phases = trace.records.filter(record => record.kind === 'comparison');
  const arms = trace.run.arms ?? [];
  const episodes = episodesOf(trace);
  const confirm = phases[phases.length - 1];
  const cell = (nodes: LineageNode[]) => [{ row: 1, span: 1, nodes }];
  return {
    rows: 1,
    edges: [...given.map((record): [string, string] => [record.id, run.id]), ...phases.map((record): [string, string] => [run.id, record.id]), ...(confirm ? arms.map((arm): [string, string] => [confirm.id, 'episodes-' + arm.experiment_id]) : [])],
    columns: [
      { title: 'Given', cells: cell(given.map(record => nodeOf(record))) },
      { title: 'Study', cells: cell([nodeOf(trace.records.find(record => record.id === run.id)!, { current: true })]) },
      { title: 'Phases', cells: cell(phases.length ? phases.map(record => nodeOf(record, { label: humanize(record.label ?? ''), href: to('runs', 'comparison', record.id) })) : [{ id: 'no-phase', role: 'Phases', label: 'None started yet', ghost: true }]) },
      { title: 'Confirm verdicts', cells: cell(arms.map(arm => episodeGroup('episodes-' + arm.experiment_id, episodes.filter(episode => episode.run === arm.experiment_id), arm.name))) },
    ].filter(column => column.cells.some(item => item.nodes.length)),
  };
}

function teacherLineage(trace: RunTrace): Lineage {
  const edges: [string, string][] = [];
  const sources = trace.records.filter(record => record.kind === 'scene');
  const record = trace.records.find(item => item.kind === 'teacher_student_run')!;
  const policies = trace.records.filter(item => item.kind === 'student_policy');
  const checkpoints: LineageCell[] = [], results: LineageCell[] = [];
  const placed = new Set<string>();
  const checkpoint = (policy: TraceRecord, row: number) => {
    const made = iterationOf(policy.role);
    placed.add(policy.id);
    checkpoints.push({ row, span: 1, nodes: [nodeOf(policy, { role: 'Checkpoint', label: `Iteration ${made}${made === 0 ? ', 1 demonstration' : ''}`, who: made === 0 ? 'one-demo' : 'student' })] });
    edges.push([record.id, policy.id]);
  };
  trace.numbers.forEach((number, index) => {
    const { who, iteration, name } = heldOut(number);
    const policy = policies.find(item => iteration !== null && iterationOf(item.role) === iteration);
    const id = 'number-' + index;
    if (policy) checkpoint(policy, index + 1);
    edges.push([policy?.id ?? record.id, id]);
    results.push({ row: index + 1, span: 1, nodes: [{ id, role: name, label: String(number.inputs[0]?.value ?? number.value), who, number: index }] });
  });
  let row = trace.numbers.length;
  for (const policy of policies) if (!placed.has(policy.id)) checkpoint(policy, ++row);
  const rows = Math.max(1, row);
  for (const source of sources) edges.push([source.id, record.id]);
  return {
    rows, edges, columns: [
      { title: 'Source', cells: [{ row: 1, span: rows, nodes: sources.map(source => nodeOf(source)) }] },
      { title: 'Run', cells: [{ row: 1, span: rows, nodes: [nodeOf(record, { current: true })] }] },
      { title: 'Checkpoints', cells: checkpoints },
      { title: 'Passed on held-out starts', cells: results },
    ].filter(column => column.cells.some(cell => cell.nodes.length)),
  };
}

function sceneLineage(trace: RunTrace): Lineage {
  const { run } = trace;
  const scene = trace.records.find(record => record.id === run.id)!;
  const parents = trace.records.filter(record => record.kind === 'scene' && record.id !== run.id);
  const file = trace.files[0];
  const checks = run.checks ?? [];
  const recording: LineageNode = file ? { id: file.path, role: 'Recording', label: 'Simulated episode', meta: shortId(file.path.replace('artifacts/', '')) } : { id: 'no-recording', role: 'Recording', label: outcomeOf(run) === 'active' ? 'Not recorded yet' : 'None was stored', ghost: true };
  const cell = (nodes: LineageNode[]) => [{ row: 1, span: 1, nodes }];
  return {
    rows: 1,
    edges: [...parents.map((parent): [string, string] => [parent.id, scene.id]), [scene.id, recording.id], ...(checks.length ? [[recording.id, 'checks'] as [string, string]] : [])],
    columns: [
      ...(parents.length ? [{ title: 'Revised from', cells: cell(parents.map(parent => nodeOf(parent, { role: 'Scene' }))) }] : []),
      { title: 'Scene', cells: cell([nodeOf(scene, { current: true })]) },
      { title: 'Recording', cells: cell([recording]) },
      ...(checks.length ? [{ title: 'Checks on the recording', cells: cell([{ id: 'checks', role: plural(checks.length, 'check'), label: '', rows: checks.map((check, index) => ({ id: 'check-' + index, name: humanize(check.label), status: check.status })) }]) }] : []),
    ],
  };
}
