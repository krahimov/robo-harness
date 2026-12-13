/** Shapes of the judge endpoints, and what the screen derives from them. */
import { useCallback, useMemo } from 'react';
import type { Episode, Evaluation, Judge, TaskSpec } from '../../types';
import { useLoad } from '../../studio/records';

export type JudgeRecord = Judge & { created_at?: string; root_id?: string; parent_id?: string; rubric_proposal_id?: string };
export type Verdict = 'pass' | 'fail' | 'unknown';
export type HumanLabel = { id: string; status: Verdict; note: string; created_at?: string };
export type ReviewItem = {
  evaluation: Omit<Evaluation, 'tool_trace'> & { created_at?: string; tool_trace?: { tool: string; frames_inspected?: number; start?: number; end?: number; ok?: boolean }[] };
  episode: Pick<Episode, 'id' | 'index' | 'artifact_id' | 'scene' | 'duration'> & { experiment_id?: string };
  task: TaskSpec; labels: HumanLabel[]; reason: string;
};
export type Queue = { items: ReviewItem[]; pending: number; sampling: string };
type Counts = { label_count: number; matches: number; agreement: number | null; false_passes: number; human_failures: number; false_pass_rate: number | null; judge_unknowns: number };
export type Calibration = Counts & { judge_id: string; judge_version: number; evaluation_count: number; labelled_evaluations: number; human_unknown_labels: number; sampling_note: string; per_outcome: (Counts & { id: string })[] };
export type Split = { evaluation_ids: string[]; resolved_labels: number; expected_labels: number; agreement: number | null; false_passes: number; complete: boolean };
export type FrozenSample = { id: string; created_at: string; judge_version: number; status: 'labelled' | 'awaiting_human_labels'; sampling: string; rule: string; items: ReviewItem[]; metrics: Record<string, Split> };
export type Proposal = { id: string; created_at: string; status: 'draft' | 'accepted'; judge: JudgeRecord; rubric: string; rationale: string; note: string; calibration: Calibration; evidence?: { label: HumanLabel; prediction: { status: string } }[]; accepted_judge_id?: string };
export type Connection = { id: string; name: string; configured: boolean; message: string };

/** Versions of one judge, newest first. A version saved from another one shares its `root_id`. */
export type Family = { id: string; name: string; versions: JudgeRecord[] };
export function familiesOf(judges: JudgeRecord[]): Family[] {
  const groups = new Map<string, JudgeRecord[]>();
  for (const judge of judges) { const root = judge.root_id ?? judge.id; groups.set(root, [...(groups.get(root) ?? []), judge]); }
  return [...groups].map(([id, versions]) => { versions.sort((a, b) => b.version - a.version); return { id, name: versions[0].name, versions }; });
}
export const kindName = (judge: Pick<Judge, 'kind'>) => (judge.kind === 'vlm' ? 'VLM judge' : 'State checks');

/** Everything recorded about one exact judge version. `reload` keeps the old values on screen until the new ones arrive. */
export function useLab(judgeId: string | undefined) {
  const base = judgeId ? '/judges/' + judgeId : null;
  const calibration = useLoad<Calibration>(base && base + '/calibration');
  const queue = useLoad<Queue>(base && base + '/review-queue?limit=40');
  const samples = useLoad<FrozenSample[]>(base && base + '/calibration-sets');
  const proposals = useLoad<Proposal[]>(base && base + '/rubric-proposals');
  const [a, b, c, d] = [calibration.reload, queue.reload, samples.reload, proposals.reload];
  const reload = useCallback(() => { a(); b(); c(); d(); }, [a, b, c, d]);
  return { calibration, queue, samples, proposals, reload };
}
export type Lab = ReturnType<typeof useLab>;

// --- Agreement ----------------------------------------------------------------------------------------------------

export type Confusion = Record<'pass' | 'fail', Record<Verdict, number | null>>;
/**
 * Human label against judge verdict. The endpoint reports totals, not the six cells. The cells follow from the totals
 * unless unknown verdicts fall on both human rows; what does not follow stays null and is not printed as a number.
 */
export function confusionOf(value: Calibration): Confusion {
  // Solved per requirement and then added up, which settles more cells than the overall totals do.
  const parts = value.per_outcome.map(solve), sum = (you: 'pass' | 'fail', judge: Verdict) => parts.reduce<number | null>((total, part) => (total === null || part[you][judge] === null ? null : total + part[you][judge]), 0);
  return { pass: { pass: sum('pass', 'pass'), fail: sum('pass', 'fail'), unknown: sum('pass', 'unknown') }, fail: { pass: sum('fail', 'pass'), fail: sum('fail', 'fail'), unknown: sum('fail', 'unknown') } };
}
function solve(counts: Counts): Confusion {
  const { label_count: all, matches, false_passes: approved, human_failures: failed, judge_unknowns: unknown } = counts;
  const passed = all - failed, caughtOrUnknown = failed - approved;
  const low = Math.max(0, unknown - passed, caughtOrUnknown - matches), high = Math.min(unknown, caughtOrUnknown);
  const failUnknown = low === high ? low : null;
  const failFail = failUnknown === null ? null : caughtOrUnknown - failUnknown;
  return {
    pass: { pass: failFail === null ? null : matches - failFail, fail: all - approved - matches - unknown, unknown: failUnknown === null ? null : unknown - failUnknown },
    fail: { pass: approved, fail: failFail, unknown: failUnknown },
  };
}
export const isLabelled = (item: ReviewItem) => item.task.requirements.every(requirement => item.labels.some(label => label.id === requirement.id));

/** Names for requirement ids. An id that two tasks name differently is shown as the id. */
export function useRequirementNames(tasks: TaskSpec[]) {
  return useMemo(() => {
    const names = new Map<string, string | null>();
    for (const task of tasks) for (const { id, label } of task.requirements) if (label) names.set(id, names.has(id) && names.get(id) !== label ? null : label);
    return names;
  }, [tasks]);
}

// --- Cases to review ----------------------------------------------------------------------------------------------

/** The label that counts for each requirement: the one saved last. The same evaluation can be labelled in another window. */
export function latestLabels(...lists: HumanLabel[][]): HumanLabel[] {
  const latest = new Map<string, HumanLabel>();
  for (const label of lists.flat()) if ((label.created_at ?? '') >= (latest.get(label.id)?.created_at ?? '')) latest.set(label.id, label);
  return [...latest.values()];
}
export type Case = { item: ReviewItem; group: string; split?: string };
export function casesOf(lab: Lab, saved: Record<string, ReviewItem>): Case[] {
  if (!lab.queue.value || !lab.samples.value) return []; // half a list would number the cases wrongly
  const current = (item: ReviewItem) => { const mine = saved[item.evaluation.id]; return mine ? { ...item, labels: latestLabels(item.labels, mine.labels) } : item; };
  const frozen: Case[] = (lab.samples.value ?? []).flatMap(sample => Object.entries(sample.metrics).flatMap(([split, part]) => part.evaluation_ids.flatMap(id => {
    const item = sample.items.find(entry => entry.evaluation.id === id);
    return item ? [{ item: current(item), group: `Frozen sample ${sample.id.slice(0, 6)}, ${split}`, split }] : [];
  })));
  const taken = new Set(frozen.map(entry => entry.item.evaluation.id));
  const queued = (lab.queue.value?.items ?? []).filter(item => !taken.has(item.evaluation.id)).map(item => ({ item: current(item), group: 'Review queue' }));
  for (const entry of queued) taken.add(entry.item.evaluation.id);
  const judge = lab.calibration.value?.judge_id;
  const done = Object.values(saved).filter(item => item.evaluation.judge.id === judge && !taken.has(item.evaluation.id)).map(item => ({ item, group: 'Labelled just now' }));
  return [...queued, ...frozen, ...done];
}

// --- Rubric text --------------------------------------------------------------------------------------------------

export type DiffLine = { kind: 'same' | 'add' | 'cut'; text: string };
/** Line difference by longest common subsequence. A rubric is at most 16,000 characters. */
export function lineDiff(before: string, after: string): DiffLine[] {
  const a = before.trimEnd().split('\n'), b = after.trimEnd().split('\n');
  const table = Array.from({ length: a.length + 1 }, () => new Uint16Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--) for (let j = b.length - 1; j >= 0; j--) table[i][j] = a[i] === b[j] ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1]);
  const lines: DiffLine[] = [];
  let i = 0, j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) { lines.push({ kind: 'same', text: a[i] }); i++; j++; }
    else if (j >= b.length || (i < a.length && table[i + 1][j] >= table[i][j + 1])) lines.push({ kind: 'cut', text: a[i++] });
    else lines.push({ kind: 'add', text: b[j++] });
  }
  return lines;
}
