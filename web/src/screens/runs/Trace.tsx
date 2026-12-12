/** The evidence trail of one run: each number it reports, and the records and files under it. */
import { useEffect, useMemo, useState } from 'react';
import { Download, ExternalLink, FileQuestion, FileX2 } from 'lucide-react';
import { Badge, Button, Card, Empty, Hash, KeyValues, Loading, Notice, StatusGlyph, cx, statusLabel } from '../../ui';
import { IntervalBar, SeedGrid } from '../../ui/charts';
import { bytes, dateTime, humanize, plural } from '../../ui/format';
import { Page } from '../../shell/Page';
import { recordHref, to } from '../../shell/router';
import { fileName, saveBlob, useLoad, type RunRow, type RunTrace } from '../../studio/records';
import { LineagePicture } from './LineagePicture';
import { episodesOf, heldOut, isInterval, lineageOf, splitLabel, supportOf, type Support, type TraceNumber } from './evidence';
import { isWorking, kindName, methodName, outcomeLabel, outcomeOf, outcomeTone, range, took, verdictName } from '../../studio/runs';

const HOME: Record<string, string> = { experiment: 'Open in Workspace', comparison: 'Open in Compare', 'teacher-student': 'Open in Teacher → Student', scene: 'Open in Scene builder', study: 'Open in Studies' };

export function Trace({ kind, id, runs }: { kind: string; id: string; runs?: RunRow[] }) {
  const { value: trace, error, reload, poll } = useLoad<RunTrace>(`/runs/${encodeURIComponent(kind)}/${encodeURIComponent(id)}`);
  const row = trace?.run ?? runs?.find(run => run.id === id && run.kind === kind);
  const active = !!row && isWorking(row);
  useEffect(() => {
    if (!active) return;
    const timer = setInterval(() => { if (!document.hidden) poll(); }, 4000);
    return () => clearInterval(timer);
  }, [active, poll]);
  const home = recordHref(kind, id);
  return (
    <Page screen="runs" title={row?.name ?? 'Run'} badge={row && <Badge tone={outcomeTone(row)} dot>{outcomeLabel(row)}</Badge>}
      actions={trace && <>
        <Button icon={Download} title="This page's records, numbers, paths and hashes as one JSON file" onClick={() => saveBlob(new Blob([JSON.stringify(trace, null, 2)], { type: 'application/json' }), fileName(row!.name, 'run') + '-evidence.json')}>Save as JSON</Button>
        {home && <a className="btn primary" href={home}><ExternalLink size={15} />{HOME[kind]}</a>}
      </>}>
      {error && <Empty icon={FileQuestion} title="This run could not be opened" action={<div className="row"><Button onClick={reload}>Try again</Button><a className="btn" href={to('runs')}>All runs</a></div>}>{/not found/i.test(error) ? `The studio has no run of this kind with the id ${id}.` : error}</Empty>}
      {!trace && !error && <Loading label="Counting the stored verdicts again and hashing the files…" />}
      {trace && <Trail trace={trace} runs={runs} />}
    </Page>
  );
}

function Trail({ trace, runs }: { trace: RunTrace; runs?: RunRow[] }) {
  const { run, numbers } = trace;
  const [chosen, setChosen] = useState<number | null>(numbers.length ? 0 : null);
  const number = chosen === null ? undefined : numbers[chosen];
  const support = useMemo(() => (number ? supportOf(trace, number) : undefined), [trace, number]);
  const lit = useMemo(() => new Set([...(support?.records ?? []), ...(support?.files ?? []), ...(support && run.kind === 'scene' ? (run.checks ?? []).map((_, index) => 'check-' + index) : [])]), [support, run]);
  const parentName = run.parent && runs?.find(item => item.id === run.parent!.id)?.name;
  const lineage = useMemo(() => {
    const picture = lineageOf(trace);
    // The trail of one condition only knows the comparison's id; the list knows its name.
    if (parentName) for (const column of picture.columns) for (const cell of column.cells) for (const node of cell.nodes) if (node.id === run.parent!.id) node.label = parentName;
    return picture;
  }, [trace, parentName, run.parent]);
  const pick = (index: number) => setChosen(current => (current === index ? null : index));
  const failed = run.error;
  return (
    <div className="stack">
      <div className="rt-top">
        <p className="rt-facts"><span>{kindName(run.kind)}{methodName(run) && `, ${methodName(run)}`}</span><span>Created <span className="num">{dateTime(run.created_at)}</span></span><span>Took <span className={run.seconds === null ? undefined : 'num'}>{took(run)}</span>{run.seconds !== null && run.seconds_include_queue && <span className="muted"> with any time in the queue</span>}</span><span>Id <Hash value={run.id} /></span></p>
        {failed && <Notice tone={outcomeOf(run) === 'failed' ? 'fail' : 'warn'} role="status" title={outcomeOf(run) === 'failed' ? 'The run stopped with an error.' : `The run was ${run.status}.`}><span className="rt-reason">{run.error}</span></Notice>}
        {!failed && run.kind === 'study' && run.verdict && <p className="soft rt-note">Result of the confirm phase. {run.verdict}.</p>}
        {!failed && run.note && (run.kind !== 'experiment' || run.withheld) && <p className="soft rt-note">{run.verdict && run.kind === 'teacher-student' && <strong>{verdictName(run.verdict)}. </strong>}{run.note.startsWith(run.name + ': ') ? run.note.slice(run.name.length + 2) : run.note}</p>}
      </div>
      <div className="rt">
        <div className="stack">
          <Numbers trace={trace} chosen={chosen} onChoose={pick} />
          {trace.checks.length > 0 && <Digests checks={trace.checks} weights={run.kind === 'teacher-student'} />}
          <MadeBy run={run} />
        </div>
        <div className="stack">
          <Card title="Where it came from" sub={number ? `Marked: what “${number.label}” rests on` : 'Stored records, from source to verdict'}><LineagePicture lineage={lineage} lit={lit} number={chosen} onNumber={pick} /></Card>
          {number && support && <Recount trace={trace} number={number} support={support} />}
          <Files trace={trace} lit={support?.files} />
        </div>
      </div>
    </div>
  );
}

const shown = (value: TraceNumber['value']) => (value === null ? 'none' : isInterval(value) ? range(value) : value);
/** A count is shown with what it was counted from when the stored fields say so. */
const headline = (run: RunRow, number: TraceNumber) => (run.kind === 'teacher-student' ? String(number.inputs[0]?.value ?? shown(number.value)) : run.kind === 'scene' && number.inputs.length ? `${shown(number.value)} of ${number.inputs.length}` : String(shown(number.value)));

function Agreement({ trace, number }: { trace: RunTrace; number: TraceNumber }) {
  if (number.matches === true) return <p className="rt-agree"><StatusGlyph status="pass" size={13} />Recount matches the reported {shown(number.reported)}</p>;
  if (number.matches === false) return <p className="rt-agree fail"><StatusGlyph status="fail" size={13} />Recount gives {shown(number.value)}, the run reported {shown(number.reported)}</p>;
  if (trace.run.kind === 'teacher-student') return <p className="rt-agree warn"><StatusGlyph status="warning" size={13} />Stored count, cannot be recounted</p>;
  return null;
}

function Numbers({ trace, chosen, onChoose }: { trace: RunTrace; chosen: number | null; onChoose: (index: number) => void }) {
  const { run, numbers } = trace;
  if (!numbers.length) return <Card title="Numbers"><p className="soft">{run.withheld ? 'Held back until every attempt of this confirm phase has finished.' : outcomeOf(run) === 'active' ? 'No number has been reported yet.' : outcomeOf(run) === 'completed' ? 'This run stored no number.' : 'This run stopped before it reported a number.'}</p></Card>;
  const unchecked = run.kind !== 'teacher-student' && numbers.every(number => number.matches === null);
  return (
    <Card title="Numbers" sub={run.kind === 'teacher-student' ? 'Passes on held-out starts. Choose one to mark what it rests on' : 'Choose one to mark what it rests on'} flush foot={unchecked ? <span>Counted just now from the stored {run.kind === 'scene' ? 'check results' : 'first verdicts'}. The run keeps no separate total to compare with.</span> : undefined}>
      <ul className="list rt-numbers">{numbers.map((number, index) => {
        const { group, name } = splitLabel(number.label);
        const fresh = group && (index === 0 || splitLabel(numbers[index - 1].label).group !== group);
        return <li key={number.label}>
          {fresh && <h3>{group}</h3>}
          <button type="button" className="list-item" aria-pressed={chosen === index} aria-current={chosen === index || undefined} onClick={() => onChoose(index)}>
            <span className="row between"><strong>{run.kind === 'teacher-student' && <i className={cx('key-dot', 'tone-' + heldOut(number).who)} />}{name.replace(', held-out passes', '')}</strong><b className="num">{headline(run, number)}</b></span>
            <span className="hint"><Formula text={number.formula[0].toUpperCase() + number.formula.slice(1)} /></span>
            <Agreement trace={trace} number={number} />
          </button>
        </li>;
      })}</ul>
    </Card>
  );
}
/** Formulas mark stored values with backticks. */
const Formula = ({ text }: { text: string }) => <>{text.split('`').map((part, index) => (index % 2 ? <code key={index}>{part}</code> : part))}</>;

type HeldOut = { episodes: number; passes: number; ci95?: [number, number]; per_seed?: { seed: number; passed: boolean; not_judged?: boolean }[] };
/** Follow a stored field path such as `iterations[1].holdout`. */
const read = (record: unknown, path: string) => path.split(/[.[\]]+/).filter(Boolean).reduce<unknown>((value, key) => (value as Record<string, unknown> | undefined)?.[key], record) as HeldOut | undefined;

function Recount({ trace, number, support }: { trace: RunTrace; number: TraceNumber; support: Support }) {
  const teacher = trace.run.kind === 'teacher-student';
  const stored = useLoad<unknown>(teacher ? '/teacher-student/runs/' + trace.run.id : null);
  const field = support.inputs[0]?.field;
  const split = teacher && stored.value && field ? read(stored.value, field) : undefined;
  const count = (status: string) => support.inputs.filter(input => input.value === status).length;
  const other = support.inputs.length - count('pass') - count('fail');
  const { group, name } = splitLabel(number.label);
  const formula = number.formula[0].toUpperCase() + number.formula.slice(1);
  const title = `${name}: ${headline(trace.run, number)}`;
  const sub = support.from.length ? <>Computed from {support.from.map((label, index) => <span key={label}>{index > 0 && ' and '}“{splitLabel(label).name}”</span>)}, which rest on these fields</> : <>{group && `${group}. `}<Formula text={formula} /></>;
  return (
    <Card title={title} sub={sub} tools={!teacher && <span className="small muted"><span className="num">{count('pass')}</span> pass, <span className="num">{count('fail')}</span> fail{other > 0 && <>, <span className="num">{other}</span> not resolved</>}</span>}>
      {teacher ? <div className="stack tight">
        <p className="rt-field"><code>{field}</code><span className="muted"> in the stored run</span></p>
        {stored.loading && <p className="hint" role="status">Reading the stored run…</p>}
        {stored.error && <p className="hint" role="alert">The stored run could not be read: {stored.error}</p>}
        {split && <div className="rt-split">
          {split.per_seed?.length ? <div><SeedGrid size="lg" label="Held-out starts" cells={split.per_seed.map(item => ({ key: String(item.seed), seed: item.seed, status: item.not_judged ? 'unknown' : item.passed ? 'pass' : 'fail' }))} />
            <p className="hint">{split.per_seed.length} stored rows, seeds <span className="num">{split.per_seed[0].seed}</span> to <span className="num">{split.per_seed[split.per_seed.length - 1].seed}</span>. Filled passed, outlined failed{split.per_seed.some(item => item.not_judged) && ', hatched was not judged'}.</p></div>
            : <p className="hint">This run kept only the totals: {split.passes} passes in {split.episodes} held-out starts. There is nothing to count again, so the number is shown as stored.</p>}
          {split.ci95 && <div className="rt-ci"><IntervalBar rate={split.passes / split.episodes} ci={split.ci95} who={heldOut(number).who} label={heldOut(number).name} /><span className="small"><span className="num">{range(split.ci95)}</span> <span className="muted">95% interval, stored</span></span></div>}
        </div>}
      </div> : support.inputs.length ? <ul className="rt-inputs">{support.inputs.map((input, index) => <li key={input.id + input.field}>
        <StatusGlyph status={String(input.value)} size={14} />
        <span className="grow"><span className="truncate">{input.label ? humanize(input.label) : input.seed === undefined ? `Episode ${index + 1}` : <>Seed <span className="num">{input.seed}</span></>}</span><code className="truncate" title={`${input.kind} ${input.id}: ${input.field}`}>{input.field.replace(/^verification\.(.+)\.status$/, '$1')}</code></span>
        <span className="small">{statusLabel(String(input.value))}</span>
        {input.kind === 'evaluation' && <Hash value={input.id} length={8} />}
      </li>)}</ul> : <p className="soft">No stored field was named for this number.</p>}
    </Card>
  );
}

function Files({ trace, lit }: { trace: RunTrace; lit?: Set<string> }) {
  const { files } = trace;
  const missing = files.filter(file => !file.exists).length;
  const seeds = useMemo(() => new Map(episodesOf(trace).map(episode => [episode.episode_id, episode])), [trace]);
  if (!files.length) return <Card title="Evidence files"><Empty compact icon={FileX2} title="No evidence file">{outcomeOf(trace.run) === 'active' ? 'Files appear here when the run stores its first recording.' : 'This run stopped before it stored a recording. The reason it gave is at the top of this page.'}</Empty></Card>;
  return (
    <Card title="Evidence files" sub={lit ? `${lit.size} of ${plural(files.length, 'file')} under the chosen number` : plural(files.length, 'file')} flush tools={missing > 0 ? <Badge tone="fail" dot>{missing} missing</Badge> : <Badge tone="pass" dot>All present</Badge>}
      foot={<span>Paths are inside the studio's data folder. Hashes are of the bytes on disk now and are not compared with earlier ones, so a hash identifies a file but does not show that it never changed.</span>}>
      <div className="table-wrap"><table className="table dense rt-files" aria-label="Evidence files">
        <thead><tr><th>File</th><th>Path</th><th className="right">Size</th><th>SHA-256</th></tr></thead>
        <tbody>{files.map(file => {
          const episode = file.record ? seeds.get(file.record.id) : undefined;
          return <tr key={file.path} aria-selected={lit?.has(file.path) || undefined}>
            <td><span>{file.role}</span>{episode && <p>{[episode.condition, episode.seed !== null && `seed ${episode.seed}`].filter(Boolean).join(', ')}</p>}</td>
            <td><code title={file.path}>{file.path}</code></td>
            <td className="num right">{file.exists ? bytes(file.bytes) : '—'}</td>
            <td>{file.exists ? <Hash value={file.sha256} length={16} /> : <Badge tone="fail" dot>Missing</Badge>}</td>
          </tr>;
        })}</tbody>
      </table></div>
    </Card>
  );
}

function Digests({ checks, weights }: { checks: RunTrace['checks']; weights: boolean }) {
  return (
    <Card title={weights ? 'Checkpoint digests' : 'Digests'} sub={weights ? 'Taken again from the saved weights and training sets' : 'Taken again from the stored record'}>
      <ul className="rt-digests">{checks.map(check => <li key={check.label}>
        <p className={cx('rt-agree', !check.ok && 'fail')}><StatusGlyph status={check.ok ? 'pass' : 'fail'} size={14} /><strong>{check.ok ? 'Matches' : check.recomputed ? 'Does not match' : 'Could not be read'}</strong></p>
        <p className="soft">{check.label.replace(/^(Weights|Training set) of .*?(?: · )?(?:iter (\d+)(.*))?$/, (whole, what, iteration, rest) => (iteration ? `${what}, iteration ${iteration}${rest}` : whole))}</p>
        <KeyValues items={[['Recorded', <Hash value={check.recorded} length={14} />], !check.ok && ['Now', check.recomputed ? <Hash value={check.recomputed} length={14} /> : check.note]]} />
      </li>)}</ul>
    </Card>
  );
}

function MadeBy({ run }: { run: RunRow }) {
  const { runtime } = run;
  if (!runtime) return <Card title="Code that made it"><p className="soft">Not recorded. This run is older than the studio's record of code revision and library versions, so they cannot be stated.</p></Card>;
  return (
    <Card title="Code that made it" sub="Recorded by the server when the run was made">
      <KeyValues items={[['Revision', <Hash value={runtime.revision} length={12} />], ['Local edits', runtime.dirty === null ? 'not recorded' : runtime.dirty ? 'yes, the revision alone does not reproduce it' : 'none'], ['MuJoCo', <span className="num">{runtime.mujoco ?? 'not recorded'}</span>], ['NumPy', <span className="num">{runtime.numpy ?? 'not recorded'}</span>], ['Python', <span className="num">{runtime.python}</span>]]} />
    </Card>
  );
}
