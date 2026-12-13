/** The held-out result: every policy on the same starts, on one axis, and what the pairing and the disturbance check say. */
import type { CSSProperties } from 'react';
import { Card, More, Notice, StatusGlyph, cx } from '../../ui';
import { IntervalAxis, IntervalBar, SeedGrid, type Who } from '../../ui/charts';
import { humanize, percent } from '../../ui/format';
import type { TsPaired, TsSplit } from '../../types';
import { bestOf, interval, isCode, isLive, pText, rate, rowsOf, type Run } from '../../studio/teacher';

/** A pass count with its interval in numbers and as a bar. */
export function Passes({ split, who, label }: { split: { passes: number; episodes: number; ci95?: [number, number] }; who: Who; label: string }) {
  const [low, high] = interval(split);
  return <div className="tc-passes"><IntervalBar who={who} rate={rate(split)} ci={[low, high]} label={label} /><span className="num">{percent(rate(split))}<span className="unit"><span className="tc-ci">95% interval </span>{Math.round(low * 100)} to {Math.round(high * 100)}%</span></span></div>;
}

const perSeed = (split?: TsSplit | null) => split?.per_seed ?? [];
const cellsOf = (split: TsSplit) => perSeed(split).map((item, index) => ({ key: String(item.seed), seed: item.seed, status: item.not_judged ? 'unknown' : item.passed ? 'pass' : 'fail', title: `Start ${index + 1}, seed ${item.seed}: ${item.not_judged ? 'not judged, the scripted controller raised an error' : item.passed ? 'passed' : 'failed'}` }));

/** Where the pair differs, in the same columns as the starts above. */
function Differences({ student, replay }: { student: TsSplit; replay: TsSplit }) {
  const other = new Map(perSeed(replay).map(item => [item.seed, item]));
  const marks = perSeed(student).map((item, index) => {
    const against = other.get(item.seed);
    const kind = item.not_judged || against?.not_judged || !against ? 'unjudged' : item.passed === against.passed ? 'same' : item.passed ? 'student' : 'replay';
    return { seed: item.seed, kind, title: `Start ${index + 1}: ${{ unjudged: 'not judged', same: 'same outcome', student: 'only the student passed', replay: 'only replay passed' }[kind]}` };
  });
  const count = (kind: string) => marks.filter(mark => mark.kind === kind).length;
  return <div className="seeds" role="img" aria-label={`Only the student passed ${count('student')} starts, only replay passed ${count('replay')}, same outcome on ${count('same')}`}>{marks.map(mark => <span key={mark.seed} className={cx('seed tc-mark', mark.kind)} title={mark.title} />)}</div>;
}

export function Comparison({ run }: { run: Run }) {
  const rows = rowsOf(run), best = bestOf(run), code = isCode(run);
  if (!rows.length) return null;
  const episodes = rows[0].holdout?.episodes ?? run.holdout_seeds.length;
  const teacherRan = run.iterations.some(item => item.iteration > 0);
  const seeded = rows.filter(row => perSeed(row.holdout).length);
  const starts = seeded.length > 1 ? perSeed(seeded[0].holdout).length : 0;
  // When no teacher iteration beat it, the 1-demo student is the one the verdict is about.
  const student = rows.find(row => row.who === (best?.iteration ? 'student' : 'one-demo') && (best?.iteration || run.result))?.holdout, replay = rows.find(row => row.who === 'replay')?.holdout;
  const paired = run.result?.paired_vs_replay;
  const unjudged = seeded.some(row => perSeed(row.holdout).some(item => item.not_judged));
  return (
    <Card flush title="Held-out starts" sub={`The same ${episodes} starts for every policy${starts ? ', one column per start' : ''}. No start here was used to train or to choose a student.`}>
      <table className="table tc-cmp" style={{ '--n': starts } as CSSProperties}>
        <thead><tr><th>Policy</th><th className="right">Passed</th><th>Pass rate, 95% interval<IntervalAxis /></th>{starts > 0 && <th><div className="tc-ruler num" aria-hidden>{Array.from({ length: starts }, (_, index) => <span key={index}>{index === 0 || (index + 1) % 4 === 0 ? index + 1 : ''}</span>)}</div><span className="sr-only">Each start</span></th>}<th className="right">Development</th></tr></thead>
        <tbody>
          {rows.map(row => (
            <tr key={row.who}>
              <th scope="row"><span><i className={'key-dot tone-' + row.who} />{row.name}</span><small>{row.note}</small></th>
              <td className="num right tc-count">{row.holdout ? <>{row.holdout.passes}<span>/{row.holdout.episodes}</span></> : '—'}</td>
              <td>{row.holdout ? <Passes split={row.holdout} who={row.who} label={row.name} /> : <span className="muted small">not measured yet</span>}</td>
              {starts > 0 && <td>{row.holdout && perSeed(row.holdout).length ? <SeedGrid label={row.name} cells={cellsOf(row.holdout)} /> : <span className="muted small">not recorded per start</span>}</td>}
              <td className="num right">{row.dev ? `${row.dev.passes}/${row.dev.episodes}` : '—'}</td>
            </tr>
          ))}
          {starts > 0 && student && replay && <tr className="tc-diff">
            <th scope="row"><span>Student against replay</span><small>Where only one of them passed</small></th>
            <td className="num right" />
            <td className="small soft">{paired ? <><span className="num">{pText(paired.p_value)}</span><span className="muted"> one-sided exact sign test</span></> : <span className="muted">{isLive(run) ? 'tested when the run ends' : 'no test was recorded'}</span>}</td>
            <td><Differences student={student} replay={replay} /></td>
            <td />
          </tr>}
        </tbody>
      </table>
      <div className="tc-notes">
        {starts > 0 && <p className="tc-legend"><span><i className="seed pass" />passed every check</span><span><i className="seed fail" />failed</span>{unjudged && <span><i className="seed unknown" />not judged: the scripted controller raised an error while that policy was driving</span>}{student && <><span><i className="seed tc-mark student" />only the student passed</span><span><i className="seed tc-mark replay" />only replay passed</span></>}</p>}
        {rows.filter(row => row.holdout?.shadow_errors).map(row => <Notice key={row.who} tone="warn" title={`${row.name}: ${row.holdout!.shadow_errors} held-out ${row.holdout!.shadow_errors === 1 ? 'episode was' : 'episodes were'} not judged.`}>The scripted controller raised an error while shadowing, so the task checks could not be trusted. Not counted as a pass, and never as a win for the other side.</Notice>)}
        {best?.iteration === 0 && <Notice title={teacherRan ? 'No teacher iteration beat the 1-demo student.' : isLive(run) ? 'Waiting for the first teacher iteration.' : 'No teacher iteration finished.'}>{teacherRan && 'The 1-demo student stays the best student. Selection used the development starts only.'}</Notice>}
        <p className="hint">{code ? <>The scripted teacher is the scene's own controller, which reads the live scene. Open-loop replay plays the nominal episode's commands back unchanged: it is not a learned policy and not in-context learning. The 1-demo student was trained on the nominal episode only, before any teacher iteration.</> : <>Replay plays one demonstration back: it is not a learned policy and not in-context learning. The 1-demo student was trained on that demonstration before any teacher iteration.</>}{best && best.iteration > 0 && (code ? ' The best student was selected on the development starts only; the held-out starts were not used to choose it.' : ' The best student was selected on the development starts, with the stress cases as the tie-breaker; the held-out starts were not used to choose it.')}{!starts && ' This run recorded pass counts only, not which start each policy failed.'}</p>
        {starts > 0 && <More summary="Failed starts by policy"><dl className="tc-failed">{seeded.map(row => { const failed = perSeed(row.holdout).map((item, index) => ({ ...item, index })).filter(item => !item.passed); return <div key={row.who}><dt>{row.name}</dt><dd className="num">{failed.length ? failed.map(item => `${item.index + 1}${item.not_judged ? ' (not judged)' : ''}`).join(', ') : 'none'}</dd></div>; })}</dl></More>}
      </div>
    </Card>
  );
}

function PairedCard({ paired, run }: { paired: TsPaired; run: Run }) {
  const parts = [
    { kind: 'student', name: 'Only the student passed', count: paired.student_only }, { kind: 'both', name: 'Both passed', count: paired.both },
    { kind: 'neither', name: 'Both failed', count: paired.neither }, { kind: 'replay', name: 'Only replay passed', count: paired.replay_only },
    ...(paired.not_judged ? [{ kind: 'unjudged', name: 'Not judged for replay or the student', count: paired.not_judged }] : []),
  ];
  const teacher = run.result?.teacher_vs_replay;
  const ahead = paired.p_value_direction === 'replay_over_student' ? 'replay over the student' : 'the student over replay';
  return (
    <Card title="Student against replay, start by start" sub="Only starts where one passed and the other failed count in the test.">
      <div className="stack" style={{ gap: 12 }}>
        <div className="tc-split" role="img" aria-label={parts.map(part => `${part.name}: ${part.count}`).join(', ')}>{parts.filter(part => part.count).map(part => <span key={part.kind} className={part.kind} style={{ flexGrow: part.count }} title={`${part.name}: ${part.count}`} />)}</div>
        <dl className="tc-parts">{parts.map(part => <div key={part.kind}><dt><i className={'tc-swatch ' + part.kind} />{part.name}</dt><dd className="num">{part.count}</dd></div>)}</dl>
        <p className="tc-p"><strong className="num">{pText(paired.p_value)}</strong><span>one-sided exact sign test for {ahead}{paired.p_value_two_sided !== undefined && <>; two-sided <span className="num">{pText(paired.p_value_two_sided)}</span></>}</span></p>
        {teacher && <p className="hint">Scripted teacher against replay on the same starts: only the teacher passed {teacher.teacher_only}, only replay passed {teacher.replay_only}, both passed {teacher.both}, both failed {teacher.neither}{teacher.not_judged ? `, not judged ${teacher.not_judged}` : ''}.</p>}
      </div>
    </Card>
  );
}

function DisturbanceCard({ run }: { run: Run }) {
  const check = run.result?.disturbance;
  if (!check) return <Card title="Object moved during the episode"><p className="hint">Not recorded for this run. A pass rate on held-out starts does not show whether the student reacts to anything that changes after the episode begins.</p></Card>;
  const rows = [{ who: 'teacher' as const, name: 'Scripted teacher', split: check.teacher }, { who: 'student' as const, name: 'Kept student', split: check.student }];
  return (
    <Card title="Object moved during the episode" sub={check.moved_in_both > 0 ? `Counted on the ${check.moved_in_both} of ${check.starts} held-out starts where it was moved for both.` : 'Not measured.'}>
      <div className="stack" style={{ gap: 12 }}>
        {check.moved_in_both > 0 && <div className="tc-moved">{rows.map(row => <div key={row.who}><span><i className={'key-dot tone-' + row.who} />{row.name}</span><span className="num tc-count">{row.split.passes}<span>/{row.split.episodes}</span></span><Passes split={row.split} who={row.who} label={row.name} /></div>)}</div>}
        <p className="soft small">{check.sentence}</p>
        <p className="hint">Run on the same held-out starts after the verdict was computed. One object the robot has not reached yet is moved once during the episode, the same move for the teacher and the student. It never changes the verdict.</p>
      </div>
    </Card>
  );
}

export function PairedEvidence({ run }: { run: Run }) {
  if (!run.result) return null;
  return <div className="page-grid cols-2 tc-pair"><PairedCard paired={run.result.paired_vs_replay} run={run} /><DisturbanceCard run={run} /></div>;
}

/** Fixture runs also test each policy under named changes to the physics. */
export function StressCases({ run }: { run: Run }) {
  const rows = rowsOf(run).filter(row => row.stress?.cases?.length);
  if (!rows.length) return null;
  const cases = rows[0].stress!.cases!;
  return (
    <Card flush title="Stress cases" sub="One episode per named case, with the same cases for every policy. A failed case names the checks that failed.">
      <div className="table-wrap"><table className="table dense tc-stress" aria-label="Stress cases">
        <thead><tr><th>Case</th>{rows.map(row => <th key={row.who}><span className="row"><i className={'key-dot tone-' + row.who} />{row.name}</span></th>)}</tr></thead>
        <tbody>
          {cases.map(item => <tr key={item.id}><td>{item.label}</td>{rows.map(row => {
            const found = row.stress!.cases!.find(other => other.id === item.id) as { passed: boolean; failed_checks?: string[] } | undefined;
            return <td key={row.who}>{found ? <span className="row"><StatusGlyph status={found.passed ? 'pass' : 'fail'} size={14} /><span className={cx('small', found.passed ? 'soft' : 'muted')}>{found.passed ? 'Passed' : found.failed_checks?.length ? found.failed_checks.map(humanize).join(', ') : 'Failed'}</span></span> : <span className="muted">—</span>}</td>;
          })}</tr>)}
          <tr><td className="soft">Passed</td>{rows.map(row => <td key={row.who} className="num">{row.stress!.passes}/{row.stress!.episodes}</td>)}</tr>
        </tbody>
      </table></div>
    </Card>
  );
}
