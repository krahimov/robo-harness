/** The protocol receipt, the arms on one axis and the seed matrix, shared by the form and the study page. */
import { Fragment, type ReactNode } from 'react';
import { Badge, Hash, KeyValues, More, Notice, cx } from '../../ui';
import { IntervalAxis, IntervalBar } from '../../ui/charts';
import { adapterName, embodimentName, percent, plural } from '../../ui/format';
import { seedSpan } from '../../studio/comparisons';
import { range } from '../../studio/runs';
import { to } from '../../shell/router';
import { DECISIONS, PHASE_NAMES, PHASES, pValue, whoIs, type ArmRun, type Note, type Protocol, type Result } from './studies';

export const Warnings = ({ notes }: { notes: Note[] }) => <>{notes.filter(note => note.tone === 'warn').map(note => <Notice key={note.text} tone="warn">{note.text}</Notice>)}</>;
export function Limits({ notes }: { notes: Note[] }) {
  const limits = notes.filter(note => note.tone !== 'warn');
  return limits.length ? <div className="st-limits"><h3 className="st-h3">What it can and cannot show</h3><ul>{limits.map(note => <li key={note.text} className="hint">{note.text}</li>)}</ul></div> : null;
}
export const Baseline = () => <Badge outline title="Replay repeats a recorded trajectory. It does not learn and it is not in-context learning.">replay, a baseline</Badge>;

/** Seed ranges that only break between ranges. */
export const Spans = ({ blocks }: { blocks: string[] }) => <span className="num">{blocks.map((block, index) => <Fragment key={block}>{index > 0 && ', '}<span className="st-span">{block}</span></Fragment>)}</span>;

/** Every input of the protocol hash. */
export function ProtocolReceipt({ protocol, sha256 }: { protocol: Protocol; sha256: string }) {
  const { decision, scene, judge, task } = protocol;
  return (
    <div>
      <div className="st-digest"><span className="small muted">SHA-256 of the protocol</span><code>{sha256}</code></div>
      <ul className="st-arms">
        {protocol.arms.map(arm => (
          <li key={arm.name}>
            <div className="row wrap"><i className={cx('key-dot', 'tone-' + whoIs(arm.adapter))} /><strong>{arm.name}</strong>{arm.name === protocol.reference_arm && <Badge>reference</Badge>}{arm.baseline ? <Baseline /> : <span className="small muted">{adapterName(arm.adapter)}, {arm.context_strategy === 'contact_aware' ? 'contact-aware' : 'uniform'} context</span>}</div>
            {arm.demonstrations.length ? arm.demonstrations.map(demo => <div key={demo.id} className="st-demo"><a href={to('demonstrations', demo.id)} className="truncate">{demo.name}</a><span className="num muted">seed {demo.seed}</span><Hash value={demo.recording_sha256} length={8} /></div>) : <p className="hint">No demonstrations in context.</p>}
          </li>
        ))}
      </ul>
      <KeyValues items={[
        ['Judge', <a href={to('judges', judge.id)}>{judge.name} v{judge.version}</a>],
        ['Task', `${task.name} v${task.version ?? 1}`],
        ['Scene', <>{embodimentName(scene.embodiment)}, <span className="num">±{(scene.variation * 100).toFixed(1).replace('.0', '')}<span className="unit">cm</span></span></>],
        ['Horizon', <span className="num">{protocol.horizon_steps}<span className="unit">steps</span></span>],
        ...PHASES.map((phase): [string, ReactNode] => {
          const { seeds_by_attempt: blocks, episodes_per_arm: size } = protocol.phases[phase];
          return [`${PHASE_NAMES[phase]} seeds`, <><Spans blocks={[seedSpan(blocks[0])]} /> <span className="muted">{size} per arm</span>{blocks.length > 1 && <><br /><span className="muted">further attempts </span><Spans blocks={blocks.slice(1).map(seedSpan)} /></>}</>];
        }),
        ['Decision', <>p ≤ <span className="num">{Number(decision.threshold.toPrecision(3))}</span>{decision.comparisons > 1 && <span className="muted"> ({decision.alpha} / {decision.comparisons} arms)</span>}</>],
      ]} />
      <More summary="Gates and decision rule in full">
        <dl className="st-rule">{([...PHASES.map(phase => [`${PHASE_NAMES[phase]} gate`, protocol.phases[phase].gate] as const), ['Test', decision.test], ['Source', decision.source], ['Correction', decision.correction], ['Better', decision.better], ['Worse', decision.worse], ['No difference shown', decision.no_difference_shown], ['Inconclusive', decision.inconclusive]] as const).map(([key, text]) => <Fragment key={key}><dt>{key}</dt><dd>{text}</dd></Fragment>)}</dl>
      </More>
    </div>
  );
}

/** Arms on one 0 to 100% axis. The thin line marks the reference arm's rate. */
export function ArmIntervals({ arms, reference }: { arms: Pick<ArmRun, 'name' | 'adapter' | 'baseline' | 'passes' | 'resolved' | 'rate' | 'ci95' | 'unresolved'>[]; reference: string }) {
  const mark = arms.find(arm => arm.name === reference)?.rate;
  return (
    <div className="st-axis">
      {arms.map(arm => (
        <div key={arm.name} className="st-arm">
          <div className="row wrap"><i className={cx('key-dot', 'tone-' + whoIs(arm.adapter))} /><span className="st-name">{arm.name}</span>{arm.name === reference && <Badge>reference</Badge>}{arm.baseline && <Baseline />}</div>
          <div className="st-rate num"><b>{percent(arm.rate)}</b><span>{arm.passes} of {arm.resolved}</span><span className="muted">{arm.ci95 ? range(arm.ci95) : 'no interval'}</span></div>
          <IntervalBar rate={arm.rate} ci={arm.ci95} who={whoIs(arm.adapter)} reference={mark} label={arm.name} />
          {arm.unresolved > 0 && <p className="hint">{plural(arm.unresolved, 'attempt')} without a pass or fail verdict, left out of the rate.</p>}
        </div>
      ))}
      <IntervalAxis />
    </div>
  );
}

export function Decisions({ result }: { result: Result }) {
  return (
    <ul className="st-decisions">
      {result.arms.filter(arm => !arm.reference).map(arm => {
        const [tone, label] = DECISIONS[arm.decision!];
        const pair = arm.paired!;
        return (
          <li key={arm.name}>
            <div className="row wrap"><Badge tone={tone} dot>{label}</Badge><strong>{arm.name}</strong><span className="muted">against {result.reference_arm}</span></div>
            <p className="soft">{arm.sentence}</p>
            <dl className="st-pairs">
              <div><dt>Only this arm passed</dt><dd className="num">{pair.arm_only}</dd></div><div><dt>Only the reference passed</dt><dd className="num">{pair.reference_only}</dd></div>
              <div><dt>Both passed</dt><dd className="num">{pair.both}</dd></div><div><dt>Neither passed</dt><dd className="num">{pair.neither}</dd></div>
              <div><dt>Exact two-sided p</dt><dd className="num">{pValue(pair.p_two_sided)}</dd></div><div><dt>Threshold</dt><dd className="num">{Number(result.threshold.toPrecision(3))}</dd></div>
            </dl>
          </li>
        );
      })}
    </ul>
  );
}

const WORDS: Record<string, string> = { pass: 'passed', fail: 'failed', unknown: 'judge could not tell', error: 'judge error', pending: 'no verdict' };
/** One column per seed, so a reader can see on which starts the arms disagree. Every cell opens its recording. */
export function SeedMatrix({ arms, reference }: { arms: ArmRun[]; reference: string }) {
  const base = arms.find(arm => arm.name === reference);
  return (
    <div className="table-wrap" tabIndex={0} role="group" aria-label="Verdict per seed and arm">
      <table className="st-matrix">
        <thead><tr><th scope="col">Seed</th>{arms[0].cells.map(cell => <th key={cell.seed} scope="col" className="num"><span>{cell.seed}</span></th>)}</tr></thead>
        <tbody>{arms.map(arm => (
          <tr key={arm.name}><th scope="row"><span className="clamp-2">{arm.name}</span></th>{arm.cells.map((cell, index) => {
            const other = base?.cells[index]?.status;
            const differs = arm !== base && cell.status === 'pass' && other === 'fail' ? '+' : arm !== base && cell.status === 'fail' && other === 'pass' ? '−' : '';
            const text = `${arm.name}, seed ${cell.seed}: ${WORDS[cell.status] ?? cell.status}${differs && `. The reference ${WORDS[other!]}`}`;
            return <td key={cell.seed}>{cell.episode_id ? <a className={cx('seed', cell.status)} href={to('workspace', arm.experiment_id, cell.episode_id)} title={text + '. Open the recording'} aria-label={text} /> : <span className={cx('seed', cell.status)} title={text} />}<small aria-hidden>{differs}</small></td>;
          })}</tr>
        ))}</tbody>
      </table>
    </div>
  );
}
export const MatrixKey = () => <p className="hint st-key"><span><i className="seed pass" />passed</span><span><i className="seed fail" />failed</span><span><i className="seed unknown" />no verdict</span><span><b>+</b>only this arm passed</span><span><b>−</b>only the reference passed</span></p>;
