/** What the scene check (preflight) found. Shown live while a run is set up, and from the record on a past run. */
import { useState, type ReactNode } from 'react';
import { Check, Copy } from 'lucide-react';
import { Button, KeyValues, StatusGlyph } from '../../ui';
import { Meter, type Who } from '../../ui/charts';
import type { TsAssist, TsNotice, TsPreflight } from '../../types';
import { realizedText, short } from '../../studio/teacher';

const list = (items?: string[] | null) => (items?.length ? items.join(', ') : 'none reported');

async function copyText(text: string) {
  try { await navigator.clipboard.writeText(text); return true; } catch {
    const area = document.createElement('textarea');
    area.value = text; area.style.position = 'fixed'; area.style.opacity = '0';
    document.body.appendChild(area); area.select();
    let done = false;
    try { done = document.execCommand('copy'); } catch { done = false; }
    area.remove();
    return done;
  }
}

function CopyFix({ text }: { text: string }) {
  const [state, setState] = useState<boolean>();
  return <Button size="sm" icon={state ? Check : Copy} title="Copies a request you can paste into Scene builder as a follow-up, to have the scene's author fix this" onClick={async () => { setState(await copyText(text)); setTimeout(() => setState(undefined), 2500); }}>{state === undefined ? 'Copy fix request' : state ? 'Copied' : 'Copy failed'}</Button>;
}

/** Blockers and warnings, each message exactly as the backend wrote it. */
export function Findings({ blockers, warnings }: { blockers: TsNotice[]; warnings: TsNotice[] }) {
  if (!blockers.length && !warnings.length) return null;
  const row = (notice: TsNotice, kind: 'Blocker' | 'Warning', index: number) => (
    <li key={kind + index}>
      <StatusGlyph status={kind === 'Blocker' ? 'fail' : 'warning'} />
      <div className="grow"><div className="row wrap between"><span><strong>{kind}</strong> <code className="muted">{notice.code}</code></span>{notice.fix_prompt && <CopyFix text={notice.fix_prompt} />}</div><p>{notice.message}</p></div>
    </li>
  );
  return <ul className="tc-findings">{blockers.map((notice, index) => row(notice, 'Blocker', index))}{warnings.map((notice, index) => row(notice, 'Warning', index))}</ul>;
}

/** Shown whenever the scene's controller was caught writing simulator state other than actuator commands. */
export function StateWrites({ assist }: { assist?: TsAssist | null }) {
  if (!assist?.detected) return null;
  const failed = assist.failed_checks_with_writes_reverted ?? [];
  return (
    <div className="tc-writes" role="note">
      <h4>The controller writes simulator state directly</h4>
      <KeyValues left items={[
        ['Physics steps with a write', <><span className="num">{assist.steps} of {assist.total_steps}</span>{assist.first_t !== null && assist.first_t !== undefined && <span className="muted">, first at {short(assist.first_t)} s</span>}</>],
        ['State written', <code>{list(assist.channels)}</code>], ['Joints', <code>{list(assist.joints)}</code>], ['Bodies', <code>{list(assist.bodies)}</code>],
        failed.length > 0 && ['Checks that fail with the writes turned off', <code>{failed.join(', ')}</code>],
        assist.model_mutated && ['Model', 'The scene also changed the MuJoCo model while the episode ran.'],
      ]} />
      <p className="hint">A student can only send actuator commands, so it cannot reproduce these writes. In Teacher → Student rollouts every such write is reverted, an episode in which one was detected never counts as passed, and a run in which one is found stops as blocked.</p>
    </div>
  );
}

const Verdict = ({ good, children }: { good: boolean; children: ReactNode }) => <li><StatusGlyph status={good ? 'pass' : 'fail'} size={14} /><span>{children}</span></li>;
const Share = ({ who, name, passes, of }: { who: Who; name: string; passes: number; of: number }) => <div className="tc-share"><span><i className={'key-dot tone-' + who} />{name}</span><Meter who={who} value={passes} max={of} label={`${name}: ${passes} of ${of}`} /><span className="num">{passes}/{of}</span></div>;

export function SceneCheck({ report, findings = true }: { report: TsPreflight; findings?: boolean }) {
  const { control, probe, nominal, robot_view: camera } = report;
  const writes = !!report.assist?.detected;
  const selected = !!nominal.replay?.passed;
  const idle = nominal.null_policy?.passed_checks ?? [];
  const failed = (side: { passed: boolean; failed_checks: string[] }) => side.passed ? 'passes' : <>fails{side.failed_checks.length > 0 && <> (<code>{side.failed_checks.join(', ')}</code>)</>}</>;
  return (
    <div className="stack" style={{ gap: 14 }}>
      {findings && <Findings blockers={report.blockers} warnings={report.warnings} />}
      {findings && <StateWrites assist={report.assist} />}
      {(!writes || nominal.replay || nominal.null_policy) && <div>
        <h4>At the nominal start</h4>
        <ul className="tc-verdicts">
          {!writes && <Verdict good={nominal.teacher.passed}>The scripted controller {failed(nominal.teacher)}.</Verdict>}
          {nominal.replay && <Verdict good={nominal.replay.passed}>A replay of its logged commands {failed(nominal.replay)}.</Verdict>}
          {nominal.null_policy && <Verdict good={!nominal.null_policy.passed}>A do-nothing policy passes {idle.length ? <code>{idle.join(', ')}</code> : 'none of the task checks'}.</Verdict>}
        </ul>
      </div>}
      {probe && <div>
        <h4>At {probe.episodes} test starts <span className="muted">{probe.valid_starts} valid, {probe.distinct_starts} distinct from the nominal start</span></h4>
        <div className="tc-shares">
          <Share who="teacher" name="Scripted controller" passes={probe.teacher_passes} of={probe.valid_starts} />
          <Share who="replay" name="Open-loop replay" passes={probe.replay_passes} of={probe.valid_starts} />
          {probe.idle_passes !== undefined && <Share who="neutral" name="Doing nothing" passes={probe.idle_passes} of={probe.valid_starts} />}
          {probe.own_command_replay && <Share who="neutral" name="Own commands, held per tick" passes={probe.own_command_replay.passes} of={probe.own_command_replay.starts} />}
        </div>
      </div>}
      <KeyValues left items={[
        control && [selected ? 'Control rate' : 'Scene rate', <><span className="num">{control.hz ?? '—'}<span className="unit">Hz</span></span>, {control.ticks ?? '—'} ticks over {control.duration_s ?? '—'} s. <span className="muted">{!selected ? 'No control rate was selected.' : control.raised_from_hz ? `Raised from ${control.raised_from_hz} Hz: at that rate a test start's own commands did not reproduce its pass.` : 'The lowest rate at which replaying the logged commands passes at the nominal start.'}</span></>],
        control && ['Size', `${control.obs_dim ?? '—'} observation values, ${control.act_dim ?? '—'} actuators`],
        ['Objects the harness moves', report.perturbable_bodies.length ? <code>{report.perturbable_bodies.join(', ')}</code> : 'none'],
        probe && ['Realized offsets', realizedText(probe.realized)],
        camera !== undefined && ['Robot camera', !camera?.camera ? 'no robot_view camera in this scene' : !Object.keys(camera.objects).length ? 'robot_view camera, but no movable object to report' : <ul>{Object.entries(camera.objects).map(([name, seen]) => <li key={name}><code>{name}</code> {seen.seen_at_start ? 'in view at the start' : 'not in view at the start'}, seen {Math.round(seen.seen_fraction * 100)}% of the nominal episode</li>)}</ul>],
      ]} />
    </div>
  );
}
