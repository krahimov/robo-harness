import DatasetRecord from './DatasetRecord';
import {PageActions, Switch, Badge, Card, Source as RecordLink, Empty} from './Studio';
import {useEffect,useMemo,useRef,useState,type ReactNode} from 'react';
import {Check,Copy,Download,FlaskConical,Loader2,Play,Plus,RefreshCw,Sparkles,Square} from 'lucide-react';
import {api,ApiError,type Scene,type CodeSceneOption,type TsAssist,type TsIteration,type TsNotice,type TsPolicy,type TsPreflight,type TsRandomization,type TsRealized,type TsRun,type TsSplit,type TsStatus} from './types';
import './teacher-student.css';

type Source='code'|'fixture';
// 'old' = the backend answered 404 for the scene list, so it predates authored-scene runs.
type Backend='checking'|'ready'|'old'|'error';
type Planner='claude'|'default';
type FixturePreset='block-to-tray'|'pen-into-open-pouch';
type PreflightState={phase:'idle'|'waiting'|'running'|'done'|'error';key?:string;report?:TsPreflight;error?:string};

const ACTIVE:string[]=['queued','running'];
const EXAMPLES:{key:string;label:string}[]=[{key:'gantry-reach',label:'Add gantry reach'},{key:'franka-pick-place',label:'Add Franka pick-and-place'}];
const VERDICTS={
  student_better:{label:'Student better than replay',badge:'pass'},
  no_difference:{label:'Difference from replay not established',badge:'unknown'},
  replay_better:{label:'Replay better than the student',badge:'fail'},
} as const;

const pct=(v?:number|null)=>v===undefined||v===null?'—':`${Math.round(v*100)}%`;
const cm=(m:number)=>(m*100).toFixed(1);
const num=(v:number)=>String(Math.round(v*1000)/1000);
const names=(items?:string[]|null)=>items&&items.length?items.join(', '):'none reported';

function wilson(passes:number,episodes:number):[number,number]{
  if(episodes<=0)return[0,1];
  const z=1.959964,p=passes/episodes,d=1+z*z/episodes;
  const centre=(p+z*z/(2*episodes))/d,half=z*Math.sqrt(p*(1-p)/episodes+z*z/(4*episodes*episodes))/d;
  return[Math.max(0,centre-half),Math.min(1,centre+half)];
}
// Code-scene splits carry the backend's interval; fixture splits do not, so it is computed here from the same counts.
function interval(split:TsSplit){
  const [lo,hi]=split.ci95??wilson(split.passes,split.episodes);
  return `${Math.round(lo*100)}–${Math.round(hi*100)}%`;
}
function failedSummary(split:TsSplit){
  const counts=new Map<string,number>();
  for(const failure of split.failures||[]){
    for(const check of failure.failed_checks||[])counts.set(check,(counts.get(check)||0)+1);
    if(failure.shadow_error)counts.set('scripted controller raised',(counts.get('scripted controller raised')||0)+1);
  }
  return [...counts].map(([check,n])=>`${check} ×${n}`).join(', ');
}
function rangeText(r:TsRandomization){
  const [lo,hi]=r.friction_scale;
  return `position ±${num(r.pos_xy_m*100)} cm · yaw ±${num(r.yaw_deg)}°`+(lo===1&&hi===1?' · friction unchanged':` · friction ×${num(lo)}–${num(hi)}`);
}
function realizedText(r:TsRealized){
  const [lo,hi]=r.friction_scale;
  return `up to ${cm(r.max_abs_dx_m)} cm in x and ${cm(r.max_abs_dy_m)} cm in y`+(r.max_abs_dyaw_deg>0?`, ${num(r.max_abs_dyaw_deg)}° yaw`:'')+(lo===1&&hi===1?'':`, friction ×${num(lo)}–${num(hi)}`);
}
function plannerLabel(run:TsRun){
  if(run.planner==='default'||run.teacher_model==='default-plan')return 'Default plan (no LLM)';
  return `${run.teacher_model} · ${run.teacher_effort} effort`;
}
// A revision keeps its parent's name, so the label says which revision it is, and marks a scene whose own
// Scene Builder checks did not pass or whose task checks are not its parent's.
function sceneLabel(s:CodeSceneOption){
  const when=s.created_at?new Date(s.created_at).toLocaleString(undefined,{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'}):'';
  const revision=s.revision?(s.revision.index>0?` · revision ${s.revision.index} of ${s.revision.of}`:' · original'):'';
  const marks=(ownChecksFailed(s)?' · did not pass its own checks':'')+(s.checks_changed?' · task checks changed':'');
  return `${s.name}${revision} · ${s.embodiment}${when?' · '+when:''}${marks}${s.selectable?'':' — '+(s.reason||'cannot be used')}`;
}
function ownChecksFailed(s:CodeSceneOption){return !!s.verification_status&&s.verification_status!=='pass';}
async function copyText(text:string){
  try{await navigator.clipboard.writeText(text);return true;}
  catch{
    const area=document.createElement('textarea');
    area.value=text;area.style.position='fixed';area.style.opacity='0';
    document.body.appendChild(area);area.select();
    let ok=false;
    try{ok=document.execCommand('copy');}catch{ok=false;}
    area.remove();
    return ok;
  }
}

// Blockers and warnings, with each message exactly as the backend wrote it.
function Notices({blockers,warnings}:{blockers:TsNotice[];warnings:TsNotice[]}){
  const [copied,setCopied]=useState<{key:string;ok:boolean}>();
  if(!blockers.length&&!warnings.length)return null;
  const row=(notice:TsNotice,kind:'blocker'|'warning',index:number)=>{
    const key=`${kind}-${index}`;
    const state=copied?.key===key?copied:undefined;
    return <div className={'ts-notice '+kind} key={key}>
      <div className="ts-notice-head">
        <strong>{kind==='blocker'?'Blocker':'Warning'}</strong><code>{notice.code}</code>
        {notice.fix_prompt&&<button className="button small" title="Copies a request you can paste into Scene Builder as a follow-up, to have the scene's author fix this" onClick={async()=>{const ok=await copyText(notice.fix_prompt||'');setCopied({key,ok});setTimeout(()=>setCopied(prev=>prev?.key===key?undefined:prev),2500);}}>
          {state?.ok?<Check size={12}/>:<Copy size={12}/>}{state?(state.ok?'Copied':'Copy failed'):'Copy fix request'}
        </button>}
      </div>
      <p>{notice.message}</p>
    </div>;
  };
  return <div className="ts-notices">{blockers.map((n,i)=>row(n,'blocker',i))}{warnings.map((n,i)=>row(n,'warning',i))}</div>;
}

// Shown whenever the scene's controller was caught writing simulator state other than actuator commands.
function StateWrites({assist}:{assist?:TsAssist|null}){
  if(!assist?.detected)return null;
  const failed=assist.failed_checks_with_writes_reverted||[];
  return <div className="ts-callout" role="note">
    <h4>The controller writes simulator state directly</h4>
    <dl className="ts-facts">
      <dt>Physics steps with a write</dt><dd>{assist.steps} of {assist.total_steps}{assist.first_t!==null&&assist.first_t!==undefined&&<small> · first at t = {num(assist.first_t)} s</small>}</dd>
      <dt>State written</dt><dd><code>{names(assist.channels)}</code></dd>
      <dt>Joints</dt><dd><code>{names(assist.joints)}</code></dd>
      <dt>Bodies</dt><dd><code>{names(assist.bodies)}</code></dd>
      {failed.length>0&&<><dt>Checks that fail with the writes turned off</dt><dd><code>{failed.join(', ')}</code></dd></>}
      {assist.model_mutated&&<><dt>Model</dt><dd>The scene also changed the MuJoCo model while the episode ran.</dd></>}
    </dl>
    <p>A student can only send actuator commands, so it cannot reproduce these writes. In Teacher → Student rollouts every such write is reverted, an episode in which one was detected never counts as passed, and a run in which one is found stops as blocked.</p>
  </div>;
}

function PreflightDetails({report}:{report:TsPreflight}){
  const control=report.control,probe=report.probe,nominal=report.nominal;
  const writes=!!report.assist?.detected;
  const rateSelected=!!nominal.replay?.passed;
  const idle=nominal.null_policy?.passed_checks||[];
  return <>
    <Notices blockers={report.blockers} warnings={report.warnings}/>
    <StateWrites assist={report.assist}/>
    <dl className="ts-facts">
      {control&&<><dt>{rateSelected?'Control rate':'Scene rate'}</dt><dd>{control.hz??'—'} Hz · {control.ticks??'—'} ticks over {control.duration_s??'—'} s <small>{!rateSelected?'(no control rate was selected)':control.raised_from_hz?`(raised from ${control.raised_from_hz} Hz: at that rate a test start's own commands did not reproduce its pass)`:'(lowest rate at which replaying the logged commands passes at the nominal start)'}</small></dd>
        <dt>Size</dt><dd>{control.obs_dim??'—'} observation values · {control.act_dim??'—'} actuators</dd></>}
      <dt>Objects the harness moves</dt><dd>{report.perturbable_bodies.length?<code>{report.perturbable_bodies.join(', ')}</code>:'none'}</dd>
      {(!writes||nominal.replay||nominal.null_policy)&&<><dt>Nominal start</dt><dd>
        {!writes&&<>Scripted controller {nominal.teacher.passed?'passes':`fails${nominal.teacher.failed_checks.length?' ('+nominal.teacher.failed_checks.join(', ')+')':''}`}. </>}
        {nominal.replay&&<>Replay of its logged commands {nominal.replay.passed?'passes':`fails${nominal.replay.failed_checks.length?' ('+nominal.replay.failed_checks.join(', ')+')':''}`}. </>}
        {nominal.null_policy&&<>A do-nothing policy passes {idle.length?<code>{idle.join(', ')}</code>:'none of the task checks'}.</>}
      </dd></>}
      {probe&&<>
        <dt>Test starts</dt><dd>{probe.valid_starts} of {probe.episodes} valid · {probe.distinct_starts} distinct from the nominal start</dd>
        <dt>Passed, of {probe.valid_starts} valid</dt><dd>scripted controller {probe.teacher_passes} · open-loop replay {probe.replay_passes}{probe.idle_passes!==undefined&&<> · doing nothing {probe.idle_passes}</>}{probe.own_command_replay&&<> · own commands held per tick {probe.own_command_replay.passes} of {probe.own_command_replay.starts}</>}</dd>
        <dt>Realized offsets</dt><dd>{realizedText(probe.realized)}</dd>
      </>}
      {report.robot_view!==undefined&&<><dt>Robot camera</dt><dd>{!report.robot_view?.camera?'no robot_view camera in this scene':Object.keys(report.robot_view.objects).length===0?'robot_view camera, but no movable object to report':Object.entries(report.robot_view.objects).map(([name,seen])=>`${name}: ${seen.seen_at_start?'in view at the start':'not in view at the start'}, seen ${Math.round(seen.seen_fraction*100)}% of the nominal episode`).join(' · ')}</dd></>}
    </dl>
  </>;
}

function SplitCard({eyebrow,title,holdout,dev,stress,note,best}:{eyebrow:string;title:string;holdout?:TsSplit|null;dev?:TsSplit|null;stress?:TsSplit|null;note?:ReactNode;best?:boolean}){
  return <article className={best?'best':undefined}>
    <span className="eyebrow">{eyebrow}</span><h3>{title}</h3>
    {holdout?<>
      <strong className="ts-count">{holdout.passes}/{holdout.episodes}<small>held-out starts</small></strong>
      <div className="comparison-bar"><span style={{width:pct(holdout.pass_rate)}}/></div>
      <p>{pct(holdout.pass_rate)} · 95% interval {interval(holdout)}</p>
    </>:<p>Not measured yet.</p>}
    {dev&&<p>Development starts: {dev.passes}/{dev.episodes}</p>}
    {!!holdout?.shadow_errors&&<p className="ts-card-note">{holdout.shadow_errors} held-out episode{holdout.shadow_errors===1?' was':'s were'} not judged: the scripted controller raised an error while shadowing, so the task checks could not be trusted. Not counted as a pass, and never as a win for the other side.</p>}
    {stress&&<p>Stress: {stress.passes}/{stress.episodes} ({pct(stress.pass_rate)})</p>}
    {note&&<p className="ts-card-note">{note}</p>}
  </article>;
}

// One column per held-out start, one row per policy, so paired wins and losses can be read off directly.
function PairedStarts({rows}:{rows:{label:string;split?:TsSplit|null}[]}){
  const usable=rows.filter(r=>r.split?.per_seed?.length);
  if(usable.length<2)return null;
  const seeds=usable[0].split!.per_seed!.map(s=>s.seed);
  return <div className="ts-paired">
    <h4>The same {seeds.length} held-out starts, one column per start</h4>
    {usable.map(r=>{
      const bySeed=new Map(r.split!.per_seed!.map(s=>[s.seed,s.passed]));
      const unjudged=new Set(r.split!.per_seed!.filter(s=>s.not_judged).map(s=>s.seed));
      return <div className="ts-paired-row" key={r.label} role="img" aria-label={`${r.label}: passed ${r.split!.passes} of ${r.split!.episodes} held-out starts`}>
        <span>{r.label}</span>
        <div className="ts-paired-cells">{seeds.map(seed=><i key={seed} className={bySeed.get(seed)?'pass':undefined} style={unjudged.has(seed)?{borderStyle:'dashed',borderColor:'var(--warning)',background:'transparent'}:undefined} title={`start seed ${seed}: ${unjudged.has(seed)?'not judged (the scripted controller raised an error)':bySeed.get(seed)?'passed':'failed'}`}/>)}</div>
        <span>{r.split!.passes}/{r.split!.episodes}</span>
      </div>;
    })}
    <p className="ts-paired-legend">Green = passed every check. Outlined = failed.{usable.some(r=>r.split!.per_seed!.some(s=>s.not_judged))&&' Dashed = not judged: the scripted controller raised an error while that policy was driving.'}</p>
  </div>;
}

function SplitCell({split,failures}:{split?:TsSplit|null;failures?:boolean}){
  if(!split)return <>—</>;
  const failed=failures?failedSummary(split):'';
  return <><span className="ts-figure">{split.passes}/{split.episodes}</span><small>{pct(split.pass_rate)} · 95% {interval(split)}</small>{failed&&<small>failed: {failed}</small>}{!failures&&!!split.shadow_errors&&<small>{split.shadow_errors} not judged: the scripted controller raised</small>}</>;
}

function RunPanel({run,policies,busy,cancelRequested,onCancel,onActivate}:{run:TsRun;policies:TsPolicy[];busy:boolean;cancelRequested:boolean;onCancel:()=>void;onActivate:(policyId:string)=>void}){
  const isCode=run.kind==='code_scene';
  const active=ACTIVE.includes(run.status);
  const iterations=run.iterations||[];
  const best=iterations.find(it=>it.policy_id===run.best_policy_id)||iterations.at(-1);
  const teacherIterations=iterations.filter(it=>it.iteration>0);
  const showStress=iterations.some(it=>!!it.stress);
  const baselines=run.baselines;
  const preflight=run.preflight;
  const blockers=preflight?.blockers||[];
  const showError=run.status==='failed'||(!!run.error&&run.status!=='interrupted');
  const showMessage=!!run.message&&!['blocked','interrupted','cancelled','failed'].includes(run.status)&&!showError&&run.message!==run.result?.sentence;
  const servable=(policyId:string)=>!isCode&&policies.find(p=>p.id===policyId)?.servable!==false;
  const segments=(best||iterations[0])?.metrics.obs_segments_used;
  const bestStateInput=run.result?.student_state_input??(best||iterations[0])?.train_config?.state_input;
  const realized=run.realized_randomization?.holdout;
  const dropped=baselines?.teacher_reference?[baselines.teacher_reference.dev.dropped_starts,baselines.teacher_reference.holdout.dropped_starts].reduce((sum,d)=>sum+(d?d.invalid+d.nominal_copy+d.duplicate+(d.idle_pass||0):0),0):0;

  let bestCard:ReactNode=null;
  if(isCode&&baselines){
    if(!best||(best.iteration===0&&!teacherIterations.length)){
      bestCard=<SplitCard best eyebrow="BEST STUDENT" title={active?'Waiting for the first teacher iteration':'No teacher iteration finished'}/>;
    }else if(best.iteration===0){
      bestCard=<SplitCard best eyebrow="BEST STUDENT · ITERATION 0" title="No teacher iteration beat the 1-demo student" holdout={best.holdout} dev={best.dev} note="The 1-demo student stays the best student. Selection used the development starts only."/>;
    }else{
      const relabelled=best.dataset?.relabelled_episodes||0;
      bestCard=<SplitCard best eyebrow={`BEST STUDENT · ITERATION ${best.iteration}`} title={`${best.dataset?.demos??best.dataset_episodes} demonstrations${relabelled?` + ${relabelled} relabelled rollouts`:''}`} holdout={best.holdout} dev={best.dev} note="Selected on the development starts only; the held-out starts were not used to choose it."/>;
    }
  }

  return <section className="comparison-results">
    <div className="section-header">
      <div className="section-title"><FlaskConical size={18}/><h2>{run.name}</h2><span className={'badge '+run.status}>{run.status}</span></div>
      <div className="comparison-actions"><RecordLink href="teacher-student/runs" id={run.id} label="Run"/>{active&&<button className="button small" disabled={cancelRequested} onClick={onCancel}><Square size={12}/>{cancelRequested?'Cancel requested…':'Cancel'}</button>}</div>
    </div>
    <div className="ts-run-body">
      {showMessage&&<p className="ts-message">{active&&<Loader2 className="spin" size={14}/>}{run.message}</p>}

      {run.status==='blocked'&&<div className="ts-state blocked" role="alert">
        <h3>Blocked: this scene cannot be the teacher yet</h3>
        <p>No student was trained and nothing was measured.{!blockers.length&&run.message?' '+run.message:''}</p>
        <Notices blockers={blockers} warnings={preflight?.warnings||[]}/>
        <StateWrites assist={preflight?.assist}/>
      </div>}
      {run.status==='interrupted'&&<div className="ts-state interrupted" role="status"><h3>Interrupted</h3><p>{run.error||run.message}</p></div>}
      {run.status==='cancelled'&&<div className="ts-state cancelled" role="status"><h3>Cancelled</h3><p>{run.message}</p></div>}
      {showError&&<div className="ts-state failed" role="alert">
        <h3>Run failed{run.error_type&&<span className="ts-error-type">{run.error_type}</span>}</h3>
        <pre className="ts-error">{run.error||run.message||'The run failed without an error message.'}</pre>
      </div>}

      {run.result&&<div className={'ts-result '+run.result.verdict}>
        <div className="ts-result-head" style={{flexWrap:'wrap'}}><h3>Held-out result</h3><span className={'badge '+VERDICTS[run.result.verdict].badge}>{VERDICTS[run.result.verdict].label}</span>
          {/* "Better than replay" was shown for students at 6 and 7 of 16 against a teacher at 16: say where the teacher is. */}
          {isCode&&run.result.verdict==='student_better'&&run.result.holdout.best.passes<run.result.holdout.teacher.passes&&<span className="badge unknown" title="The verdict only compares the student with open-loop replay. The scripted teacher is the controller the student learned from.">Below the scripted teacher: {run.result.holdout.best.passes}/{run.result.holdout.best.episodes} against {run.result.holdout.teacher.passes}/{run.result.holdout.teacher.episodes}</span>}
          {run.result.planner_stopped&&<span className="badge unknown" title={run.result.planner_stopped.reason}>Planner failed before iteration {run.result.planner_stopped.iteration}</span>}
        </div>
        <p>{run.result.sentence}</p>
        {run.result.disturbance&&<p className="ts-result-counts" title="Run on the same held-out starts after the verdict was computed. One object the robot has not reached yet is moved once during the episode, the same move for the teacher and the student. Only starts where it was moved in both episodes are counted. It never changes the verdict."><b>{run.result.disturbance.moved_in_both>0?<>Object moved mid-episode — teacher {run.result.disturbance.teacher.passes}/{run.result.disturbance.teacher.episodes}, kept student {run.result.disturbance.student.passes}/{run.result.disturbance.student.episodes}.</>:'Object moved mid-episode — not measured.'}</b> {run.result.disturbance.sentence}</p>}
        <p className="ts-result-counts">Paired on the same held-out starts — student passed, replay failed: {run.result.paired_vs_replay.student_only} · replay passed, student failed: {run.result.paired_vs_replay.replay_only} · both passed: {run.result.paired_vs_replay.both} · both failed: {run.result.paired_vs_replay.neither}{!!run.result.paired_vs_replay.not_judged&&<> · not judged for replay or the student: {run.result.paired_vs_replay.not_judged}</>}.</p>
        {isCode&&<details className="run-scope"><summary>Scope of the result</summary><p className="ts-result-counts">{run.result.scope??<>What this rests on: the task checks and the scripted controller are this scene's own code. The harness checks that the controller only sends actuator commands, that doing nothing fails the task checks on every start used here, and it never tells the scene which starts are held-out. It cannot check that the task checks measure what their names say, and the scene's code runs in the same process as the checks, so this result assumes a scene that was not written to mislead it.</>}</p></details>}
      </div>}

      {isCode&&<details className="run-protocol"><summary>Scene, control and evaluation settings · <code>{run.source?.program_sha256.slice(0,10)}</code></summary><dl className="ts-facts">
        <dt>Source scene</dt><dd>{run.source?.scene_name||'—'}{run.source&&<small> · {run.source.embodiment} · <RecordLink href="artifacts" id={run.source.program_artifact_id} label="Program"/> · <code title={run.source.program_sha256}>{run.source.program_sha256.slice(0,10)}</code></small>}</dd>
        <dt>Physics</dt><dd>Actuator-only (MuJoCo) <small>· the controller and the student act only through actuator commands; any other state write is reverted, and one found in any episode ends the run as blocked</small></dd>
        <dt>Control rate</dt><dd>{preflight?.control?<>{preflight.control.hz??'—'} Hz · {preflight.control.ticks??'—'} ticks per episode ({preflight.control.duration_s??'—'} s)</>:'not selected yet'}</dd>
        <dt>Student reads</dt><dd>{segments?.length?<><code>{segments.join(', ')}</code> <small>{run.student_observation==='robot_view'?'· its own joints and what the robot_view camera reports about the objects (an ideal detector: seen or not, and where; not pixels). No object pose from the simulator.':'· privileged simulator state, no cameras'}</small>{bestStateInput==='start'&&<small> · <b>at the first tick only</b>, then the clock: the kept student plans from where things start and does not react to anything afterwards</small>}</>:'not trained yet'}</dd>
        {run.randomization&&<><dt>Evaluation range</dt><dd>{rangeText(run.randomization)}{realized&&<small> · realized on the {realized.distinct_starts??run.holdout_seeds.length} distinct held-out starts: {realizedText(realized)}</small>}{dropped>0&&<small> · {dropped} candidate start{dropped===1?'':'s'} dropped as invalid, not distinct, or passed by a robot that does nothing</small>}</dd></>}
        <dt>Plan</dt><dd>{plannerLabel(run)} <small>· up to {run.max_iterations} teacher iteration{run.max_iterations===1?'':'s'}</small></dd>
      </dl></details>}

      {baselines&&(isCode?<>
        <div className="comparison-summary ts-cards">
          <SplitCard eyebrow="REFERENCE · SCRIPTED TEACHER" title="Scripted teacher" holdout={baselines.teacher_reference?.holdout} dev={baselines.teacher_reference?.dev} note="The scene's own controller, which reads the live scene. A reference, not a learned policy."/>
          <SplitCard eyebrow="BASELINE · OPEN-LOOP REPLAY" title="Open-loop replay" holdout={baselines.replay.holdout} dev={baselines.replay.dev} note="Not ICL, not a learned policy: the nominal episode's commands played back unchanged."/>
          <SplitCard eyebrow="BASELINE · ITERATION 0" title="1-demo student" holdout={baselines.student_iter0.holdout} dev={baselines.student_iter0.dev} note="Trained on the nominal episode only, before any teacher iteration."/>
          {bestCard}
        </div>
        <PairedStarts rows={[
          {label:'Scripted teacher',split:baselines.teacher_reference?.holdout},
          {label:'Open-loop replay',split:baselines.replay.holdout},
          {label:'1-demo student',split:baselines.student_iter0.holdout},
          ...(best&&best.iteration>0?[{label:`Best student (iter ${best.iteration})`,split:best.holdout}]:[]),
        ]}/>
      </>:<div className="comparison-summary ts-cards">
        <SplitCard eyebrow="BASELINE · REPLAY" title="1-demo replay" holdout={baselines.replay.holdout} stress={baselines.replay.stress} note="Not ICL, not a learned policy: one demonstration played back."/>
        <SplitCard eyebrow="BASELINE · ITERATION 0" title="1-demo neural policy" holdout={baselines.student_iter0.holdout} stress={baselines.student_iter0.stress}/>
        {best&&<SplitCard best eyebrow={`BEST STUDENT · ITERATION ${best.iteration}`} title={`${best.dataset_episodes} verified demos`} holdout={best.holdout} stress={best.stress}/>}
      </div>)}
    </div>

    {!!iterations.length&&<div className="comparison-table"><table>
      <thead>{isCode?<tr>
        <th>Iter</th><th>Plan</th><th>Demonstrations</th><th title="States a student rollout visited, labelled with the scripted controller's commands. These are labels, not verified demonstrations.">Relabelled ticks</th><th><code>val_action_rmse_norm</code></th><th>Development starts</th><th>Held-out starts</th>{showStress&&<th>Stress</th>}<th>Dataset</th>
      </tr>:<tr>
        <th>Iter</th><th>Teacher</th><th>Verified demos</th><th><code>val_pos_rmse_cm</code> / <code>val_gripper_accuracy</code></th><th>Dev split</th><th>Frozen holdout</th>{showStress&&<th>Stress (general-v1)</th>}<th>Actions</th>
      </tr>}</thead>
      <tbody>{iterations.map(it=><IterationRow key={it.iteration} it={it} policy={policies.find(p=>p.id===it.policy_id)} run={run} isCode={isCode} isBest={it.policy_id===run.best_policy_id} showStress={showStress} servable={servable(it.policy_id)} busy={busy} onActivate={onActivate}/>)}</tbody>
    </table></div>}
  </section>;
}

function IterationRow({it,policy,run,isCode,isBest,showStress,servable,busy,onActivate}:{it:TsIteration;policy?:TsPolicy;run:TsRun;isCode:boolean;isBest:boolean;showStress:boolean;servable:boolean;busy:boolean;onActivate:(policyId:string)=>void}){
  const m=it.metrics,s=it.synthesis;
  const hypothesis=<small title={it.hypothesis}>{it.hypothesis.slice(0,110)}{it.hypothesis.length>110?'…':''}</small>;
  const stress=showStress&&<td>{it.stress?<span className={'badge '+(it.stress.pass_rate>=.8?'pass':'fail')}>{pct(it.stress.pass_rate)} ({it.stress.passes}/{it.stress.episodes})</span>:'—'}</td>;
  const dataset=<div className="dataset-links">{policy&&<DatasetRecord policy={policy} run={run}/>}<a className="button small" href={`/api/teacher-student/policies/${it.policy_id}/dataset`}><Download size={12}/>ZIP</a></div>;
  if(isCode){
    const extras=[s.rejected?`${s.rejected} failed the checks`:'',s.invalid_starts?`${s.invalid_starts} unusable starts`:'',s.infra_failures?`${s.infra_failures} runner failures`:''].filter(Boolean).join(', ');
    const ticks=s.dagger_relabelled_ticks||0;
    return <tr>
      <td className="ts-iter">#{it.iteration}{isBest?' ★':''}{it.iteration===0&&<small>1-demo baseline</small>}</td>
      <td><strong>{it.teacher_model}</strong>{hypothesis}</td>
      <td><span className="ts-figure">{it.dataset?.demos??it.dataset_episodes}</span><small>{it.iteration===0?'the nominal episode':`+${s.verified} verified this iteration${extras?'; '+extras:''}`}</small></td>
      <td><span className="ts-figure">{ticks}</span>{ticks>0&&<small>from {s.dagger_rollouts} student rollout{s.dagger_rollouts===1?'':'s'}; labels, not verified demonstrations</small>}</td>
      <td>{m.val_action_rmse_norm===null||m.val_action_rmse_norm===undefined?<>—<small>no validation split (fewer than 5 episodes)</small></>:<><span className="ts-figure">{m.val_action_rmse_norm.toFixed(4)}</span><small>{m.val_episodes} episode{m.val_episodes===1?'':'s'} kept out of training</small></>}</td>
      <td><SplitCell split={it.dev} failures/>{(it.candidates?.length||0)>1&&<small title="Students trained on the same data. 'Current state' students read the state at every tick; 'start state' students read the state at the first tick and the clock only. The one kept was chosen on the development starts; only it was run on the held-out starts.">{it.candidates!.length} students, kept the one marked: {it.candidates!.map(c=>`${c.selected?'▸ ':''}${c.state_input==='start'?'start state':'current state'}, seed ${c.train_seed}: ${c.dev.passes}/${c.dev.episodes}`).join(' · ')}</small>}</td>
      <td><SplitCell split={it.holdout}/></td>
      {stress}
      <td>{dataset}</td>
    </tr>;
  }
  return <tr>
    <td className="ts-iter">#{it.iteration}{isBest?' ★':''}</td>
    <td><strong>{it.teacher_model}</strong>{hypothesis}</td>
    <td>{it.dataset_episodes}<small>+{s.verified} new, {s.dagger_verified??0} recovery</small></td>
    <td>{m.val_pos_rmse_cm===undefined?'—':`${m.val_pos_rmse_cm.toFixed(2)} cm`} / {pct(m.val_gripper_accuracy)}</td>
    <td><span className={'badge '+(it.dev.pass_rate>=.8?'pass':'fail')}>{pct(it.dev.pass_rate)} ({it.dev.passes}/{it.dev.episodes})</span></td>
    <td><span className={'badge '+(it.holdout.pass_rate>=.8?'pass':'fail')}>{pct(it.holdout.pass_rate)} ({it.holdout.passes}/{it.holdout.episodes})</span></td>
    {stress}
    <td><div className="ts-cell-actions">{servable&&<button className="button small" disabled={busy} onClick={()=>onActivate(it.policy_id)}>Activate v2</button>}{dataset}</div></td>
  </tr>;
}

export default function TeacherStudent({scene,onActivated}:{scene:Scene;onActivated:()=>Promise<void>}){
  const [status,setStatus]=useState<TsStatus>();
  const [view,setView]=useState<'results'|'history'|'setup'|'policies'>();
  const [runs,setRuns]=useState<TsRun[]>([]);
  const [policies,setPolicies]=useState<TsPolicy[]>([]);
  const [currentId,setCurrentId]=useState('');
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');
  const [notice,setNotice]=useState('');
  const [cancelling,setCancelling]=useState<string[]>([]);

  // Source and planner follow the backend until the user picks one.
  const [backend,setBackend]=useState<Backend>('checking');
  const [scenes,setScenes]=useState<CodeSceneOption[]>([]);
  const [scenesError,setScenesError]=useState('');
  const [sourceChoice,setSourceChoice]=useState<Source>();
  const [plannerChoice,setPlannerChoice]=useState<Planner>();
  // What the student reads: the simulator's exact state, or its own joints plus what the robot's camera reports.
  const [observation,setObservation]=useState<'state'|'robot_view'>('state');

  // Authored code scene.
  const [sceneId,setSceneId]=useState('');
  const [codeName,setCodeName]=useState<string>();
  const [posCm,setPosCm]=useState('5');
  const [yawDeg,setYawDeg]=useState('0');
  const [frictionOn,setFrictionOn]=useState(false);
  const [frictionLo,setFrictionLo]=useState('0.8');
  const [frictionHi,setFrictionHi]=useState('1.2');
  const [codeIterations,setCodeIterations]=useState(3);
  const [codeDev,setCodeDev]=useState(8);
  const [codeHoldout,setCodeHoldout]=useState(16);
  const [exampleBusy,setExampleBusy]=useState('');
  const [preflight,setPreflight]=useState<PreflightState>({phase:'idle'});
  const [recheck,setRecheck]=useState(0);
  const lastChecked=useRef('');

  // Built-in fixture task.
  const [fixtureName,setFixtureName]=useState<string>();
  const [preset,setPreset]=useState<FixturePreset>('pen-into-open-pouch');
  const [variation,setVariation]=useState(0.02);
  const [maxIterations,setMaxIterations]=useState(3);
  const [devEpisodes,setDevEpisodes]=useState(6);
  const [holdoutEpisodes,setHoldoutEpisodes]=useState(10);

  async function loadAll(){
    const [st,rs,ps]=await Promise.all([
      api<TsStatus>('/teacher-student/status'),
      api<TsRun[]>('/teacher-student/runs'),
      api<TsPolicy[]>('/teacher-student/policies'),
    ]);
    setStatus(st);setRuns(rs);setPolicies(ps);
  }
  async function loadScenes(){
    try{
      setScenes(await api<CodeSceneOption[]>('/teacher-student/scenes'));
      setScenesError('');setBackend('ready');
    }catch(e){
      if(e instanceof ApiError&&e.status===404)setBackend('old');
      else{setBackend(prev=>prev==='ready'?prev:'error');setScenesError((e as Error).message);}
    }
  }
  useEffect(()=>{loadAll().catch(e=>setError(e.message));loadScenes();},[]);

  // Keep polling while any run is queued or running, not only the one on screen.
  const anyActive=runs.some(r=>ACTIVE.includes(r.status));
  useEffect(()=>{
    if(!anyActive)return;
    const timer=setInterval(()=>{loadAll().catch(e=>setError(e.message));},1500);
    return()=>clearInterval(timer);
  },[anyActive]);

  const current=runs.find(r=>r.id===currentId)||runs[0];
  const heldResult=(r:TsRun)=>{
    const best=r.result?.holdout.best??r.iterations.find(i=>i.policy_id===r.best_policy_id)?.holdout;
    return best?`${best.passes} / ${best.episodes}`:'—';
  };
  const screen=view??(current?'results':'setup');
  const claudeReady=!!status?.claude.configured;
  const source:Source=backend==='ready'?(sourceChoice??'code'):'fixture';
  // A backend that predates the planner field always plans with Claude.
  // The default plan is the starting choice: in every measurement so far the Claude planner took 1.5 to 3 times as long
  // and did not beat it (docs/teacher-student.md). Claude stays one click away.
  const planner:Planner=backend==='ready'?(plannerChoice??'default'):'claude';
  const selectedScene=scenes.find(s=>s.id===sceneId&&s.selectable);

  const range=useMemo(():{value?:TsRandomization;error?:string}=>{
    const pos=Number(posCm),yaw=Number(yawDeg),lo=frictionOn?Number(frictionLo):1,hi=frictionOn?Number(frictionHi):1;
    if(!posCm.trim()||!Number.isFinite(pos)||pos<0||pos>30)return{error:'The position range must be between 0 and 30 cm.'};
    if(!yawDeg.trim()||!Number.isFinite(yaw)||yaw<0||yaw>180)return{error:'The yaw range must be between 0 and 180 degrees.'};
    if(frictionOn&&(!frictionLo.trim()||!frictionHi.trim()||!Number.isFinite(lo)||!Number.isFinite(hi)||lo<0.25||hi>2||lo>hi))return{error:'The friction scale range must run from low to high within 0.25 and 2.0.'};
    return{value:{pos_xy_m:+(pos/100).toFixed(5),yaw_deg:yaw,friction_scale:[lo,hi]}};
  },[posCm,yawDeg,frictionOn,frictionLo,frictionHi]);
  const rangeKey=range.value?JSON.stringify(range.value):'';
  const preflightKey=selectedScene&&rangeKey?`${selectedScene.id}|${selectedScene.program_sha256}|${rangeKey}`:'';

  // The scene check runs at once when a scene is picked, and 600 ms after the last range change.
  useEffect(()=>{
    if(source!=='code'||!preflightKey){lastChecked.current='';setPreflight({phase:'idle'});return;}
    const key=preflightKey,id=sceneId,body={randomization:JSON.parse(rangeKey)};
    const sameScene=lastChecked.current===id;
    lastChecked.current=id;
    setPreflight(prev=>({phase:'waiting',key,report:sameScene?prev.report:undefined}));
    const controller=new AbortController();
    const timer=setTimeout(()=>{
      setPreflight(prev=>({...prev,phase:'running'}));
      api<TsPreflight>(`/teacher-student/scenes/${id}/preflight`,body,controller.signal)
        .then(report=>{if(!controller.signal.aborted)setPreflight({phase:'done',key,report});})
        .catch(e=>{if(!controller.signal.aborted)setPreflight({phase:'error',key,error:(e as Error).message});});
    },sameScene?600:0);
    return()=>{clearTimeout(timer);controller.abort();};
  },[source,preflightKey,recheck]);

  const checking=preflight.phase==='waiting'||preflight.phase==='running';
  const eligible=preflight.phase==='done'&&preflight.key===preflightKey&&!!preflight.report?.eligible;
  const fixtureDefaultName=(planner==='default'?'Default-plan ':'Opus 5.5 ')+(preset==='pen-into-open-pouch'?'Franka Contact Pen -> Student':'Wide-Workspace Policy Improvement');
  const codeDefaultName=selectedScene?`${selectedScene.name.slice(0,86)} → Student`:'Code scene → Student';
  const runName=source==='code'?(codeName??codeDefaultName):(fixtureName??fixtureDefaultName);
  const claudeMissing=planner==='claude'&&!!status&&!claudeReady;
  const startReason=source==='code'
    ?(!selectedScene?'Pick a scene first.'
      :range.error?'Fix the ranges first.'
      :checking?'Waiting for the scene check.'
      :preflight.phase==='error'?'The scene check did not finish.'
      :!eligible?'The scene check found a blocker.'
      :claudeMissing?'Claude Code is not connected: choose the default plan, or sign in on the backend machine.'
      :!runName.trim()?'Enter a run name.':'')
    :(claudeMissing?(backend==='ready'?'Claude Code is not connected: choose the default plan, or sign in on the backend machine.':'Claude Code is not connected.')
      :!runName.trim()?'Enter a run name.':'');
  const startDisabled=busy||backend==='checking'||!!startReason||(planner==='claude'&&!claudeReady);

  async function start(){
    setBusy(true);setError('');setNotice('');
    try{
      let created:TsRun;
      if(source==='code'){
        created=await api<TsRun>('/teacher-student/runs',{
          name:runName.trim(),source_scene_id:sceneId,planner,randomization:range.value,
          ...(observation==='robot_view'?{student_observation:observation}:{}),
          max_iterations:codeIterations,dev_episodes:codeDev,holdout_episodes:codeHoldout,
        });
        setNotice(`Teacher → Student run started on “${selectedScene?.name}” with ${planner==='default'?'the default plan (no LLM)':'Claude Opus 5.5 (high effort)'}.`);
      }else{
        let payloadScene:Scene={...scene,embodiment:'cartesian-gripper-v1',variation};
        let taskId:string|null=null;
        let horizon=220;
        if(preset==='pen-into-open-pouch'){
          const task=await api<{suggested_scene:Scene}>('/tasks/pen-into-open-pouch');
          payloadScene={...task.suggested_scene,objects:task.suggested_scene.objects?.map(o=>o.id==='pen'?{...o,variation}:o)};
          taskId='pen-into-open-pouch';
          horizon=250;
        }
        // A backend without authored-scene support rejects unknown fields, so it gets exactly the original body.
        const body={
          name:runName,scene:payloadScene,task_id:taskId,eval_horizon_steps:horizon,
          max_iterations:maxIterations,dev_episodes:devEpisodes,holdout_episodes:holdoutEpisodes,
        };
        created=await api<TsRun>('/teacher-student/runs',backend==='ready'?{...body,planner}:body);
        setNotice(planner==='default'?'Teacher → Student run started with the default plan (no LLM).':'Agent-as-Teacher -> Policy-as-Student run started with Claude Opus 5.5 (high effort).');
      }
      setCurrentId(created.id);await loadAll();setView('results');window.scrollTo(0,0);
    }catch(e){setError((e as Error).message);}finally{setBusy(false);}
  }
  async function activate(policyId:string){
    setBusy(true);setError('');
    try{
      await api(`/teacher-student/policies/${policyId}/activate`,{});
      await loadAll();await onActivated();
      setNotice('Activated student policy checkpoint for live robot-harness-v2 serving.');
    }catch(e){setError((e as Error).message);}finally{setBusy(false);}
  }
  async function cancel(runId:string){
    setCancelling(ids=>[...ids,runId]);
    try{await api(`/teacher-student/runs/${runId}/cancel`,{});await loadAll();}
    catch(e){setCancelling(ids=>ids.filter(id=>id!==runId));setError((e as Error).message);}
  }
  async function addExample(key:string){
    setExampleBusy(key);setError('');
    try{
      const created=await api<{id:string}>(`/teacher-student/examples/${key}`,{});
      await loadScenes();setSceneId(created.id);
    }catch(e){setError((e as Error).message);}finally{setExampleBusy('');}
  }

  // Code-scene students have no stress suite, so the column is shown only when some checkpoint has one.
  const policyStress=policies.some(p=>!!p.stress_eval);
  const plannerField=<label className="field-label">Planner<select value={planner} onChange={e=>setPlannerChoice(e.target.value as Planner)}>
    <option value="default">Default plan (no LLM)</option>
    <option value="claude">Claude Opus 5.5 (slower; no measured gain yet){status&&!claudeReady?' (not connected)':''}</option>
  </select></label>;

  return <div className="teacher-student">
    {error&&<div className="inline-error" role="alert">{error}</div>}
    {notice&&<div className="info-strip"><Check size={16}/><p>{notice}</p></div>}

    <PageActions>
      {(!!runs.length||!!policies.length)&&<Switch label="Teacher views" value={screen} onChange={setView} options={[[ 'results','Results'],['history','Runs · '+runs.length],['policies','Checkpoints · '+policies.length]]}/>}
      {screen!=='setup'&&<button className="button primary" onClick={()=>setView('setup')}><Plus size={15}/>New run</button>}
    </PageActions>
    {screen==='results'&&!current&&<Empty>No saved teacher results.</Empty>}
    {screen==='history'&&<Card title="Teacher runs">
      <div className="table-scroll"><table><thead><tr><th>Run</th><th>Created</th><th>Status</th><th>Iterations</th><th>Kept student · holdout</th><th>Source</th></tr></thead>
        <tbody>{runs.map(r=><tr key={r.id}>
          <td><button className="table-link" onClick={()=>{setCurrentId(r.id);setView('results');}}>{r.name}</button><small>{r.source?.scene_name||'Built-in fixture'}</small></td>
          <td><time>{new Date(r.created_at).toLocaleDateString()}</time></td>
          <td><Badge value={r.status}/></td><td className="numeric">{r.iterations.filter(i=>i.iteration>0).length} / {r.max_iterations}</td>
          <td className="numeric">{heldResult(r)}</td>
          <td><RecordLink href="teacher-student/runs" label="Run" id={r.id}/></td>
        </tr>)}</tbody>
      </table></div>
    </Card>}
    {screen==='setup'&&<section className="comparison-setup">
      <div className="section-title"><Sparkles size={18}/><h2>New Teacher → Student run</h2></div>
      <div className="ts-source">
        <div className="ts-source-buttons" role="radiogroup" aria-label="Run source">
          <button type="button" role="radio" aria-checked={source==='code'} disabled={backend!=='ready'} onClick={()=>setSourceChoice('code')}>Authored code scene</button>
          <button type="button" role="radio" aria-checked={source==='fixture'} onClick={()=>setSourceChoice('fixture')}>Built-in fixture task</button>
        </div>
        {backend==='old'&&<span className="ts-source-note" role="status">Authored scenes need a backend restart</span>}
        {backend==='error'&&<span className="ts-source-note" role="status">Authored scenes could not be loaded: {scenesError}</span>}
      </div>
      {backend!=='checking'&&(source==='code'
        ?<p className="field-help ts-intro">The scene's own scripted controller is the teacher. A small neural student is trained on its demonstrations to map a time phase and the simulator's position state (joint positions and the exact pose of every free object) to actuator commands; those inputs are privileged simulator state, not camera images. The student is then compared with the scripted teacher, an open-loop replay of one episode and a student trained on one demonstration, all on the same held-out starts. Students trained on code scenes are not served over <code>robot-harness-v2</code> and are never activated.</p>
        :<p className="field-help ts-intro">{planner==='default'?'A fixed default plan (no LLM) lays out':'Claude Opus 5.5 inspects development-split failures (never frozen holdout seeds) and designs'} physics-verified demonstration curricula, and the studio trains an action-chunking neural student policy served via <code>robot-harness-v2</code>. The student reads privileged simulator state, not camera images. Trained policies are explicitly marked <code>paradigm: fine-tuned</code> and kept separate from fixed-weight ICL.</p>)}
      <div className="info-strip" style={{margin:'14px 0'}}>
        <Sparkles size={16}/>
        <p><strong>{status?.claude.configured?'Claude Code connected':'Claude Code not connected'}</strong><br/><span>{status?.claude.message||'Checking Claude Code CLI status…'}</span></p>
        {status?.active_policy&&<span className="badge pass">Active v2 checkpoint: {status.active_policy.name}</span>}
      </div>

      {backend==='checking'&&<p className="ts-progress"><Loader2 className="spin" size={14}/>Loading run sources…</p>}

      {backend!=='checking'&&source==='code'&&<>
        <div className="ts-fields">
          <label className="field-label span-2">Scene (code-native, from Scene Builder)<select value={selectedScene?sceneId:''} onChange={e=>setSceneId(e.target.value)}>
            <option value="">{scenes.length?'Choose a scene…':'No code scenes yet'}</option>
            {scenes.map(s=><option key={s.id} value={s.id} disabled={!s.selectable}>{sceneLabel(s)}</option>)}
          </select></label>
          <label className="field-label span-2">Run name<input value={runName} maxLength={100} onChange={e=>setCodeName(e.target.value)}/></label>
        </div>
        <div className="ts-examples">
          <span>Actuator-only example scenes:</span>
          {EXAMPLES.map(example=><button type="button" className="button small" key={example.key} disabled={!!exampleBusy} onClick={()=>addExample(example.key)}>{exampleBusy===example.key?<Loader2 className="spin" size={12}/>:<Plus size={12}/>}{example.label}</button>)}
          <button type="button" className="text-button" onClick={()=>loadScenes()}><RefreshCw size={12}/> Refresh scenes</button>
          {scenesError&&<span className="ts-start-reason">{scenesError}</span>}
        </div>
        <div className="ts-fields">
          <label className="field-label">Position range · ± cm<input type="number" min={0} max={30} step={0.5} value={posCm} onChange={e=>setPosCm(e.target.value)}/></label>
          <label className="field-label">Yaw range · ± degrees<input type="number" min={0} max={180} step={1} value={yawDeg} onChange={e=>setYawDeg(e.target.value)}/></label>
          <div className="field-label">Friction scale range (optional)<div className="ts-friction">
            <input type="checkbox" aria-label="Vary friction between episodes" checked={frictionOn} onChange={e=>setFrictionOn(e.target.checked)}/>
            <input type="number" aria-label="Lowest friction scale" min={0.25} max={2} step={0.05} disabled={!frictionOn} value={frictionOn?frictionLo:'1'} onChange={e=>setFrictionLo(e.target.value)}/>
            <span>to</span>
            <input type="number" aria-label="Highest friction scale" min={0.25} max={2} step={0.05} disabled={!frictionOn} value={frictionOn?frictionHi:'1'} onChange={e=>setFrictionHi(e.target.value)}/>
          </div></div>
          {plannerField}
          <label className="field-label">Student observes<select value={observation} onChange={e=>setObservation(e.target.value as 'state'|'robot_view')}>
            <option value="state">Simulator state (exact object poses)</option>
            <option value="robot_view">Robot camera (robot_view)</option>
          </select></label>
          <label className="field-label">Teacher iterations (at most)<select value={codeIterations} onChange={e=>setCodeIterations(+e.target.value)}>{[1,2,3,4].map(n=><option key={n} value={n}>{n}</option>)}</select></label>
          <label className="field-label">Development starts<select value={codeDev} onChange={e=>setCodeDev(+e.target.value)}>{[4,6,8,12,16].map(n=><option key={n} value={n}>{n}</option>)}</select></label>
          <label className="field-label">Held-out starts<select value={codeHoldout} onChange={e=>setCodeHoldout(+e.target.value)}>{[8,12,16,24].map(n=><option key={n} value={n}>{n}</option>)}</select></label>
        </div>
        {range.error&&<p className="ts-field-error" role="alert">{range.error}</p>}

        <div className="ts-preflight" aria-live="polite">
          <div className="ts-preflight-head">
            <h3>Scene check</h3>
            {preflight.phase==='done'&&preflight.report&&<span className={'badge '+(preflight.report.eligible?'pass':'blocked')}>{preflight.report.eligible?'Eligible':'Blocked'}</span>}
            {selectedScene&&<span className="field-help">Task checks: {selectedScene.outcome_ids.join(', ')||'none recorded'}</span>}
            {selectedScene&&ownChecksFailed(selectedScene)&&<span className="field-help">This scene did not pass its own checks in Scene Builder (status: {selectedScene.verification_status}). The scene check below decides whether it can be the teacher.</span>}
            {!!preflightKey&&!checking&&<button type="button" className="text-button" onClick={()=>setRecheck(n=>n+1)}>Check again</button>}
          </div>
          {!selectedScene&&<p className="ts-empty" style={{marginTop:8}}>Pick a scene to check it. The check runs the scene's controller, a do-nothing policy, a replay of the controller's commands and six test starts at the ranges above, all in the sandbox.</p>}
          {checking&&<p className="ts-progress"><Loader2 className="spin" size={14}/>Checking the scene: nominal episode, do-nothing policy, replay, then six test starts at these ranges…</p>}
          {preflight.phase==='error'&&<div className="ts-notice blocker" role="alert" style={{marginTop:10}}><p>The scene check could not run: {preflight.error}</p></div>}
          {preflight.report&&<div className={'ts-preflight-body'+(checking?' stale':'')}><PreflightDetails report={preflight.report}/></div>}
        </div>
      </>}

      {backend!=='checking'&&source==='fixture'&&<div className="comparison-fields four">
        <label className="field-label">Task &amp; physics<select value={preset} onChange={e=>{const v=e.target.value as FixturePreset;setPreset(v);setVariation(v==='pen-into-open-pouch'?0.02:0.14);setFixtureName(undefined);}}><option value="pen-into-open-pouch">Franka Panda · Pen into open pouch (real 2-finger contact)</option><option value="block-to-tray">Cartesian · Block to tray (idealized grasp)</option></select></label>
        <label className="field-label">Run name<input value={runName} maxLength={100} onChange={e=>setFixtureName(e.target.value)}/></label>
        <label className="field-label">Pose variation · ±m<input type="number" min={0.004} max={0.15} step={0.002} value={variation} onChange={e=>setVariation(+e.target.value)}/></label>
        <label className="field-label">Teacher iterations / split<select value={`${maxIterations}:${devEpisodes}/${holdoutEpisodes}`} onChange={e=>{const [m,s]=e.target.value.split(':');const [d,h]=s.split('/').map(Number);setMaxIterations(+m);setDevEpisodes(d);setHoldoutEpisodes(h);}}><option value="3:6/10">3 iters · 6 dev / 10 holdout</option><option value="4:8/12">4 iters · 8 dev / 12 holdout</option><option value="4:8/16">4 iters · 8 dev / 16 holdout</option></select></label>
        {backend==='ready'&&plannerField}
      </div>}

      <div className="comparison-actions">
        <span className="field-help">{planner==='default'?'The default plan needs no LLM and no login.':'Uses saved Claude Code CLI login; zero credentials are read or stored by the studio.'}</span>
        {startReason&&<span className="ts-start-reason">{startReason}</span>}
        <button className="button primary" disabled={startDisabled} onClick={start}>{busy?<Loader2 className="spin" size={15}/>:<Play size={15} fill="currentColor"/>}Start Teacher → Student loop</button>
      </div>
    </section>}

    {screen==='results'&&!!runs.length&&<label className="field-label comparison-history">Saved run<select value={current?.id||''} onChange={e=>setCurrentId(e.target.value)}>{runs.map(r=><option key={r.id} value={r.id}>{r.name} · {r.status}{r.kind==='code_scene'?' · code scene':''}</option>)}</select></label>}

    {screen==='results'&&current&&<RunPanel run={current} policies={policies} busy={busy} cancelRequested={cancelling.includes(current.id)} onCancel={()=>cancel(current.id)} onActivate={activate}/>}

    {screen==='policies'&&!policies.length&&<Empty>No checkpoints saved yet.</Empty>}
    {screen==='policies'&&!!policies.length&&<section className="comparison-results">
      <div className="section-header"><div className="section-title"><h2>Trained student checkpoints</h2></div></div>
      <div className="comparison-table"><table><thead><tr><th>Checkpoint</th><th>Paradigm</th><th>Demos</th><th>Holdout</th>{policyStress&&<th>Stress</th>}<th>Weights SHA-256</th><th>Dataset &amp; split</th><th>Serving</th></tr></thead><tbody>
        {policies.map(p=><tr key={p.id}>
          <td><strong>{p.name}</strong>{p.active&&p.servable!==false&&<> <span className="badge pass">active</span></>}</td>
          <td><code>{p.paradigm}</code> · weights updated{p.kind==='code_scene'&&<small>code scene · {p.obs_segments_used?.length?`reads ${p.obs_segments_used.join(', ')}`:'reads simulator state'}</small>}</td>
          <td>{p.training_episodes}</td>
          <td>{p.holdout_eval?`${pct(p.holdout_eval.pass_rate)} (${p.holdout_eval.passes}/${p.holdout_eval.episodes})`:'—'}</td>
          {policyStress&&<td>{pct(p.stress_eval?.pass_rate)}</td>}
          <td><code title={p.policy_sha256}>{p.policy_sha256.slice(0,10)}</code></td>
          <td><DatasetRecord policy={p} run={runs.find(r=>r.id===p.run_id)}/></td>
          <td>{p.servable===false?<>Not servable<small>{p.observation==='robot_view'?'reads its joints and the robot camera':'reads privileged simulator state'}</small></>:<button className="button small" disabled={busy||p.active} onClick={()=>activate(p.id)}>{p.active?'Serving':'Activate v2'}</button>}</td>
        </tr>)}
      </tbody></table></div>
    </section>}
  </div>;
}
