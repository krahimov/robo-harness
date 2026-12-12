/** Compute: what runs, what waits and why, when new work is refused, and what it all runs on. */
import { useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { Badge, Button, Card, Hash, KeyValues, Loading, Stat, Stats, StatusGlyph, Table, cx } from '../../ui';
import { Meter } from '../../ui/charts';
import { bytes, dateTime, duration, fixed, integer, percent, plural } from '../../ui/format';
import { useLoad, type Lane, type LaneJob, type RunRow, type SystemInfo } from '../../studio/records';
import { useStudio } from '../../studio/store';
import { Page } from '../../shell/Page';
import { recordHref, to } from '../../shell/router';
import { outcomeLabel, outcomeOf, outcomeTone, took } from '../../studio/runs';
import { countOf, jobsIn, laneInfo, laneState, pastJobs, placesText } from './lanes';
import './system.css';

const since = (value: string, now: number) => duration(Math.max(0, (now - +new Date(value)) / 1000));

/** One square per place: the first ones run, the others wait. */
function Places({ lane }: { lane: Lane }) {
  const places = Array.from({ length: lane.limit }, (_, index) => {
    const runs = index < lane.slots, job = runs ? lane.running[index] : lane.waiting[index - lane.slots] ?? undefined;
    return { runs, job };
  });
  // A job waits for a moment before the worker takes it, also when the slot is free.
  const early = lane.waiting.length > lane.limit - lane.slots ? lane.waiting.length - (lane.limit - lane.slots) : 0;
  return (
    <div className="sy-places" role="img" aria-label={`${lane.running.length} of ${plural(lane.slots, 'running place')} and ${lane.waiting.length} of ${lane.limit - lane.slots} waiting places are taken`}>
      {places.map(({ runs, job }, index) => <span key={index} title={job ? job.name : runs ? 'Free to run' : 'Free to wait'} className={cx(runs && 'runs', (job || (runs && index < lane.running.length + early)) && 'taken')} />)}
    </div>
  );
}

function Running({ job, now }: { job: LaneJob; now: number }) {
  const href = recordHref(job.kind, job.id), count = countOf(job);
  return (
    <li className="sy-job">
      <StatusGlyph status="running" size={15} />
      <div className="grow">
        <div className="row between">{href ? <a className="truncate" href={href} title={job.name}>{job.name}</a> : <strong className="truncate">{job.name}</strong>}<span className="num small" title={`Since ${dateTime(job.created_at)}`}>{since(job.created_at, now)}</span></div>
        {job.progress && <p>{job.progress}</p>}
        {count && <Meter who="run" label={`Progress of ${job.name}`} value={count.done} max={count.total} />}
      </div>
    </li>
  );
}

/** Everything that waits, in one table, because the reason names another job and needs room. */
function Queue({ lanes, now }: { lanes: Lane[]; now: number }) {
  const rows = lanes.flatMap(lane => lane.waiting.map(job => ({ job, lane })));
  return (
    <Card className="sy-queue" title="Waiting" sub="In the order each lane will take them" tools={<span className="num small muted">{plural(rows.length, 'job')}</span>} flush>
      <Table label="Waiting jobs" rows={rows} rowKey={row => row.job.id} dense columns={[
        { key: 'place', header: 'Place', width: 64, num: true, render: ({ job }) => job.position },
        { key: 'job', header: 'Job', width: '34%', render: ({ job }) => { const href = recordHref(job.kind, job.id); return href ? <a className="row-link" href={href}>{job.name}</a> : <strong>{job.name}</strong>; } },
        { key: 'lane', header: 'Lane', width: 150, render: ({ lane }) => <span className="soft">{lane.name}</span> },
        { key: 'why', header: 'Why it waits', render: ({ job }) => <span className="soft">{job.reason ?? 'not recorded'}</span> },
        { key: 'time', header: 'Waiting for', align: 'right', num: true, width: 120, render: ({ job }) => <span title={`Since ${dateTime(job.created_at)}`}>{since(job.created_at, now)}</span> },
      ]} />
    </Card>
  );
}

function LaneCard({ lane, runs, now }: { lane: Lane; runs?: RunRow[]; now: number }) {
  const state = laneState(lane), info = laneInfo(lane), past = pastJobs(lane, runs);
  return (
    <Card title={lane.name} edge={state.tone === 'neutral' ? undefined : state.tone} className="sy-lane" tools={<Badge tone={state.tone} dot>{state.text}</Badge>} foot={<p>{lane.when_full}{lane.configurable && <> Set with <code>{lane.configurable}</code>.</>}</p>}>
      <div className="stack" style={{ gap: 12 }}>
        <div>
          <Places lane={lane} />
          <div className="sy-legend small"><span>Runs <b className="num">{lane.slots}</b> at a time</span><span><b className="num">{lane.limit - lane.slots}</b> can wait</span><span className="num">{jobsIn(lane)}/{lane.limit}</span></div>
        </div>
        <p className={lane.accepting ? 'soft' : 'sy-full'}>{placesText(lane)}</p>
        {lane.running.length > 0 && <ul aria-label={`Running in ${lane.name}`}>{lane.running.map(job => <Running key={job.id} job={job} now={now} />)}</ul>}
        <div className="sy-past">
          <h3>Last finished{past.length > 0 && <span className="num">{integer(past.length)} in the records</span>}</h3>
          {!runs ? <p className="hint">Reading the run history…</p> : !past.length ? <p className="hint">None yet. <a href={to(info.screen)}>{info.start}</a></p>
            : <ul>{past.slice(0, lane.running.length ? 3 : 4).map(run => <li key={run.id}>
              <StatusGlyph size={13} status={{ pass: 'pass', fail: 'fail', warn: 'unknown', run: 'running', accent: 'running', neutral: 'pending' }[outcomeTone(run)]} />
              <div className="grow"><a className="truncate" href={to('runs', run.kind, run.id)} title={run.name}>{run.name}</a><span className={cx(outcomeOf(run) === 'completed' && 'muted')}>{outcomeLabel(run)}{run.passes !== null && run.resolved ? `, ${run.passes} of ${run.resolved} passed` : ''}</span></div>
              <div className="sy-when"><span className="num">{took(run)}</span><span className="num muted">{dateTime(run.finished_at ?? run.created_at)}</span></div>
            </li>)}</ul>}
        </div>
      </div>
    </Card>
  );
}

function Machine({ machine }: { machine: SystemInfo['machine'] }) {
  const cores = machine.cpu_count, load = machine.load_average, disk = machine.data_disk;
  const busy = !!load && !!cores && load[0] > cores;
  const freeShare = disk ? disk.free_bytes / disk.total_bytes : null, low = freeShare !== null && freeShare < 0.05;
  return (
    <Card title="Machine" sub={`${machine.system === 'Darwin' ? 'macOS' : machine.system}, ${machine.machine}`}>
      <div className="sy-gauges">
        {load && cores ? <section><h3>Processor load<span className="num">{cores} cores</span></h3>
          {(['1 min', '5 min', '15 min'] as const).map((label, index) => <div key={label}><span className="num">{label}</span><Meter who={load[index] > cores ? 'warn' : 'neutral'} label={`Load over ${label}`} value={load[index]} max={cores} /><span className="num">{fixed(load[index], 1)}</span></div>)}
          <p className="hint">{busy ? <><strong className="sy-full">Above the core count.</strong> More processes want a core than there are cores, so runs take longer.</> : 'Below the core count.'} This counts every program on the machine, not only the studio.</p>
        </section> : <section><h3>Processor load</h3><p className="hint">{cores ? `${cores} cores. ` : ''}This system does not report its load.</p></section>}
        <section><h3>Data disk<span className="num">{disk ? bytes(disk.total_bytes) : 'not reported'}</span></h3>
          {disk && <><div><span>used</span><Meter who={low ? 'warn' : 'neutral'} label="Data disk in use" value={disk.total_bytes - disk.free_bytes} max={disk.total_bytes} /><span className="num">{percent(1 - freeShare!)}</span></div>
            <p className="hint">{low && <strong className="sy-full">Less than 5% is free. </strong>}<span className="num">{bytes(disk.free_bytes)}</span> left for recordings, checkpoints and scene packages.</p></>}
        </section>
        <section><h3>Memory<span className="num">{bytes(machine.memory_bytes)}</span></h3><p className="hint">Installed. How much is in use is not reported.</p></section>
      </div>
    </Card>
  );
}

function Software({ system, runs }: { system: SystemInfo; runs?: RunRow[] }) {
  const { runtime } = system;
  const same = runs?.filter(run => runtime.revision && run.runtime?.revision === runtime.revision).length;
  return (
    <Card title="Code and libraries" sub="Saved with every new run, so a result can be traced to the code that made it">
      <KeyValues items={[
        ['Studio version', <span className="num">{system.version}</span>],
        ['Code revision', runtime.revision ? <Hash value={runtime.revision} length={12} /> : 'not known'],
        ['Local edits', runtime.dirty === null ? 'not known' : runtime.dirty ? <span className="sy-full">Yes, the code differs from the revision</span> : 'None'],
        same !== undefined && !!runtime.revision && ['Runs on this revision', <><span className="num">{same}</span> of <span className="num">{runs!.length}</span> <a href={to('runs')}>Run history</a></>],
        ['MuJoCo', <span className="num">{runtime.mujoco ?? 'not found'}</span>],
        ['NumPy', <span className="num">{runtime.numpy ?? 'not found'}</span>],
        ['Python', <span className="num">{runtime.python}</span>],
      ]} />
    </Card>
  );
}

function Workers({ workers }: { workers: SystemInfo['rollout_workers'] }) {
  return (
    <Card title="Rollout workers" sub={workers.note}>
      <div className="sy-workers"><div className="sy-places" aria-hidden>{Array.from({ length: 8 }, (_, index) => <span key={index} className={cx('runs', index < workers.limit ? 'on' : 'off')} />)}</div><strong className="num">{workers.limit}<span className="unit">at once</span></strong></div>
      <p className="soft">Teacher → Student runs and scene checks share {workers.limit === 1 ? 'this one process' : `these ${workers.limit} processes`}, so a check can wait while a run is measuring students.</p>
      <p className="hint">Set <code>{workers.setting}</code> to a number from 1 to 8 and restart the studio. More workers use more cores.</p>
    </Card>
  );
}

export default function SystemScreen() {
  const { system, refreshSystem } = useStudio();
  const runs = useLoad<RunRow[]>('/runs');
  const [asking, setAsking] = useState(false);
  const [now, setNow] = useState(Date.now);
  const [seen, setSeen] = useState(Date.now);
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(timer); }, []);
  useEffect(() => { setSeen(Date.now()); }, [system]);
  // A lane that loses or gains a job also changes what finished last.
  const signal = system?.lanes.flatMap(lane => [...lane.running, ...lane.waiting]).map(job => job.id).join();
  useEffect(() => { if (signal !== undefined) runs.reload(); }, [signal, runs.reload]);

  const running = system?.lanes.reduce((sum, lane) => sum + lane.running.length, 0) ?? 0;
  const waiting = system?.lanes.reduce((sum, lane) => sum + lane.waiting.length, 0) ?? 0;
  const full = system?.lanes.filter(lane => !lane.accepting) ?? [];
  const load = system?.machine.load_average, cores = system?.machine.cpu_count, disk = system?.machine.data_disk;
  const age = Math.max(0, Math.round((now - seen) / 1000));
  return (
    <Page screen="system" actions={<>
      {system && <span className="small muted">Read <span className="num">{age}</span> s ago</span>}
      <Button icon={RefreshCw} busy={asking} onClick={async () => { setAsking(true); await refreshSystem(); runs.reload(); setAsking(false); }}>Refresh</Button>
    </>}>
      {!system ? <Loading label="Asking the local runtime…" /> : <>
        <Stats label="Compute in numbers">
          <Stat label="Running" value={running} unit={`of ${system.lanes.reduce((sum, lane) => sum + lane.slots, 0)} slots`} sub={running ? system.lanes.filter(lane => lane.running.length).map(lane => lane.name).join(', ') : 'nothing is running'} tone={running ? 'run' : undefined} />
          <Stat label="Waiting" value={waiting} unit={waiting === 1 ? 'job' : 'jobs'} sub={waiting ? 'reasons are listed below' : 'no job is held up'} />
          <Stat label="Taking new work" value={system.lanes.length - full.length} unit={`of ${system.lanes.length} lanes`} sub={full.length ? `${full.map(lane => lane.name).join(', ')} is full` : 'no lane is full'} tone={full.length ? 'warn' : undefined} />
          <Stat label="Load, 1 minute" value={load ? fixed(load[0], 1) : '—'} unit={load && cores ? `on ${cores} cores` : undefined} sub={load && cores ? (load[0] > cores ? 'above the core count' : 'below the core count') : 'not reported'} tone={load && cores && load[0] > cores ? 'warn' : undefined} />
          <Stat label="Free disk" value={disk ? bytes(disk.free_bytes).split(' ')[0] : '—'} unit={disk ? bytes(disk.free_bytes).split(' ')[1] : undefined} sub={disk ? `${percent(disk.free_bytes / disk.total_bytes, 1)} of ${bytes(disk.total_bytes)}` : 'not reported'} tone={disk && disk.free_bytes / disk.total_bytes < 0.05 ? 'warn' : undefined} />
        </Stats>
        <div className="section-title sy-title"><h2>Job lanes</h2><p>Each kind of work has its own lane. Lanes run side by side. Inside a lane, jobs run in the order they arrived.</p></div>
        <div className="page-grid sy-lanes">{system.lanes.map(lane => <LaneCard key={lane.id} lane={lane} runs={runs.value} now={now} />)}</div>
        {waiting > 0 && <Queue lanes={system.lanes} now={now} />}
        {runs.error && <p className="hint">The run history could not be read: {runs.error}</p>}
        <div className="section-title sy-title"><h2>What it runs on</h2><p>One local process serves the studio and starts every job on this machine.</p></div>
        <div className="page-grid cols-3"><Machine machine={system.machine} /><Software system={system} runs={runs.value} /><Workers workers={system.rollout_workers} /></div>
      </>}
    </Page>
  );
}
