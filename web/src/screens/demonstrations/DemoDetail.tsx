/** One demonstration: its recording, what its task asks for, and the runs that were given it. */
import { useMemo, type ReactNode } from 'react';
import { ArrowLeft, Check, Download, Play, Plus } from 'lucide-react';
import { Badge, Button, Card, Empty, Hash, KeyValues, Notice, Stat, Stats, Table, cx, type Column } from '../../ui';
import { SeedGrid } from '../../ui/charts';
import { adapterName, dateTime, embodimentName, fixed, plural } from '../../ui/format';
import { api, type Artifact, type Experiment } from '../../types';
import { fileName, saveBlob, useLoad, type RunRow } from '../../studio/records';
import { MAX_CONTEXT, useRecords, useStudio } from '../../studio/store';
import { ChecksCard } from '../../workbench/Readouts';
import { hasGripper, mm, useWorkbench, type Workbench as Model } from '../../workbench/model';
import { Workbench } from '../../workbench/Workbench';
import { go, to } from '../../shell/router';
import { momentsOf, sourceName, type DemoRecord } from './library';

const Num = ({ children, unit }: { children: ReactNode; unit?: string }) => <span className="num">{children}{unit && <span className="unit">{unit}</span>}</span>;

function Moments({ wb }: { wb: Model }) {
  const moments = useMemo(() => (wb.artifact ? momentsOf(wb.artifact) : []), [wb.artifact]);
  if (!moments.length) return null;
  return (
    <Card className="readout" title="Key moments" sub="Read from the recorded states">
      <ul className="dm-moments">{moments.map((moment, index) => <li key={index} className={cx(wb.playback.t >= moment.t && 'past')}><button type="button" className="stamp num" aria-label={`Go to ${moment.t.toFixed(2)} seconds: ${moment.text}`} onClick={() => wb.playback.seekTime(moment.t)}>{moment.t.toFixed(2)} s</button><span>{moment.text}</span></li>)}</ul>
    </Card>
  );
}

function Recording({ demo, load, below }: { demo: DemoRecord; load: ReturnType<typeof useLoad<Artifact>>; below: ReactNode }) {
  const wb = useWorkbench({ artifact: load.value, artifactId: load.value && demo.artifact_id, task: demo.task });
  if (load.error) return <><Notice tone="fail" title="The recording did not load." actions={<Button size="sm" onClick={load.reload}>Try again</Button>}>{load.error}</Notice>{below}</>;
  return (
    <Workbench loading={load.loading} wb={wb} name={demo.name} checks={false} below={below} before={<><Moments wb={wb} /><ChecksCard wb={wb} title="Task requirements" sub="A judge checks these on every run. No verdict is stored with a demonstration." /></>} />
  );
}

type Use = { run: Experiment; row?: RunRow; position: number };
const columns: Column<Use>[] = [
  { key: 'run', header: 'Run', render: ({ run }) => <div className="dm-two"><a className="row-link" href={to('workspace', run.id)}>{run.name}</a><span className="muted small">{adapterName(run.adapter)}, {dateTime(run.created_at)}</span></div> },
  { key: 'context', header: 'Context', width: 84, num: true, render: ({ run, position }) => <span title={`Demonstration ${position} of ${run.context.length} in the context`}>{position} of {run.context.length}</span> },
  { key: 'result', header: 'Attempts passed', width: 150, render: ({ row }) => !row ? <span className="muted">not recorded</span> : !row.resolved ? <span className="muted">none judged</span> : <div className="dm-result"><Num>{row.passes}/{row.resolved}</Num><SeedGrid size="sm" label="Attempts" cells={row.cells} /></div> },
];

function Uses({ uses, error }: { uses: Use[]; error?: string }) {
  return (
    <Card title="Runs with this demonstration in context" sub="First verdict of each attempt. Different runs use different models and start positions, so their counts do not compare." flush={uses.length > 0}>
      {error && <Notice tone="warn">The results did not load. {error}</Notice>}
      {uses.length ? <div className="dm-uses"><Table dense label="Runs with this demonstration in context" columns={columns} rows={uses} rowKey={use => use.run.id} onOpen={use => go('workspace', use.run.id)} /></div> : <p className="hint">No run has used it yet. Add it to the context, then start a run from the <a href={to('workspace')}>workspace</a>.</p>}
    </Card>
  );
}

function Setting({ demo, artifact, origin }: { demo: DemoRecord; artifact?: Artifact; origin?: RunRow }) {
  const { scene } = demo;
  const measured = hasGripper({ embodiment: demo.embodiment } as Parameters<typeof hasGripper>[0]);
  const blockOnly = measured && !scene.objects?.length;
  return (
    <div className="dm-pair">
      <Card title="Scene">
        <KeyValues items={[
          ['Robot', embodimentName(demo.embodiment ?? scene.embodiment)],
          measured && ['Grasp', demo.embodiment === 'franka-panda-v1' ? 'simulated finger contact' : 'idealised, an object sticks when it is close'],
          ['Seed', <Num>{scene.seed}</Num>],
          ['Position variation', <Num unit="cm">±{Math.round(scene.variation * 100)}</Num>],
          ['Friction', <Num>{fixed(scene.friction, 2)}</Num>],
          blockOnly && ['Block start, x y', <Num unit="mm">{mm(scene.cube_x)} {mm(scene.cube_y)}</Num>],
          blockOnly && scene.tray_x !== undefined && scene.tray_y !== undefined && ['Tray, x y', <Num unit="mm">{mm(scene.tray_x)} {mm(scene.tray_y)}</Num>],
          !!scene.objects?.length && ['Objects', scene.objects.map(object => object.id.replaceAll('_', ' ')).join(', ')],
          !!scene.props?.length && ['Fixtures', <Num>{scene.props.length}</Num>],
          !!scene.conveyor && ['Conveyor', <Num unit="m/s">{scene.conveyor.speed}</Num>],
        ]} />
      </Card>
      <Card title="Record">
        <KeyValues items={[
          ['Source', sourceName(demo.source)],
          ['Version', <Num>{demo.version}</Num>],
          ['Review status', demo.status === 'candidate' ? 'candidate' : demo.status],
          ['Task', demo.task ? `${demo.task.name}, v${demo.task.version || 1}` : 'not recorded'],
          !!demo.source_scene_id && ['From scene', <a href={to('scenes', demo.source_scene_id)}>Open the scene</a>],
          !!demo.source_episode_id && ['From attempt', origin ? <a href={to('workspace', origin.id, demo.source_episode_id!)}>{origin.name}</a> : <Hash value={demo.source_episode_id} />],
          artifact && ['Recorded at', <Num unit="Hz">{artifact.frequency}</Num>],
          artifact?.actions && ['Actions stored', artifact.actions.length ? <Num>{artifact.actions.length}</Num> : 'none'],
          ['Created', dateTime(demo.created_at)],
          ['Id', <Hash value={demo.id} />],
        ]} />
      </Card>
    </div>
  );
}

export function DemoDetail({ demo, onBack }: { demo: DemoRecord; onBack?: () => void }) {
  const { experiments } = useRecords();
  const { setup, change, busy, perform, openRecording } = useStudio();
  const load = useLoad<Artifact>('/artifacts/' + demo.artifact_id);
  const history = useLoad<RunRow[] | { runs: RunRow[] }>('/runs');
  const runs = useMemo(() => (Array.isArray(history.value) ? history.value : history.value?.runs ?? []), [history.value]);
  const origin = useMemo(() => demo.source_episode_id ? runs.find(run => run.kind === 'experiment' && run.cells.some(cell => cell.episode_id === demo.source_episode_id)) : undefined, [runs, demo]);
  const uses = useMemo<Use[]>(() => {
    const rows = new Map(runs.map(row => [row.id, row]));
    return experiments.flatMap(run => { const position = run.context.findIndex(item => item.id === demo.id) + 1; return position ? [{ run, row: rows.get(run.id), position }] : []; });
  }, [experiments, runs, demo.id]);
  const at = setup.demoIds.indexOf(demo.id);
  const full = at < 0 && setup.demoIds.length >= MAX_CONTEXT;
  // Kept the same while the recording plays, so that only the picture and its read-outs are drawn again.
  const below = useMemo(() => <><Uses uses={uses} error={history.error} /><Setting demo={demo} artifact={load.value} origin={origin} /></>, [uses, history.error, demo, load.value, origin]);
  return (
    <div className="dm-detail">
      {onBack && <Button variant="link" icon={ArrowLeft} onClick={onBack}>All demonstrations</Button>}
      <header className="dm-head">
        <div className="grow"><h2>{demo.name}</h2><div className="row wrap"><Badge outline>{sourceName(demo.source)}</Badge><Badge outline>{embodimentName(demo.embodiment)}</Badge><Badge outline>v{demo.version}</Badge>{at >= 0 && <Badge tone="accent">{at + 1} of {setup.demoIds.length} in context</Badge>}</div></div>
        <div className="row wrap">
          <Button icon={at < 0 ? Plus : Check} aria-pressed={at >= 0} disabled={full} title={full ? `The context holds ${MAX_CONTEXT} demonstrations at most` : at < 0 ? undefined : 'Take it out of the context'} onClick={() => change({ demoIds: at < 0 ? [...setup.demoIds, demo.id] : setup.demoIds.filter(id => id !== demo.id) })}>{at < 0 ? 'Add to context' : 'In context'}</Button>
          <Button icon={Play} disabled={busy} onClick={() => perform(async () => { await openRecording(demo.artifact_id, demo.name); go('workspace'); })}>Replay in workspace</Button>
          <Button icon={Download} disabled={busy} title="Scene, task and actions of this demonstration, as a file the library can import" onClick={() => perform(async () => { const contents = await api('/demos/' + demo.id + '/export'); saveBlob(new Blob([JSON.stringify(contents, null, 2)], { type: 'application/json' }), fileName(demo.name, 'demonstration') + '.json'); })}>Export JSON</Button>
        </div>
      </header>
      {demo.task?.description && <p className="soft">{demo.task.description}</p>}
      <Stats label="Recording facts">
        <Stat label="Duration" value={demo.duration.toFixed(1)} unit="s" sub="simulated time" />
        <Stat label="Frames" value={demo.frames} sub={load.value ? `at ${load.value.frequency} Hz` : 'recorded states'} />
        <Stat label="Seed" value={demo.scene.seed} sub={demo.scene.variation ? `positions vary ±${Math.round(demo.scene.variation * 100)} cm` : 'positions not varied'} />
        <Stat label="Used as context" value={uses.length} sub={uses.length === 1 ? 'run' : 'runs'} />
      </Stats>
      <Recording demo={demo} load={load} below={below} />
    </div>
  );
}
export const NoDemo = ({ count }: { count: number }) => <Empty title="This demonstration is not in the library" action={<a className="btn" href={to('demonstrations')}>Show the library</a>}>No record has the id in the address. The library holds {plural(count, 'demonstration')}.</Empty>;
