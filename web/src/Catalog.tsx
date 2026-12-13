import { useEffect, useState } from 'react';
import {
  ArrowRight,
  Box,
  Check,
  Download,
  Layers,
  Pause,
  Play,
  Plug,
  Plus,
  RotateCcw,
  Search,
  ShieldCheck,
  Terminal,
} from 'lucide-react';
import { Badge, Card, Empty, ErrorMessage, PageActions, Source, Stats, Switch } from './Studio';
import { ImportedFrames, MotionTrace, robotName } from './Telemetry';
import Viewport from './Viewport';
import { api, type Artifact, type Bootstrap, type Demo } from './types';

type LibraryProps = {
  demos: Demo[];
  selected: string[];
  toggle: (id: string) => void;
  replay: (demo: Demo) => void;
  openWorkspace: () => void;
  author: () => void;
  download: (d: Demo) => void;
};
export function Library({ demos, selected, toggle, replay, openWorkspace, author, download }: LibraryProps) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<'all' | 'context'>('all');
  const [id, setId] = useState(selected[0] || demos[0]?.id);
  const list = demos.filter(
    (d) => (filter === 'all' || selected.includes(d.id)) && d.name.toLowerCase().includes(query.trim().toLowerCase()),
  );
  const demo = list.find((d) => d.id === id) ?? list[0];
  const duration = demos.reduce((n, d) => n + d.duration, 0);
  return (
    <>
      <Stats
        items={[
          ['Demonstrations', demos.length],
          ['Recorded frames', demos.reduce((n, d) => n + d.frames, 0).toLocaleString()],
          ['Duration', duration.toFixed(1) + ' s'],
          ['In context', selected.length],
        ]}
      />
      <div className="library">
        <Card
          title={
            <>
              <Layers size={16} />
              Library
            </>
          }
          actions={
            <Switch
              label="Demonstration filter"
              options={[
                ['all', 'All'],
                ['context', 'In context'],
              ]}
              value={filter}
              onChange={setFilter}
            />
          }
        >
          <div className="library-items">
            <label className="find">
              <Search size={14} />
              <input
                type="search"
                aria-label="Search demonstrations"
                placeholder="Search recordings"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </label>
            {list.map((d) => (
              <button className="library-item" aria-pressed={demo?.id === d.id} key={d.id} onClick={() => setId(d.id)}>
                <span className="between">
                  <strong>{d.name}</strong>
                  {selected.includes(d.id) && <Check size={15} />}
                </span>
                <small>
                  {d.source} · v{d.version} · {d.frames} frames
                </small>
                {!!d.motion_profile?.length && (
                  <span className="waveform" aria-label="Recorded gripper motion">
                    {d.motion_profile.map((v, i) => (
                      <i key={i} style={{ height: Math.max(2, v * 30) }} />
                    ))}
                  </span>
                )}
                <span className="between">
                  <small>{new Date(d.created_at).toLocaleDateString()}</small>
                  <code>{d.duration.toFixed(1)} s</code>
                </span>
              </button>
            ))}
            {!list.length && (
              <Empty>
                {demos.length ? 'No matching demonstrations' : 'Record or import a demonstration to start.'}
              </Empty>
            )}
            <button className="add-demo" onClick={author}>
              <Plus size={15} />
              Author a demonstration
            </button>
          </div>
          <div className="context-end">
            <span>{selected.length} selected</span>
            <button className="text-button" onClick={openWorkspace}>
              Open workspace <ArrowRight size={14} />
            </button>
          </div>
        </Card>
        {demo && (
          <Card
            title={demo.name}
            actions={
              <div className="row">
                <button
                  className="button small"
                  disabled={!selected.includes(demo.id) && selected.length >= 8}
                  onClick={() => toggle(demo.id)}
                >
                  {selected.includes(demo.id) ? (
                    <>
                      <Check size={14} />
                      In context · remove
                    </>
                  ) : (
                    <>
                      <Plus size={14} />
                      Add to context
                    </>
                  )}
                </button>
                <button className="button small" onClick={() => download(demo)}>
                  <Download size={14} />
                  JSON
                </button>
                <button className="button small" onClick={() => replay(demo)}>
                  Replay in workspace
                  <ArrowRight size={14} />
                </button>
              </div>
            }
          >
            <DemoPreview key={demo.artifact_id} demo={demo} />
          </Card>
        )}
      </div>
    </>
  );
}
function DemoPreview({ demo }: { demo: Demo }) {
  const [artifact, setArtifact] = useState<Artifact>();
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [error, setError] = useState('');
  useEffect(() => {
    const request = new AbortController();
    api<Artifact>('/artifacts/' + demo.artifact_id, undefined, request.signal)
      .then(setArtifact)
      .catch((e) => {
        if (!request.signal.aborted) setError(e.message);
      });
    return () => request.abort();
  }, [demo.artifact_id]);
  useEffect(() => {
    if (!playing || !artifact) return;
    const timer = setInterval(
      () => setIndex((i) => Math.min(i + 1, artifact.frames.length - 1)),
      1000 / artifact.frequency,
    );
    return () => clearInterval(timer);
  }, [playing, artifact]);
  const last = artifact ? artifact.frames.length - 1 : 0;
  useEffect(() => {
    if (index === last) setPlaying(false);
  }, [index, last]);
  if (error) return <ErrorMessage message={error} />;
  if (!artifact) return <div className="loading">Opening recording…</div>;
  const frame = artifact.frames[index];
  if (!frame) return <Empty>No frames in this recording</Empty>;
  return (
    <>
      <div className="recording-meta">
        <span>
          {robotName(demo.embodiment)}
          {demo.scene.seed != null && ' · Seed ' + demo.scene.seed}
        </span>
        <Source href="artifacts" id={demo.artifact_id} label="Artifact" />
      </div>
      {artifact.real_episode ? (
        <ImportedFrames artifact={artifact} index={index} />
      ) : (
        <Viewport frame={frame} artifact={artifact} />
      )}
      <div className="playback">
        <button
          className="play-button"
          aria-label={playing ? 'Pause preview' : 'Play preview'}
          disabled={!last}
          onClick={() => {
            if (index === last) setIndex(0);
            setPlaying(!playing);
          }}
        >
          {playing ? <Pause size={14} /> : <Play size={14} />}
        </button>
        <span className="timecode">
          {frame.t.toFixed(2)} <span>/ {artifact.frames[last].t.toFixed(2)} s</span>
        </span>
        <input
          type="range"
          min={0}
          max={last}
          value={index}
          aria-label="Demonstration timeline"
          onChange={(e) => {
            setPlaying(false);
            setIndex(+e.target.value);
          }}
        />
        <button className="icon-button" aria-label="Restart preview" onClick={() => setIndex(0)}>
          <RotateCcw size={15} />
        </button>
      </div>
      <MotionTrace artifact={artifact} frame={frame} index={index} />
    </>
  );
}

export function Adapters({
  adapters,
  refresh,
  busy,
}: {
  adapters: Bootstrap['adapters'];
  refresh: () => void;
  busy: boolean;
}) {
  const [filter, setFilter] = useState<'all' | 'ready' | 'offline'>('all');
  const ready = adapters.filter((a) => a.ready).length;
  const rows = adapters.filter((a) => filter === 'all' || a.ready === (filter === 'ready'));
  return (
    <>
      <PageActions>
        <Switch
          label="Adapter state"
          options={[
            ['all', 'All'],
            ['ready', 'Ready'],
            ['offline', 'Not configured'],
          ]}
          value={filter}
          onChange={setFilter}
        />
        <button className="button" disabled={busy} onClick={refresh}>
          <RotateCcw size={14} />
          Refresh status
        </button>
      </PageActions>
      <Stats
        items={[
          ['Adapters', adapters.length],
          ['Ready', ready],
          ['Not configured', adapters.length - ready],
          ['Model adapters', adapters.filter((a) => a.type === 'model').length],
        ]}
      />
      <Card
        title={
          <>
            <Plug size={16} />
            Runtime connections
          </>
        }
        actions={<small>Configured on the backend</small>}
      >
        {rows.map((a) => {
          const Icon = a.type === 'simulator' ? Box : a.type === 'judge' ? ShieldCheck : Plug;
          const details = a.details;
          return (
            <article className="adapter-row" key={a.id}>
              <div className="adapter-name">
                <Icon size={17} />
                <div>
                  <h3>{a.name}</h3>
                  <small>
                    {a.type} · <code>{a.id}</code>
                  </small>
                </div>
              </div>
              <Badge value={a.ready ? 'ready' : 'not configured'} />
              <div>
                <p>{a.description}</p>
                {a.ready && details && (
                  <p className="field-help">
                    {[
                      details.paradigm && `Paradigm · ${details.paradigm}`,
                      details.action_space && `Actions · ${details.action_space}`,
                      details.action_chunk_size && `Chunk · ${details.action_chunk_size}`,
                    ]
                      .filter(Boolean)
                      .join(' · ')}
                  </p>
                )}
                {!a.ready && (
                  <code>
                    {a.setup ||
                      (a.id === 'http'
                        ? 'Set STUDIO_ROBOT_ENDPOINT'
                        : a.id === 'vlm'
                          ? 'Configure a judge on the backend'
                          : 'Check backend configuration')}
                  </code>
                )}
                {!!a.limitations?.length && (
                  <details>
                    <summary>Limitations</summary>
                    {a.limitations.map((line) => (
                      <p key={line}>{line}</p>
                    ))}
                  </details>
                )}
              </div>
            </article>
          );
        })}
        {!rows.length && <Empty>No adapters in this state.</Empty>}
      </Card>
      <details className="integration-note">
        <summary>
          <Terminal size={16} />
          Connect an external model
        </summary>
        <p>
          Set the endpoint in the backend environment and restart the runtime. Credentials stay on the server. Use{' '}
          <code>STUDIO_POLICY_V2_ENDPOINT</code> for chunked policies and in-context learning bridges.
        </p>
        <p>
          External fine-tuning uses exported LeRobot ZIP bundles. Track trained checkpoints separately from fixed-weight
          inference.
        </p>
      </details>
    </>
  );
}
