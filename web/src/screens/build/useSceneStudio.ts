/**
 * The scene being authored: its record, revisions, recording and objects, the settings of the next request, and every
 * action on them. A selection token and the id in `currentId` keep a slow reply from overwriting a newer choice.
 */
import { useEffect, useRef, useState } from 'react';
import { api, ApiError, type Artifact, type AuthorProvider, type AuthorStatus, type ReferenceImage, type SceneAsset, type SceneComponent, type SceneConfig, type SceneEmbodiment, type TaskSpec } from '../../types';
import type { EditableSceneObject } from '../../workbench/Stage';
import { useToast } from '../../ui';
import { swap, useRoute } from '../../shell/router';
import { useStudio } from '../../studio/store';
import { activeScene, isGeneralEmbodiment, type SceneRecord } from './scene';

export type RenderPreset = 'studio' | 'warm_factory' | 'cool_lab' | 'randomized';
export type TrajectoryRender = { render_id: string; cameras: string[]; frame_count: number; randomization: string; blender_version?: string; frames: { index: number; t: number; images: Record<string, string> }[]; bundle_url: string };

const PROVIDER_KEY = 'studio.author.provider', SCENE_KEY = 'studio.author.scene';
const draftKey = (id?: string) => 'studio.author.composer.' + (id ?? 'new');
const savedProvider = (): AuthorProvider => { const value = localStorage.getItem(PROVIDER_KEY); return value === 'claude' || value === 'codex' || value === 'openai' ? value : 'claude'; };
const UNTITLED = 'Untitled scene';
const NO_SCENE = 'There is no scene with this address. It may have been made in another workspace.';
const emptyConfig = (): SceneConfig => ({ name: UNTITLED, provider: savedProvider(), builder: 'code', embodiment: 'code-world-v1', taskId: '', measurements: [], assetIds: [], imageIds: [] });
const configFrom = (scene: SceneRecord): SceneConfig => ({ name: scene.name, provider: scene.provider ?? savedProvider(), builder: scene.builder ?? 'code', embodiment: scene.embodiment ?? scene.spec?.scene.embodiment ?? 'code-world-v1', taskId: scene.task_id ?? '', measurements: scene.measurements ?? [], assetIds: scene.asset_ids ?? [], imageIds: scene.image_ids });
const dataUrl = (file: File) => new Promise<string>((resolve, reject) => { const reader = new FileReader(); reader.onload = () => resolve(String(reader.result)); reader.onerror = () => reject(new Error('Could not read the file.')); reader.readAsDataURL(file); });

export function useSceneStudio() {
  const { setError, refreshSystem } = useStudio();
  const notify = useToast();
  const { parts: [address] } = useRoute();
  const [author, setAuthor] = useState<AuthorStatus>();
  const [scenes, setScenes] = useState<SceneRecord[]>([]);
  const [current, setCurrent] = useState<SceneRecord>();
  const [conversation, setConversation] = useState<SceneRecord[]>([]);
  const [truncated, setTruncated] = useState(false);
  const [references, setReferences] = useState<ReferenceImage[]>([]);
  const [tasks, setTasks] = useState<TaskSpec[]>([]);
  const [assets, setAssets] = useState<SceneAsset[]>([]);
  const [components, setComponents] = useState<SceneComponent[]>([]);
  const [objects, setObjects] = useState<EditableSceneObject[]>([]);
  const [constraints, setConstraints] = useState<string[]>([]);
  const [config, setConfig] = useState<SceneConfig>(emptyConfig);
  const [prompt, setPrompt] = useState('');
  const [artifact, setArtifact] = useState<Artifact>();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [busy, setBusy] = useState('');
  const [loading, setLoading] = useState(true);
  const [editing, setEditing] = useState(true);
  const [codeError, setCodeError] = useState('');
  const [trajectoryRender, setTrajectoryRender] = useState<TrajectoryRender>();
  const mounted = useRef(true);
  const selection = useRef(0);
  const currentId = useRef<string | undefined>(undefined);
  const wanted = useRef(address); wanted.current = address;
  const unreachable = useRef<string | undefined>(undefined);
  const draftText = useRef(prompt); draftText.current = prompt;

  const running = activeScene(current);
  /** No action on the open scene may start now. Opening another scene stays possible while this one is being built. */
  const blocked = loading || !!busy || running;
  const ready = current?.status === 'ready' && !!artifact;
  const selected = objects.find(item => item.id === selectedId);
  const connection = author?.providers.find(item => item.id === config.provider);
  const task = (current?.task_id === config.taskId ? current.task : undefined) ?? tasks.find(item => item.id === config.taskId);
  const usesCode = config.builder === 'code' || isGeneralEmbodiment(config.embodiment);
  /** The next request revises the open scene only when both are the same kind. Otherwise it starts a new scene. */
  const parent = current && (current.builder === 'code') === usesCode && isGeneralEmbodiment(current.embodiment) === isGeneralEmbodiment(config.embodiment) ? current : undefined;

  const persistDraft = () => { if (currentId.current || draftText.current) localStorage.setItem(draftKey(currentId.current), draftText.current); };
  const patchConfig = (patch: Partial<SceneConfig>) => { if (patch.provider) localStorage.setItem(PROVIDER_KEY, patch.provider); setConfig(previous => ({ ...previous, ...patch })); };
  const remember = (scene: SceneRecord) => setScenes(previous => (previous.some(item => item.id === scene.id) ? previous.map(item => (item.id === scene.id ? scene : item)) : [scene, ...previous]));
  const show = (id?: string) => { currentId.current = id; if (id) swap('build', id); else swap('build'); };

  async function perform(label: string, action: () => Promise<void>) {
    setBusy(label); setError('');
    try { await action(); return true; } catch (reason) { if (mounted.current) setError((reason as Error).message); return false; } finally { if (mounted.current) setBusy(''); }
  }

  async function loadSceneData(scene: SceneRecord, token: number) {
    const [history, recording, listed, catalog] = await Promise.all([
      api<{ scenes: SceneRecord[]; truncated?: boolean }>('/scenes/' + scene.id + '/conversation'),
      scene.artifact_id ? api<Artifact>('/artifacts/' + scene.artifact_id) : Promise.resolve(undefined),
      scene.spec ? api<{ objects: EditableSceneObject[]; constraints?: string[] }>('/scenes/' + scene.id + '/objects') : Promise.resolve({ objects: [], constraints: [] }),
      scene.spec ? api<{ components: SceneComponent[] }>('/scene-components?scene_id=' + scene.id) : Promise.resolve(undefined),
    ]);
    if (!mounted.current || token !== selection.current) return;
    setConversation(history.scenes); setTruncated(!!history.truncated); setArtifact(recording); setObjects(listed.objects); setConstraints(listed.constraints ?? []); if (catalog) setComponents(catalog.components);
    setSelectedId(previous => (listed.objects.some(item => item.id === previous) ? previous : null));
    // A recording with motion opens as a recording, so a scene never looks frozen on its first frame.
    if (recording && recording.frames.length > 1) setEditing(false);
  }

  async function selectScene(scene: SceneRecord, keepPrompt = false) {
    persistDraft();
    const token = ++selection.current; show(scene.id);
    setCurrent(scene); setConfig(configFrom(scene)); setEditing(true); setError(''); setCodeError(''); setTrajectoryRender(undefined);
    if (!keepPrompt) setPrompt(localStorage.getItem(draftKey(scene.id)) ?? (scene.status === 'draft' ? scene.prompt : ''));
    setArtifact(undefined); setObjects([]); setConstraints([]); setConversation([scene]); setTruncated(false);
    await loadSceneData(scene, token);
  }
  async function acceptScene(scene: SceneRecord, keepPrompt = false) { remember(scene); await selectScene(scene, keepPrompt); }

  /** Open a scene by id. When it cannot be read, the address goes back to the scene that is still open. */
  const open = (id: string) => perform('open', async () => {
    unreachable.current = undefined;
    let scene = scenes.find(item => item.id === id);
    if (!scene || activeScene(scene)) {
      try { scene = await api<SceneRecord>('/scenes/' + id); } catch (reason) {
        if (!(reason instanceof ApiError && reason.status === 404)) { unreachable.current = id; throw reason; }
        if (mounted.current && wanted.current === id) show(currentId.current);
        throw new Error(NO_SCENE);
      }
      remember(scene);
    }
    if (mounted.current) await selectScene(scene);
  });

  useEffect(() => {
    let live = true;
    mounted.current = true; const initialization = ++selection.current;
    async function load() {
      try {
        const [saved, images, knownTasks, knownAssets] = await Promise.all([api<SceneRecord[]>('/scenes'), api<ReferenceImage[]>('/references'), api<TaskSpec[]>('/tasks'), api<SceneAsset[]>('/assets')]);
        if (!live || initialization !== selection.current) return;
        setScenes(saved); setReferences(images); setTasks(knownTasks); setAssets(knownAssets);
        const asked = wanted.current && saved.find(item => item.id === wanted.current);
        const initial = asked || (saved.find(item => item.id === localStorage.getItem(SCENE_KEY)) ?? saved[0]);
        const missing = wanted.current && !asked;
        if (initial) await selectScene(initial); else { show(); setPrompt(localStorage.getItem(draftKey()) ?? ''); }
        if (missing && live) setError(initial ? 'There is no scene with this address. The last open scene is shown instead.' : NO_SCENE);
      } catch (reason) { if (live) setError((reason as Error).message); } finally { if (live) setLoading(false); }
    }
    void load();
    api<AuthorStatus>('/author/status').then(value => {
      if (!live) return;
      setAuthor(value);
      setConfig(previous => {
        const next = { ...previous };
        // Prefer a connected author, but never change what a saved scene was made with.
        if (!currentId.current && !value.providers.find(item => item.id === previous.provider)?.configured) {
          const fallback = value.providers.find(item => item.id === 'claude' && item.configured) ?? value.providers.find(item => item.configured);
          if (fallback) next.provider = fallback.id;
        }
        if (previous.builder === 'blender' && !value.blender?.configured && !currentId.current) next.builder = 'mujoco';
        return next;
      });
    }).catch(() => {});
    api<{ components: SceneComponent[] } | SceneComponent[]>('/scene-components').then(value => { if (live) setComponents(previous => (previous.length ? previous : Array.isArray(value) ? value : value.components)); }).catch(() => {});
    return () => { live = false; persistDraft(); mounted.current = false; selection.current++; };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Links, the back button and the search palette change the address; this screen follows them.
  useEffect(() => {
    if (loading || busy || address === currentId.current || (address && address === unreachable.current)) return;
    if (address) void open(address); else show(currentId.current);
  }, [address, loading, busy]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { if (current?.id) localStorage.setItem(SCENE_KEY, current.id); }, [current?.id]);
  useEffect(() => { if (!loading && !running) localStorage.setItem(draftKey(current?.id), prompt); }, [current?.id, prompt, loading, running]);

  useEffect(() => {
    if (!running || !current) return;
    let cancelled = false; let timer: ReturnType<typeof setTimeout>;
    const id = current.id;
    async function poll() {
      try {
        const next = await api<SceneRecord>('/scenes/' + id);
        if (cancelled || currentId.current !== id) return;
        setCurrent(next); remember(next); setConversation(previous => [...previous.filter(item => item.id !== id), next]);
        if (activeScene(next)) { timer = setTimeout(poll, 1000); return; }
        setConfig(configFrom(next)); void refreshSystem();
        await loadSceneData(next, selection.current);
        const knownAssets = await api<SceneAsset[]>('/assets');
        if (mounted.current && currentId.current === id) setAssets(knownAssets);
      } catch (reason) { if (mounted.current && currentId.current === id) { setError((reason as Error).message + ' Reopen this scene to reload its evidence.'); if (!cancelled) timer = setTimeout(poll, 2500); } }
    }
    timer = setTimeout(poll, 750);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [current?.id, running]); // eslint-disable-line react-hooks/exhaustive-deps

  function newScene() {
    persistDraft(); selection.current++; show(); localStorage.removeItem(SCENE_KEY);
    setCurrent(undefined); setConversation([]); setTruncated(false); setArtifact(undefined); setObjects([]); setConstraints([]); setSelectedId(null); setTrajectoryRender(undefined); setCodeError('');
    setConfig({ ...emptyConfig(), provider: config.provider, embodiment: isGeneralEmbodiment(config.embodiment) ? config.embodiment : 'code-world-v1' });
    setPrompt(localStorage.getItem(draftKey()) ?? ''); setError(''); setEditing(false);
  }

  async function saveDraft() {
    const written = prompt.trim().slice(0, 48) || UNTITLED, named = config.name.trim();
    const name = parent ? named || UNTITLED : !current && named && named !== UNTITLED ? named : written;
    const draft = await api<SceneRecord>('/scenes', {
      name, prompt: prompt.trim(), provider: config.provider, builder: usesCode ? 'code' : config.builder, embodiment: config.embodiment, task_id: usesCode ? null : config.taskId || null,
      measurements: config.measurements, asset_ids: config.assetIds, image_ids: config.imageIds, selected_object_id: parent ? selectedId : null, ...(parent ? { parent_id: parent.id } : {}),
    });
    const before = currentId.current;
    await acceptScene(draft);
    // The text now belongs to the new draft; the scene it came from starts with an empty composer again.
    localStorage.removeItem(draftKey(before));
    return draft;
  }
  async function queue(id: string) {
    const queued = await api<SceneRecord>('/scenes/' + id + '/generate', {});
    remember(queued); setCurrent(queued); setPrompt(''); localStorage.removeItem(draftKey(id)); void refreshSystem();
    setConversation(previous => (previous.some(item => item.id === queued.id) ? previous.map(item => (item.id === queued.id ? queued : item)) : [...previous, queued]));
  }
  const send = () => perform('send', async () => {
    if (!connection?.configured) throw new Error(connection?.message ?? 'Check the author connection in settings.');
    if (prompt.trim().length < 3) throw new Error('Describe what you want to build or change.');
    // An unchanged draft is sent as it is. Anything else is saved as its own record first.
    const unchanged = current?.status === 'draft' && prompt.trim() === current.prompt && JSON.stringify(config) === JSON.stringify(configFrom(current));
    await queue(unchanged ? current.id : (await saveDraft()).id);
  });
  /** Run the same saved request again after it failed or stopped. Anything typed meanwhile stays in the composer. */
  const retry = () => perform('retry', async () => { if (!current) return; const typed = draftText.current; await queue(current.id); setPrompt(typed); });

  async function runCode(code: string) {
    if (!current) return false;
    const before = current.id; let problem = '';
    const done = await perform('run-code', async () => {
      setCodeError('');
      let next: SceneRecord;
      try { next = await api<SceneRecord>('/scenes/' + before + '/run-code', { code }); } catch (reason) { problem = (reason as Error).message; return; }
      await acceptScene(next, true);
      notify('Ran your code in MuJoCo and saved it as a revision.');
    });
    if (problem && currentId.current === before) setCodeError(problem);
    return done && !problem;
  }
  const cancel = () => perform('cancel', async () => { if (!current) return; const next = await api<SceneRecord>('/scenes/' + current.id + '/cancel', {}); setCurrent(next); remember(next); setConversation(previous => previous.map(item => (item.id === next.id ? next : item))); void refreshSystem(); });

  const upload = (files: File[]) => perform('upload', async () => {
    if (files.length + config.imageIds.length > (author?.max_images ?? 4)) throw new Error('Attach up to four photos.');
    for (const file of files) if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type) || file.size > (author?.max_image_bytes ?? 8388608)) throw new Error('Choose JPEG, PNG or WebP photos up to 8 MiB each.');
    for (const file of files) { const reference = await api<ReferenceImage>('/references', { name: file.name, data_url: await dataUrl(file) }); setReferences(previous => [reference, ...previous]); setConfig(previous => ({ ...previous, imageIds: [...previous.imageIds, reference.id] })); }
  });
  const uploadMesh = (file: File) => perform('mesh', async () => {
    if (!file.name.toLowerCase().endsWith('.obj') || file.size > 262144) throw new Error('Choose a geometry-only OBJ up to 256 KiB.');
    const asset = await api<SceneAsset>('/assets', { name: file.name, obj: await file.text() }); setAssets(previous => [asset, ...previous]); setConfig(previous => ({ ...previous, assetIds: previous.assetIds.length < 4 ? [...previous.assetIds, asset.id] : previous.assetIds }));
  });
  /** Simulate a supplied example. No model is called. */
  const template = (useCode = true, chosen?: SceneEmbodiment) => perform('template', async () => {
    const builder = useCode ? 'code' : config.builder === 'blender' ? 'blender' : 'mujoco';
    await acceptScene(await api<SceneRecord>('/scenes/template?task_id=' + encodeURIComponent(useCode ? '' : config.taskId) + '&embodiment=' + (chosen ?? config.embodiment) + '&builder=' + builder, {}));
    notify('Simulated the example in MuJoCo. No model was called.');
  });
  const renderTrajectory = (preset: RenderPreset) => perform('trajectory', async () => {
    if (!current?.artifact_id) return;
    const result = await api<TrajectoryRender>('/blender/render-trajectory', { artifact_id: current.artifact_id, cameras: ['overview'], max_frames: 6, width: 480, height: 360, samples: 8, randomization: preset, seed: 42, engine: 'CYCLES' });
    setTrajectoryRender(result); notify(`Rendered ${result.frame_count} frames in Blender.`);
  });
  const editObject = (id: string, changes: { position?: number[]; size?: number[]; color?: number[] }) => perform('edit', async () => { if (!current) return; await acceptScene(await api<SceneRecord>('/scenes/' + current.id + '/edit', { object_id: id, ...changes }), true); setSelectedId(id); });
  const insertComponent = (id: string) => perform('component', async () => { if (current) await acceptScene(await api<SceneRecord>('/scenes/' + current.id + '/components', { component_id: id }), true); });
  const applySpec = (source: string) => perform('source', async () => {
    if (!current) return;
    let spec: unknown;
    try { spec = JSON.parse(source); } catch (reason) { throw new Error('The specification is not valid JSON. ' + (reason as Error).message); }
    await acceptScene(await api<SceneRecord>('/scenes/' + current.id + '/preview', spec));
  });
  const importPackage = (file: File) => perform('import', async () => {
    if (!file.name.toLowerCase().endsWith('.zip') || file.size > 64 * 1024 * 1024) throw new Error('Choose a scene package ZIP up to 64 MiB.');
    const encoded = (await dataUrl(file)).split(',')[1]; await acceptScene(await api<SceneRecord>('/scenes/import', { data_base64: encoded }));
    const [images, meshes, knownTasks] = await Promise.all([api<ReferenceImage[]>('/references'), api<SceneAsset[]>('/assets'), api<TaskSpec[]>('/tasks')]); setReferences(images); setAssets(meshes); setTasks(knownTasks); notify('Package imported and simulated again. Blender source files stay archived with the scene.');
  });
  /** A tabletop scene exports as a package that can be imported again. The server has no package for a code scene, so that exports its program. */
  const exportScene = () => perform('export', async () => {
    if (!current) return;
    let file: Blob, extension = '.zip';
    const program = current.spec?.code;
    if (program) { file = new Blob([program], { type: 'text/x-python' }); extension = '.py'; } else {
      const response = await fetch('/api/scenes/' + current.id + '/package');
      if (!response.ok) { const body = await response.json().catch(() => undefined) as { detail?: unknown } | undefined; throw new Error('This scene could not be exported. ' + (typeof body?.detail === 'string' && body.detail.length < 200 ? body.detail + '.' : 'The server refused to package it.')); }
      file = await response.blob();
    }
    const link = document.createElement('a'); link.href = URL.createObjectURL(file); link.download = (current.name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'scene') + extension;
    link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  });
  const refreshConnection = () => perform('connection', async () => setAuthor(await api<AuthorStatus>('/author/status?refresh=true')));
  const addTask = (saved: TaskSpec) => { setTasks(previous => [saved, ...previous]); patchConfig({ taskId: saved.id ?? '' }); notify('New task version saved and selected for the next request.'); };

  return {
    author, scenes, current, conversation, truncated, references, tasks, assets, components, objects, constraints, config, prompt, artifact, selectedId, selected, busy, loading, editing, running, blocked, ready, connection, task, parent, usesCode, codeError, trajectoryRender,
    notify, patchConfig, setPrompt, setSelectedId, setEditing, setCodeError, perform, open, newScene, saveDraft, send, retry, runCode, cancel, upload, uploadMesh, template, renderTrajectory, editObject, insertComponent, applySpec, importPackage, exportScene, refreshConnection, addTask,
  };
}
export type SceneStudio = ReturnType<typeof useSceneStudio>;
