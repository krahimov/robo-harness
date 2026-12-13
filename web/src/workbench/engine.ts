/**
 * The three.js side of the workbench: it draws recorded MuJoCo geometry, moves authored objects, and adds
 * overlays (paths, zones, cameras, callouts). React owns the panels around it and talks to it through `Engine`.
 *
 * Everything that is not recorded geometry sits on OVERLAY, so a look through a scene camera shows the scene alone.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import type { Frame, MeshAssetData } from '../types';

export type EditableSceneObject = {
  id: string; label: string; kind: string; position: number[]; size: number[]; editable: boolean; geom_names: string[];
  color?: number[]; position_axes?: number[]; dimensions_editable?: boolean; constraints?: string[];
};
export type EngineConfig = {
  objects: EditableSceneObject[]; selectedObjectId: string | null; editing: boolean; disabled: boolean; meshLibrary?: Record<string, MeshAssetData>; sceneKey?: string;
  onSelectObject?: (id: string | null) => void; onMoveObject?: (id: string, position: number[]) => void; onPick?: (geom: string | null) => void; onDragging?: (dragging: boolean) => void;
};
/** `free` is the orbit camera. `camera:<name>` looks through a camera recorded with the scene. */
export type ViewId = 'free' | `camera:${string}`;
export type Preset = 'home' | 'top' | 'side' | 'front';
export type Callout = { id: string; title: string; detail?: string; position: number[]; tone?: string };
export type Path = { id: string; points: number[][]; color: string; dashed?: boolean };
export type Zone = { id: string; bounds: number[]; color: string };
export type Overlays = {
  grid: boolean; axes: boolean; cameras: boolean; labels: boolean;
  /** Recorded geoms to leave out, by name. */
  hidden: Set<string>;
  /** Geoms that get an outline, for example the body of the joint under the pointer. */
  focus: string[];
  /** Geoms of movable objects, which carry a thin edge line. */
  movable: Set<string>;
  paths: Path[]; zones: Zone[]; callouts: Callout[];
  /** Index of the current frame, so a path can separate what has happened from what comes. */
  at: number;
};
export type Engine = {
  setFrame(frame?: Frame): void;
  syncEditing(): void;
  setOverlays(next: Overlays): void;
  setView(view: ViewId): void;
  preset(view: Preset): void;
  zoom(factor: number): void;
  /** Also draw this scene camera into a small canvas. Pass null to stop. */
  setInset(canvas: HTMLCanvasElement | null, camera: string | null): void;
  dispose(): void;
};

const OVERLAY = 1;
const WORLD_SCALE = new Set(['code-world-v1', 'unitree-g1-humanoid-v1', 'unitree-go2-quadruped-v1', 'franka-freeform-v1', 'general-world-v1']);
const isWorldScale = (embodiment?: string) => WORLD_SCALE.has(embodiment ?? '');

let pandaVisuals: Promise<THREE.Group> | undefined;
function loadPandaVisuals() {
  pandaVisuals ??= fetch('/api/robot-visuals/franka-panda-v1.glb').then(async response => {
    if (!response.ok) throw new Error('Optional Panda CAD is unavailable.');
    return (await new GLTFLoader().parseAsync(await response.arrayBuffer(), '')).scene;
  }).catch(error => { pandaVisuals = undefined; throw error; });
  return pandaVisuals;
}

const setRotation = (matrix: THREE.Matrix4, m: number[]) => matrix.set(m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0, 0, 0, 0, 1);
function disposeTree(root: THREE.Object3D) {
  root.removeFromParent();
  root.traverse(item => {
    if (!(item instanceof THREE.Mesh || item instanceof THREE.Line)) return;
    item.geometry.dispose();
    (Array.isArray(item.material) ? item.material : [item.material]).forEach(material => material.dispose());
  });
}

/** Throws when WebGL is unavailable. `labels` is an empty element laid over `host`. */
export function createEngine(host: HTMLElement, labels: HTMLElement, config: () => EngineConfig): Engine {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const background = new THREE.Color(getComputedStyle(host).getPropertyValue('--viewport-background').trim() || '#171b1a');
  renderer.setClearColor(background);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  const canvas = renderer.domElement;
  canvas.tabIndex = 0;
  host.appendChild(canvas);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 80);
  camera.layers.enable(OVERLAY);
  camera.up.set(0, 0, 1);
  camera.position.set(1.2, -1.5, 1.05);
  const eyeCamera = new THREE.PerspectiveCamera(58, 4 / 3, 0.005, 80);
  const controls = new OrbitControls(camera, canvas);
  controls.target.set(0, 0, 0.15);
  controls.enableDamping = true; controls.minDistance = 0.2; controls.maxDistance = 18; controls.maxPolarAngle = Math.PI * 0.49;

  scene.add(new THREE.HemisphereLight(0xeef4ff, 0x2a3531, 2.2));
  const light = new THREE.DirectionalLight(0xfff6e4, 2.8);
  light.position.set(-1.8, -2.4, 4.8);
  light.castShadow = true; light.shadow.mapSize.set(2048, 2048); light.shadow.normalBias = 0.004;
  Object.assign(light.shadow.camera, { left: -4.5, right: 4.5, top: 4.5, bottom: -4.5 });
  scene.add(light);
  const rim = new THREE.DirectionalLight(0xa9c6ff, 0.9);
  rim.position.set(2.5, 2.5, 2.8);
  scene.add(rim);

  const overlay = <T extends THREE.Object3D>(object: T) => { object.traverse(item => item.layers.set(OVERLAY)); return object; };
  const grid = overlay(new THREE.GridHelper(10, 40, 0x56635d, 0x29302d));
  grid.rotation.x = Math.PI / 2; grid.position.z = -0.073;
  scene.add(grid);
  const axes = overlay(new THREE.AxesHelper(0.25));
  axes.setColors(new THREE.Color(0xf08a7e), new THREE.Color(0x86caa1), new THREE.Color(0x93b8ff));
  axes.position.z = 0.002; axes.visible = false;
  scene.add(axes);

  // Nothing here animates by itself, so a picture is drawn only after something changed.
  let dirty = true, insetDirty = true, insetAt = 0;
  const invalidate = () => { dirty = true; insetDirty = true; };
  controls.addEventListener('change', () => { dirty = true; });

  const meshes = new Map<string, THREE.Mesh>();
  const signatures = new Map<string, string>();
  const matrix = new THREE.Matrix4();
  const projected = new THREE.Vector3();
  let lastFrame: Frame | undefined;
  let framedKey: string | undefined;
  const frameBounds = new THREE.Box3();
  let disposed = false;
  let overlays: Overlays = { grid: true, axes: false, cameras: false, labels: true, hidden: new Set(), focus: [], movable: new Set(), paths: [], zones: [], callouts: [], at: 0 };

  // --- The optional Panda CAD, posed on the recorded collision geoms -------------------------------------------------
  let requestedPanda = false;
  let pendingPanda: THREE.Group | undefined;
  let robotRoot: THREE.Group | undefined;
  const robotNodes: { node: THREE.Object3D; relative: THREE.Matrix4; anchorOffset: number }[] = [];
  const robotPickMeshes: THREE.Mesh[] = [];
  const installPanda = () => {
    if (!pendingPanda || robotRoot) return;
    robotRoot = pendingPanda.clone(true); pendingPanda = undefined;
    robotRoot.traverse(item => {
      if (!(item instanceof THREE.Mesh)) return;
      item.geometry = item.geometry.clone();
      item.material = Array.isArray(item.material) ? item.material.map(material => material.clone()) : item.material.clone();
      item.castShadow = true; item.receiveShadow = true;
      robotPickMeshes.push(item);
    });
    for (const node of robotRoot.children) {
      node.updateMatrix();
      robotNodes.push({ node, relative: node.matrix.clone(), anchorOffset: Number(node.userData.anchor_offset) });
      node.matrixAutoUpdate = false;
    }
    scene.add(robotRoot);
  };
  const anchorMatrix = new THREE.Matrix4();
  /** Poses the CAD and returns the collision geoms it replaces. Shows the plain geoms when the asset does not match the recording. */
  const syncRobot = (next?: Frame) => {
    const hidden = new Set<string>();
    if (!robotRoot) return hidden;
    const metadata = robotRoot.userData;
    const robotFrame = next as (Frame & { robot_asset_commit?: string }) | undefined;
    const anchors = next?.geoms.filter(geom => /^panda_geom_\d+$/.test(geom.name)).sort((a, b) => Number(a.name.slice(11)) - Number(b.name.slice(11))) ?? [];
    const first = anchors.length ? Number(anchors[0].name.slice(11)) : 0;
    const offsets = metadata.collision_offsets as number[] | undefined;
    const matches = next?.embodiment === 'franka-panda-v1' && robotFrame?.robot_asset_commit === metadata.robot_asset_commit && offsets?.length === anchors.length && anchors.every((geom, index) => Number(geom.name.slice(11)) - first === offsets[index]);
    robotRoot.visible = !!matches && !anchors.some(geom => overlays.hidden.has(geom.name));
    if (!matches) return hidden;
    const byName = new Map(anchors.map(geom => [geom.name, geom]));
    for (const { node, relative, anchorOffset } of robotNodes) {
      const geom = byName.get('panda_geom_' + (first + anchorOffset));
      if (!geom) { robotRoot.visible = false; return hidden; }
      const m = geom.matrix, p = geom.position;
      anchorMatrix.set(m[0], m[1], m[2], p[0], m[3], m[4], m[5], p[1], m[6], m[7], m[8], p[2], 0, 0, 0, 1);
      node.matrix.multiplyMatrices(anchorMatrix, relative); node.matrixWorldNeedsUpdate = true;
    }
    anchors.forEach(geom => hidden.add(geom.name));
    return hidden;
  };

  // --- Moving an authored object. The gizmo moves an anchor; every mapped geom keeps its offset to it. ----------------
  const anchor = new THREE.Object3D();
  scene.add(anchor);
  const transform = new TransformControls(camera, canvas);
  transform.setMode('translate'); transform.setSpace('world'); transform.setSize(0.8);
  transform.getRaycaster().layers.enable(OVERLAY);
  const transformHelper = overlay(transform.getHelper());
  scene.add(transformHelper);
  const boxOutline = (color: string) => {
    const box = new THREE.Box3();
    const helper = new THREE.Box3Helper(box, new THREE.Color(color));
    const material = helper.material as THREE.LineBasicMaterial;
    material.depthTest = false; material.transparent = true; material.opacity = 0.95;
    helper.renderOrder = 1000; helper.visible = false;
    scene.add(overlay(helper));
    return { helper, show(names: string[]) {
      box.makeEmpty();
      for (const name of names) {
        const mesh = meshes.get(name);
        if (mesh) { mesh.updateWorldMatrix(true, false); box.expandByObject(mesh); continue; }
        // A collision geom that the CAD replaces has no mesh of its own; its recorded centre still says where the part is.
        const geom = robotRoot?.visible ? lastFrame?.geoms.find(item => item.name === name) : undefined;
        if (geom) { const reach = Math.max(...geom.size.filter(Number.isFinite)); box.expandByPoint(projected.fromArray(geom.position).addScalar(reach)); box.expandByPoint(projected.fromArray(geom.position).addScalar(-reach)); }
      }
      helper.visible = !box.isEmpty();
      if (helper.visible) { box.expandByScalar(0.003); helper.updateMatrixWorld(true); }
    } };
  };
  const selection = boxOutline('#93b8ff');
  const focus = boxOutline('#e5b869');
  type Drag = { id: string; start: THREE.Vector3; positions: Map<string, THREE.Vector3>; axes: number[] };
  let drag: Drag | null = null;
  let pointerStart: { x: number; y: number; transformed: boolean } | null = null;
  const selectedObject = () => config().objects.find(object => object.id === config().selectedObjectId);
  const updateOutline = () => { const object = selectedObject(); selection.show(config().editing && object ? object.geom_names : []); invalidate(); };
  const restoreDrag = () => {
    if (!drag) return;
    for (const [name, position] of drag.positions) meshes.get(name)?.position.copy(position);
    anchor.position.copy(drag.start);
    drag = null; config().onDragging?.(false); updateOutline();
  };
  const cancelDrag = () => {
    restoreDrag();
    // Clear the library's gesture state too, so Escape cannot commit on the physical pointer-up that follows.
    if (transform.dragging) transform.pointerUp(null);
    controls.enabled = view === 'free';
  };
  const syncSelection = () => {
    const current = config();
    const object = selectedObject();
    canvas.setAttribute('aria-label', current.editing ? '3D scene editor. Select an object and drag its colored axes to move it. Press Escape to cancel a move.' : 'Interactive 3D replay of recorded MuJoCo geometry');
    if (drag) return;
    const allowed = object?.position_axes ?? [0, 1, 2];
    transform.showX = allowed.includes(0); transform.showY = allowed.includes(1); transform.showZ = allowed.includes(2);
    const canMove = current.editing && !current.disabled && view === 'free' && object?.editable && allowed.length > 0 && !!current.onMoveObject && object.geom_names.some(name => meshes.has(name));
    transform.enabled = !!canMove;
    if (canMove && object) { anchor.position.fromArray(object.position); anchor.updateMatrixWorld(true); transform.attach(anchor); } else transform.detach();
    canvas.style.cursor = current.editing && !current.disabled ? 'crosshair' : 'grab';
    updateOutline();
  };
  transform.addEventListener('change', invalidate);
  transform.addEventListener('dragging-changed', event => { controls.enabled = !event.value && view === 'free'; });
  transform.addEventListener('mouseDown', () => {
    const object = selectedObject();
    if (!object?.editable || !config().editing || config().disabled) return;
    drag = { id: object.id, start: new THREE.Vector3().fromArray(object.position), positions: new Map(), axes: object.position_axes ?? [0, 1, 2] };
    for (const name of object.geom_names) { const mesh = meshes.get(name); if (mesh) drag.positions.set(name, mesh.position.clone()); }
    if (pointerStart) pointerStart.transformed = true;
    config().onDragging?.(true);
  });
  transform.addEventListener('objectChange', () => {
    if (!drag) return;
    // Axis permissions also apply to the gizmo's center and plane handles.
    for (let axis = 0; axis < 3; axis++) if (!drag.axes.includes(axis)) anchor.position.setComponent(axis, drag.start.getComponent(axis));
    const delta = anchor.position.clone().sub(drag.start);
    for (const [name, position] of drag.positions) meshes.get(name)?.position.copy(position).add(delta);
    updateOutline();
  });
  transform.addEventListener('mouseUp', () => {
    if (!drag) return;
    const { id, start } = drag;
    const position = anchor.position.toArray();
    const changed = anchor.position.distanceToSquared(start) > 1e-10;
    // Only validated frame data is persistent. A failed or cancelled backend update cannot leave an unsaved position on screen.
    restoreDrag();
    const current = config();
    if (changed && position.every(Number.isFinite) && current.editing && !current.disabled && current.selectedObjectId === id) current.onMoveObject?.(id, position);
  });

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const pointerDown = (event: PointerEvent) => {
    if (event.button !== 0) return;
    canvas.focus({ preventScroll: true });
    pointerStart = { x: event.clientX, y: event.clientY, transformed: transform.dragging };
  };
  const pointerUp = (event: PointerEvent) => {
    const start = pointerStart; pointerStart = null;
    const current = config();
    if (event.button !== 0 || !start || start.transformed || Math.hypot(event.clientX - start.x, event.clientY - start.y) > 5) return;
    const bounds = canvas.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    pointer.set(((event.clientX - bounds.left) / bounds.width) * 2 - 1, (-(event.clientY - bounds.top) / bounds.height) * 2 + 1);
    raycaster.setFromCamera(pointer, camera);
    const hit = raycaster.intersectObjects([...meshes.values(), ...(robotRoot?.visible ? robotPickMeshes : [])], false)[0];
    const name = (hit && [...meshes].find(([, mesh]) => mesh === hit.object)?.[0]) ?? null;
    if (current.editing) { if (!current.disabled) current.onSelectObject?.(name ? current.objects.find(object => object.geom_names.includes(name))?.id ?? null : null); } else current.onPick?.(name);
  };
  const pointerCancel = () => { pointerStart = null; cancelDrag(); syncSelection(); };
  const keyDown = (event: KeyboardEvent) => {
    if (event.key !== 'Escape' || !config().editing) return;
    event.preventDefault();
    if (drag) { cancelDrag(); syncSelection(); } else config().onSelectObject?.(null);
  };
  canvas.addEventListener('pointerdown', pointerDown);
  canvas.addEventListener('pointerup', pointerUp);
  canvas.addEventListener('pointercancel', pointerCancel);
  canvas.addEventListener('keydown', keyDown);
  window.addEventListener('blur', pointerCancel);

  // --- Cameras --------------------------------------------------------------------------------------------------------
  let view: ViewId = 'free';
  let freeView: { position: THREE.Vector3; quaternion: THREE.Quaternion; target: THREE.Vector3; fov: number; near: number } | undefined;
  const preset = (which: Preset) => {
    const center = new THREE.Vector3(0, 0, 0.15);
    let distance = 1.85;
    if (isWorldScale(lastFrame?.embodiment)) {
      if (frameBounds.isEmpty()) { center.set(0.2, 0, 0.65); distance = 2.9; } else {
        frameBounds.getCenter(center);
        distance = Math.min(10, Math.max(1.6, Math.max(0.75, frameBounds.getSize(new THREE.Vector3()).length() * 0.55) * 1.75));
      }
    }
    const offset: Record<Preset, [number, number, number]> = { home: [-0.5, -0.86, 0.5], top: [0, -0.001, 1.15], side: [1.05, 0.001, 0.12], front: [0.001, -1.05, 0.12] };
    if (!isWorldScale(lastFrame?.embodiment)) offset.home = [0.6, -0.75, 0.45];
    camera.position.copy(center).add(new THREE.Vector3(...offset[which]).multiplyScalar(distance));
    controls.target.copy(center);
    controls.update(); invalidate();
  };
  const look = (through: THREE.PerspectiveCamera, eye: NonNullable<Frame['cameras']>[string]) => {
    // A MuJoCo camera and a three.js camera both look along their own -z with +y up, so the pose carries over as is.
    through.position.fromArray(eye.position);
    through.quaternion.setFromRotationMatrix(setRotation(matrix, eye.matrix));
    if (through.fov !== eye.fovy || through.near !== 0.005) { through.fov = eye.fovy; through.near = 0.005; through.updateProjectionMatrix(); }
  };
  const eyeOf = (name: string | null | undefined) => (name ? lastFrame?.cameras?.[name] : undefined);

  // --- Overlays -------------------------------------------------------------------------------------------------------
  const pathLines = new Map<string, { path: Path; done: THREE.Line; rest: THREE.Line; head: THREE.Mesh }>();
  const zoneMeshes = new Map<string, { key: string; root: THREE.Group }>();
  const cameraMarks = new Map<string, THREE.LineSegments>();
  const line = (path: Path, opacity: number) => {
    const geometry = new THREE.BufferGeometry().setFromPoints(path.points.map(point => new THREE.Vector3().fromArray(point)));
    const options = { color: path.color, transparent: true, opacity, depthTest: false };
    const item = new THREE.Line(geometry, path.dashed ? new THREE.LineDashedMaterial({ ...options, dashSize: 0.012, gapSize: 0.009 }) : new THREE.LineBasicMaterial(options));
    if (path.dashed) item.computeLineDistances();
    item.renderOrder = 900;
    scene.add(overlay(item));
    return item;
  };
  const syncPaths = () => {
    const wanted = new Map(overlays.paths.filter(path => path.points.length > 1).map(path => [path.id, path]));
    for (const [id, item] of pathLines) if (wanted.get(id)?.points !== item.path.points) { disposeTree(item.done); disposeTree(item.rest); disposeTree(item.head); pathLines.delete(id); }
    for (const [id, path] of wanted) {
      if (!pathLines.has(id)) {
        const head = overlay(new THREE.Mesh(new THREE.SphereGeometry(0.0055, 12, 8), new THREE.MeshBasicMaterial({ color: path.color, depthTest: false, transparent: true })));
        head.renderOrder = 901; scene.add(head);
        pathLines.set(id, { path, done: line(path, path.dashed ? 0.75 : 0.95), rest: line(path, path.dashed ? 0.25 : 0.28), head });
      }
      const item = pathLines.get(id)!;
      const at = Math.min(path.points.length - 1, Math.max(0, overlays.at));
      item.done.geometry.setDrawRange(0, at + 1); item.rest.geometry.setDrawRange(at, path.points.length - at);
      item.head.position.fromArray(path.points[at]); item.head.visible = !path.dashed;
    }
  };
  const syncZones = () => {
    const wanted = new Map(overlays.zones.map(zone => [zone.id, zone]));
    for (const [id, item] of zoneMeshes) if (!wanted.has(id) || item.key !== wanted.get(id)!.bounds.join()) { disposeTree(item.root); zoneMeshes.delete(id); }
    for (const [id, { bounds: b, color }] of wanted) {
      if (zoneMeshes.has(id)) continue;
      const shape = new THREE.BoxGeometry(b[1] - b[0], b[3] - b[2], b[5] - b[4]);
      const root = new THREE.Group();
      root.add(new THREE.Mesh(shape, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.1, depthWrite: false })), new THREE.LineSegments(new THREE.EdgesGeometry(shape), new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 })));
      root.position.set((b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2);
      scene.add(overlay(root)); zoneMeshes.set(id, { key: b.join(), root });
    }
  };
  const syncCameraMarks = () => {
    const cameras = overlays.cameras ? lastFrame?.cameras ?? {} : {};
    for (const [name, mark] of cameraMarks) if (!cameras[name]) { disposeTree(mark); cameraMarks.delete(name); }
    for (const [name, eye] of Object.entries(cameras)) {
      let mark = cameraMarks.get(name);
      if (!mark) {
        const d = 0.12, h = Math.tan(THREE.MathUtils.degToRad(eye.fovy / 2)) * d, w = (h * 4) / 3;
        const corners = [[-w, h, -d], [w, h, -d], [w, -h, -d], [-w, -h, -d]], o = [0, 0, 0];
        const points = corners.flatMap((corner, index) => [o, corner, corner, corners[(index + 1) % 4]]).concat([[-w * 0.35, h, -d], [0, h * 1.5, -d], [0, h * 1.5, -d], [w * 0.35, h, -d]]);
        mark = overlay(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points.map(point => new THREE.Vector3().fromArray(point))), new THREE.LineBasicMaterial({ color: 0xe5b869, transparent: true, opacity: 0.9, depthTest: false })));
        mark.renderOrder = 902; scene.add(mark); cameraMarks.set(name, mark);
      }
      mark.position.fromArray(eye.position);
      mark.quaternion.setFromRotationMatrix(setRotation(matrix, eye.matrix));
    }
  };

  // Callouts are HTML placed over the picture, so their text stays sharp and readable by assistive tools.
  type Tag = { root: HTMLDivElement; title: HTMLElement; detail: HTMLElement; stem: HTMLElement; width: number; height: number };
  const tags = new Map<string, Tag>();
  const syncTags = () => {
    const wanted = new Map((overlays.labels ? overlays.callouts : []).map(item => [item.id, item]));
    for (const [id, tag] of tags) if (!wanted.has(id)) { tag.root.remove(); tag.stem.remove(); tags.delete(id); }
    for (const [id, item] of wanted) {
      let tag = tags.get(id);
      if (!tag) {
        const root = document.createElement('div'), title = document.createElement('strong'), detail = document.createElement('span'), stem = document.createElement('i');
        root.className = 'callout'; stem.className = 'callout-stem';
        root.append(title, detail); labels.append(stem, root);
        tag = { root, title, detail, stem, width: 0, height: 0 }; tags.set(id, tag);
      }
      if (tag.title.textContent !== item.title || tag.detail.textContent !== (item.detail ?? '')) { tag.title.textContent = item.title; tag.detail.textContent = item.detail ?? ''; tag.width = 0; }
      const tone = item.tone ?? 'var(--ink-2)';
      tag.root.style.setProperty('--tone', tone); tag.stem.style.setProperty('--tone', tone);
    }
  };
  const placeTags = (through: THREE.PerspectiveCamera) => {
    const width = host.clientWidth, height = host.clientHeight;
    const boxes: { x: number; y: number; w: number; h: number }[] = [];
    const points = overlays.callouts.map(item => { projected.fromArray(item.position).project(through); return { item, x: (projected.x * 0.5 + 0.5) * width, y: (0.5 - projected.y * 0.5) * height, visible: projected.z < 1 && Math.abs(projected.x) < 1.02 && Math.abs(projected.y) < 1.02 }; }).sort((a, b) => a.y - b.y);
    for (const { item, x, y, visible } of points) {
      const tag = tags.get(item.id);
      if (!tag) continue;
      tag.root.hidden = tag.stem.hidden = !visible;
      if (!visible) continue;
      if (!tag.width) { tag.width = tag.root.offsetWidth; tag.height = tag.root.offsetHeight; }
      const w = tag.width, h = tag.height;
      const right = x + 22 + w < width - 8;
      const left = right ? x + 22 : x - 22 - w;
      let top = Math.min(height - h - 48, Math.max(50, y - 30 - h / 2));
      // Move down past tags that are already placed, then keep whatever stays inside the picture.
      for (let turn = 0; turn < boxes.length; turn++) { const clash = boxes.find(box => left < box.x + box.w + 4 && left + w + 4 > box.x && top < box.y + box.h + 4 && top + h + 4 > box.y); if (!clash) break; top = clash.y + clash.h + 5; }
      boxes.push({ x: left, y: top, w, h });
      tag.root.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
      const endX = right ? left : left + w, endY = top + h / 2, length = Math.hypot(endX - x, endY - y);
      tag.stem.style.width = length + 'px';
      tag.stem.style.transform = `translate(${x}px, ${y}px) rotate(${Math.atan2(endY - y, endX - x)}rad)`;
    }
  };

  // --- Frames ---------------------------------------------------------------------------------------------------------
  const shapeOf = (geom: Frame['geoms'][number], vertices?: number[][], faces?: number[][]): THREE.BufferGeometry => {
    const size = (index: number) => Math.max(0.002, geom.size[index] ?? 0);
    if (geom.type === 'mesh' && vertices && faces?.length) {
      const shape = new THREE.BufferGeometry();
      shape.setAttribute('position', new THREE.Float32BufferAttribute(vertices.flat(), 3)); shape.setIndex(faces.flat()); shape.computeVertexNormals();
      return shape;
    }
    if (geom.type === 'sphere') return new THREE.SphereGeometry(size(0), 24, 16);
    if (geom.type === 'capsule') return new THREE.CapsuleGeometry(size(0), size(1) * 2, 6, 18).rotateX(Math.PI / 2);
    if (geom.type === 'cylinder') return new THREE.CylinderGeometry(size(0), size(0), size(1) * 2, 28).rotateX(Math.PI / 2);
    return new THREE.BoxGeometry(...(geom.size.map(half => Math.max(0.004, half * 2)) as [number, number, number]));
  };
  const setFrame = (next?: Frame) => {
    cancelDrag();
    lastFrame = next;
    grid.position.z = isWorldScale(next?.embodiment) ? 0.0005 : -0.073;
    if (next?.embodiment === 'franka-panda-v1' && !requestedPanda) { requestedPanda = true; loadPandaVisuals().then(group => { if (!disposed) { pendingPanda = group; dirty = true; } }).catch(() => {}); }
    const replaced = syncRobot(next);
    const library = config().meshLibrary;
    const visible = new Set<string>();
    for (const geom of next?.geoms ?? []) {
      if (geom.color[3] === 0 || replaced.has(geom.name) || overlays.hidden.has(geom.name)) continue;
      visible.add(geom.name);
      let mesh = meshes.get(geom.name);
      const stored = geom.mesh_id ? library?.[geom.mesh_id] : undefined;
      const vertices = geom.mesh_vertices ?? stored?.vertices, faces = geom.mesh_faces ?? stored?.faces;
      const signature = geom.mesh_id ? JSON.stringify([geom.type, geom.mesh_id, !!stored, geom.color]) : JSON.stringify([geom.type, geom.size, geom.color, vertices, faces]);
      if (mesh && signatures.get(geom.name) !== signature) { disposeTree(mesh); meshes.delete(geom.name); mesh = undefined; }
      if (!mesh) {
        const shape = shapeOf(geom, vertices, faces);
        const alpha = geom.color[3] ?? 1;
        mesh = new THREE.Mesh(shape, new THREE.MeshStandardMaterial({ color: new THREE.Color(...(geom.color.slice(0, 3) as [number, number, number])), opacity: alpha, transparent: alpha < 1, roughness: 0.52, metalness: geom.name.includes('rail') || geom.name === 'shaft' || geom.type === 'mesh' ? 0.28 : 0.12 }));
        mesh.castShadow = true; mesh.receiveShadow = true;
        meshes.set(geom.name, mesh); signatures.set(geom.name, signature); scene.add(mesh);
      }
      const marked = overlays.movable.has(geom.name) && geom.type !== 'mesh';
      if (marked !== mesh.children.length > 0) {
        if (marked) mesh.add(overlay(new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry, 30), new THREE.LineBasicMaterial({ color: 0xffc98f, transparent: true, opacity: 0.55 })))); else [...mesh.children].forEach(disposeTree);
      }
      mesh.position.fromArray(geom.position);
      mesh.quaternion.setFromRotationMatrix(setRotation(matrix, geom.matrix));
    }
    for (const [name, mesh] of meshes) if (!visible.has(name)) { disposeTree(mesh); meshes.delete(name); signatures.delete(name); }
    const key = (config().sceneKey ?? '') + ':' + (next?.embodiment ?? '');
    if (next && framedKey !== key && meshes.size > 0) {
      framedKey = key;
      frameBounds.makeEmpty();
      for (const [name, mesh] of meshes) if (!/wall|floor|ground|backdrop/i.test(name)) { mesh.updateWorldMatrix(true, false); const box = new THREE.Box3().setFromObject(mesh); if (box.getSize(projected).length() < 12) frameBounds.union(box); }
      if (frameBounds.isEmpty()) for (const mesh of meshes.values()) { mesh.updateWorldMatrix(true, false); frameBounds.expandByObject(mesh); }
      if (freeView) { const held = view; view = 'free'; leave(); view = held; }
      preset('home');
    }
    syncCameraMarks(); focus.show(overlays.focus); syncSelection(); invalidate();
  };

  const leave = () => {
    if (!freeView) return;
    camera.position.copy(freeView.position); camera.quaternion.copy(freeView.quaternion); controls.target.copy(freeView.target);
    camera.fov = freeView.fov; camera.near = freeView.near; camera.updateProjectionMatrix();
    camera.layers.enable(OVERLAY);
    freeView = undefined;
  };

  let inset: { canvas: HTMLCanvasElement; camera: string } | null = null;
  const drawInset = () => {
    const eye = eyeOf(inset?.camera);
    if (!inset || !eye) return;
    const width = inset.canvas.width, height = inset.canvas.height, ratio = renderer.getPixelRatio();
    const context = inset.canvas.getContext('2d');
    // A small picture cannot hold the inset at full size, so it is drawn smaller there and enlarged when it is copied.
    const fit = Math.min(1, canvas.width / width, canvas.height / height), w = Math.floor(width * fit), h = Math.floor(height * fit);
    if (!context || w < 2 || h < 2) return;
    eyeCamera.aspect = width / height; eyeCamera.near = 0; // forces `look` to refresh the projection
    look(eyeCamera, eye);
    // Render into a corner of the main canvas and copy it at once; the full picture is drawn over it right after.
    renderer.setScissorTest(true); renderer.setScissor(0, 0, w / ratio, h / ratio); renderer.setViewport(0, 0, w / ratio, h / ratio);
    renderer.render(scene, eyeCamera);
    context.drawImage(canvas, 0, canvas.height - h, w, h, 0, 0, width, height);
    renderer.setScissorTest(false); renderer.setViewport(0, 0, canvas.clientWidth, canvas.clientHeight);
  };

  const resize = new ResizeObserver(() => {
    const { width, height } = host.getBoundingClientRect();
    if (!width || !height) return;
    renderer.setSize(width, height); camera.aspect = width / height; camera.updateProjectionMatrix(); invalidate();
  });
  resize.observe(host);

  let animation = 0;
  const draw = (now: number) => {
    animation = requestAnimationFrame(draw);
    // Let an active object move finish before replacing optional robot bounds.
    if (pendingPanda && !drag) { installPanda(); setFrame(lastFrame); }
    const eye = view === 'free' ? undefined : eyeOf(view.slice(7));
    if (eye) {
      if (!freeView) { freeView = { position: camera.position.clone(), quaternion: camera.quaternion.clone(), target: controls.target.clone(), fov: camera.fov, near: camera.near }; controls.enabled = false; camera.layers.disable(OVERLAY); }
      look(camera, eye);
    } else {
      if (freeView) { leave(); controls.enabled = true; dirty = true; }
      controls.update();
    }
    const insetDue = !!inset && insetDirty && now - insetAt > 90;
    if (!dirty && !insetDue) return;
    if (insetDue) { drawInset(); insetAt = now; insetDirty = false; }
    dirty = false;
    renderer.render(scene, camera);
    placeTags(camera);
  };
  animation = requestAnimationFrame(draw);

  return {
    setFrame,
    syncEditing() { cancelDrag(); syncSelection(); },
    setOverlays(next) {
      const before = overlays;
      overlays = next;
      grid.visible = next.grid; axes.visible = next.axes;
      syncPaths(); syncZones(); syncTags();
      if (before.hidden !== next.hidden || before.movable !== next.movable) setFrame(lastFrame); else { syncCameraMarks(); focus.show(next.focus); }
      invalidate();
    },
    setView(next) { view = next; syncSelection(); invalidate(); },
    preset(which) { view = 'free'; leave(); controls.enabled = true; preset(which); },
    zoom(factor) { if (view !== 'free') return; camera.position.sub(controls.target).multiplyScalar(factor).add(controls.target); controls.update(); invalidate(); },
    setInset(target, name) { inset = target && name ? { canvas: target, camera: name } : null; insetDirty = true; insetAt = 0; },
    dispose() {
      disposed = true;
      cancelAnimationFrame(animation); resize.disconnect();
      canvas.removeEventListener('pointerdown', pointerDown); canvas.removeEventListener('pointerup', pointerUp); canvas.removeEventListener('pointercancel', pointerCancel); canvas.removeEventListener('keydown', keyDown);
      window.removeEventListener('blur', pointerCancel);
      controls.dispose(); transformHelper.removeFromParent(); transform.dispose();
      for (const child of [...scene.children]) disposeTree(child);
      renderer.dispose(); canvas.remove(); labels.replaceChildren();
    },
  };
}
