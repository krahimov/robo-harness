import * as THREE from 'three';
import type { Frame } from './types';

export function landmarks(frame?: Frame) {
  if (!frame) return [];
  const items: { name: string; position: number[]; color: string }[] = [];
  if (frame.cameras?.robot_view)
    items.push({ name: 'Robot camera', position: frame.cameras.robot_view.position, color: 'var(--accent)' });
  else if (frame.embodiment === 'cartesian-gripper-v1' || frame.embodiment === 'franka-panda-v1')
    items.push({ name: 'Gripper', position: frame.ee, color: 'var(--accent)' });
  for (const [name, obj] of Object.entries(frame.objects ?? {}).slice(0, 5)) {
    items.push({ name: name.replaceAll('_', ' '), position: obj.position, color: 'var(--warning)' });
  }
  const tray = frame.geoms.find((g) => g.name === 'tray_base' || g.name === 'bin_floor');
  if (tray)
    items.push({ name: tray.name === 'bin_floor' ? 'Bin' : 'Tray', position: tray.position, color: 'var(--ok)' });
  if (frame.robot_base) items.push({ name: 'Arm base', position: frame.robot_base, color: 'var(--soft)' });
  return items;
}

// Place HTML labels in screen space. Leaders terminate at the projected world
// points even while orbiting. Drop a label if none of its placements fit.
export function projectLabels(
  host: HTMLElement,
  camera: THREE.Camera,
  items: ReturnType<typeof landmarks>,
  panel: boolean,
) {
  const w = host.clientWidth,
    h = host.clientHeight;
  const occupied = panel ? [{ x: w - 169, y: 0, r: w, b: 185 }] : [];
  const anchor = new THREE.Vector3();
  items.forEach((item, i) => {
    const node = host.children[i] as HTMLElement | undefined;
    if (!node) return;
    anchor.fromArray(item.position).project(camera);
    const x = ((anchor.x + 1) * w) / 2,
      y = ((1 - anchor.y) * h) / 2;
    node.style.visibility = 'hidden';
    if (Math.abs(anchor.z) > 1 || x < 0 || x > w || y < 0 || y > h) return;
    const width = node.offsetWidth;
    const sign = x < w * 0.5 ? -1 : 1;
    for (const [dx, dy] of [
      [sign * 47, -46],
      [sign * 47, 46],
      [-sign * 47, -46],
      [-sign * 47, 46],
      [sign * 34, -85],
      [-sign * 34, 85],
    ]) {
      const left = x + dx - (dx < 0 ? width : 0),
        top = y + dy - 12;
      const box = { x: left, y: top, r: left + width, b: top + 25 };
      if (
        left < 8 ||
        top < 10 ||
        box.r > w - 8 ||
        box.b > h - 38 ||
        occupied.some((o) => o.x < box.r + 6 && o.r > left - 6 && o.y < box.b + 6 && o.b > top - 6)
      )
        continue;
      occupied.push(box);
      node.style.visibility = 'visible';
      node.style.transform = 'translate(' + left + 'px,' + top + 'px)';
      const leader = node.firstElementChild as HTMLElement;
      leader.style.left = dx < 0 ? '100%' : '0';
      leader.style.width = Math.hypot(dx, dy) + 'px';
      leader.style.transform = 'rotate(' + Math.atan2(-dy, -dx) + 'rad)';
      break;
    }
  });
}
