import { Box, ClipboardCheck, Cpu, FlaskConical, GitCompareArrows, GraduationCap, Hammer, History, Layers3, Library, Microscope, Package, Plug, type LucideIcon } from 'lucide-react';
import type { ScreenId } from './router';

export type NavItem = { id: ScreenId; label: string; icon: LucideIcon };
/** The sidebar follows the work: author a scene, demonstrate, teach, evaluate, compare. */
export const NAV: { area: string; items: NavItem[] }[] = [
  { area: 'Author', items: [{ id: 'build', label: 'Scene builder', icon: Hammer }, { id: 'scenes', label: 'Scene library', icon: Library }] },
  { area: 'Demonstrate', items: [{ id: 'demonstrations', label: 'Demonstrations', icon: Layers3 }] },
  { area: 'Teach', items: [{ id: 'teach', label: 'Teacher → Student', icon: GraduationCap }, { id: 'checkpoints', label: 'Checkpoints', icon: Package }] },
  { area: 'Evaluate', items: [{ id: 'workspace', label: 'Workspace', icon: Box }, { id: 'experiments', label: 'Experiments', icon: FlaskConical }, { id: 'judges', label: 'Judges', icon: ClipboardCheck }] },
  { area: 'Compare', items: [{ id: 'compare', label: 'Compare context', icon: GitCompareArrows }, { id: 'studies', label: 'Studies', icon: Microscope }, { id: 'runs', label: 'Run history', icon: History }] },
  { area: 'Platform', items: [{ id: 'adapters', label: 'Adapters', icon: Plug }, { id: 'system', label: 'Compute', icon: Cpu }] },
];
export const areaOf = (screen: ScreenId) => NAV.find(group => group.items.some(item => item.id === screen))?.area ?? '';
export const labelOf = (screen: ScreenId) => NAV.flatMap(group => group.items).find(item => item.id === screen)?.label ?? screen;
