import { Component, lazy, type ComponentType, type LazyExoticComponent, type ReactNode } from 'react';
import { Button, Empty, ToastProvider } from './ui';
import { Shell } from './shell/Shell';
import { useRoute, type ScreenId } from './shell/router';
import { StudioProvider } from './studio/store';

const SCREENS: Record<ScreenId, LazyExoticComponent<ComponentType>> = {
  build: lazy(() => import('./screens/build/BuildScreen')),
  scenes: lazy(() => import('./screens/scenes/ScenesScreen')),
  demonstrations: lazy(() => import('./screens/demonstrations/DemonstrationsScreen')),
  teach: lazy(() => import('./screens/teach/TeachScreen')),
  checkpoints: lazy(() => import('./screens/checkpoints/CheckpointsScreen')),
  workspace: lazy(() => import('./screens/workspace/WorkspaceScreen')),
  experiments: lazy(() => import('./screens/experiments/ExperimentsScreen')),
  judges: lazy(() => import('./screens/judges/JudgesScreen')),
  compare: lazy(() => import('./screens/compare/CompareScreen')),
  studies: lazy(() => import('./screens/studies/StudiesScreen')),
  runs: lazy(() => import('./screens/runs/RunsScreen')),
  adapters: lazy(() => import('./screens/adapters/AdaptersScreen')),
  system: lazy(() => import('./screens/system/SystemScreen')),
};

/** A screen that fails to draw leaves the rest of the studio usable. */
class Boundary extends Component<{ children: ReactNode }, { problem?: Error }> {
  state: { problem?: Error } = {};
  static getDerivedStateFromError(problem: Error) { return { problem }; }
  render() {
    if (!this.state.problem) return this.props.children;
    return <Empty title="This screen stopped working" action={<Button onClick={() => this.setState({ problem: undefined })}>Open it again</Button>}>{this.state.problem.message}</Empty>;
  }
}

function CurrentScreen() {
  const { screen } = useRoute();
  const Screen = SCREENS[screen];
  return <Boundary key={screen}><Screen /></Boundary>;
}

export default function App() {
  return <ToastProvider><StudioProvider><Shell><CurrentScreen /></Shell></StudioProvider></ToastProvider>;
}
