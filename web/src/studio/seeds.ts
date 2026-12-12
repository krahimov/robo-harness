/** A first seed for new evidence. */
import { useMemo } from 'react';
import { useLoad } from './records';
import { useRecords } from './store';

export const HIGHEST_SEED = 2 ** 31 - 100;

/** The first round thousand above every seed that a recording, a run or a registered study uses, so the starts are new. */
export function useUnusedSeed() {
  const data = useRecords();
  const { value: studies } = useLoad<{ protocol: { phases: Record<string, { seeds_by_attempt: number[][] }> } }[]>('/studies');
  return useMemo(() => {
    const used = [...data.demos.map(demo => demo.scene.seed), ...data.experiments.map(run => run.scene.seed + run.episodes), ...(studies ?? []).flatMap(study => Object.values(study.protocol.phases).flatMap(phase => phase.seeds_by_attempt.flat()))];
    return (Math.floor(used.filter(seed => seed < HIGHEST_SEED - 10_000).reduce((top, seed) => Math.max(top, seed), 0) / 1000) + 1) * 1000;
  }, [data, studies]);
}
