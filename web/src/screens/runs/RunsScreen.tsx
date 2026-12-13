import { useEffect, useRef, useState } from 'react';
import { useRoute } from '../../shell/router';
import { useLoad, type RunRow } from '../../studio/records';
import { useStudio } from '../../studio/store';
import { History, NO_FILTER, type Filter } from './History';
import { Trace } from './Trace';
import './runs.css';

export default function RunsScreen() {
  const { parts: [kind, id] } = useRoute();
  const { system } = useStudio();
  const runs = useLoad<RunRow[]>('/runs');
  // Filters and the place in the list survive opening a run and coming back.
  const [filter, setFilter] = useState<Filter>(NO_FILTER);
  const place = useRef(0);

  // Follow the job lanes: read the list again while something runs, and once more when it ends.
  const working = !!system?.lanes.some(lane => lane.running.length || lane.waiting.length);
  const worked = useRef(false);
  const { reload, poll } = runs;
  useEffect(() => {
    if (!working) { if (worked.current) reload(); worked.current = false; return; }
    worked.current = true;
    reload();
    const timer = setInterval(() => { if (!document.hidden) poll(); }, 5000);
    return () => clearInterval(timer);
  }, [working, reload, poll]);

  return kind && id ? <Trace key={kind + id} kind={kind} id={id} runs={runs.value} /> : <History runs={runs} filter={filter} onFilter={setFilter} place={place} />;
}
