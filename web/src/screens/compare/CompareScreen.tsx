/** `#/compare` lists the comparisons, `#/compare/new` sets one up, `#/compare/<id>` shows one. */
import { useEffect, useState } from 'react';
import { GitCompareArrows, Plus, SearchX } from 'lucide-react';
import { Button, Card, Empty, Loading, Notice, SearchInput, Segmented, StatusBadge, Table } from '../../ui';
import { IntervalBar } from '../../ui/charts';
import { adapterName, dateTime, humanize, plural, withoutPaths } from '../../ui/format';
import { useLoad } from '../../studio/records';
import { Page } from '../../shell/Page';
import { go, to, useRoute } from '../../shell/router';
import { changedAnywhere, isWithheld, seedSpan, whoIs, type Comparison } from '../../studio/comparisons';
import { ComparisonPage } from './ComparisonPage';
import { NewComparison } from './NewComparison';
import './compare.css';

export default function CompareScreen() {
  const { parts: [id, from] } = useRoute();
  return !id ? <ComparisonList /> : id === 'new' ? <NewComparison key={from ?? ''} from={from} /> : <ComparisonPage key={id} id={id} />;
}

type Origin = 'all' | 'own' | 'study';

function ComparisonList() {
  const { value, error, reload, poll } = useLoad<Comparison[]>('/comparisons');
  const [origin, setOrigin] = useState<Origin>('all');
  const [text, setText] = useState('');
  const running = value?.some(item => item.status === 'running');
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => { if (!document.hidden) poll(); }, 2000);
    return () => clearInterval(timer);
  }, [running, poll]);
  const all = value ?? [], studies = all.filter(item => item.study_id).length;
  const words = text.trim().toLowerCase().split(/\s+/);
  const rows = all.filter(item => (origin === 'all' || (origin === 'study') === !!item.study_id) && words.every(word => [item.name, item.status, ...item.conditions.flatMap(condition => [condition.name, adapterName(condition.adapter)])].join(' ').toLowerCase().includes(word)));
  return (
    <Page screen="compare" sub="A comparison runs two to five conditions on the same starting seeds, with the same robot, task, judge version and time budget. Change the demonstrations, the adapter or the context compiler between them."
      actions={<Button variant="primary" icon={Plus} onClick={() => go('compare', 'new')}>New comparison</Button>}>
      {error ? <Notice tone="fail" title="Could not load the comparisons." actions={<Button size="sm" onClick={reload}>Try again</Button>}>{error}</Notice>
        : !value ? <Loading label="Loading comparisons…" />
        : !all.length ? <Card><Empty icon={GitCompareArrows} title="No comparisons yet" action={<Button icon={Plus} onClick={() => go('compare', 'new')}>Set one up</Button>}>Give two conditions different demonstrations and run both on the same starts. Each start is then a pair, and you can see which ones changed outcome.</Empty></Card>
        : <div className="stack">
          {all.length > 3 && <div className="row wrap">{studies > 0 && studies < all.length && <Segmented<Origin> label="Where it was started" value={origin} onChange={setOrigin} items={[{ id: 'all', label: 'All', count: all.length }, { id: 'own', label: 'Set up here', count: all.length - studies }, { id: 'study', label: 'Phases of studies', count: studies }]} />}<SearchInput label="Search comparisons" placeholder="Search comparisons" value={text} onChange={setText} /><span className="small muted" role="status">{rows.length < all.length && `${rows.length} of ${all.length}`}</span></div>}
          <Card flush label="Comparisons" className="cc-list">
            <Table label="Comparisons" rows={rows} rowKey={item => item.id} onOpen={item => go('compare', item.id)} empty={<Empty compact icon={SearchX} title="No comparison matches" action={<Button size="sm" onClick={() => { setText(''); setOrigin('all'); }}>Clear filters</Button>} />} columns={[
              { key: 'name', header: 'Comparison', width: '27%', sort: item => item.name.toLowerCase(), render: item => <div className="cc-title"><a className="row-link" href={to('compare', item.id)}>{item.name}</a>
                {item.conditions.length > 0 && <p>{plural(item.conditions.length, 'condition')} on {item.seeds.length === 1 ? 'seed' : `${item.seeds.length} seeds,`} <span className="num">{seedSpan(item.seeds)}</span></p>}
                {item.study_id && <p><a href={to('studies', item.study_id)}>{humanize(item.study_phase ?? 'phase')} phase of a study</a></p>}</div> },
              { key: 'status', header: 'State', width: 124, sort: item => item.status, render: item => <StatusBadge status={item.status} /> },
              { key: 'result', header: 'Passes of resolved attempts, 0 to 100%', render: item => isWithheld(item) ? <span className="muted">Hidden until the confirm phase ends</span> : !item.conditions.length ? <span className="muted">{withoutPaths(item.error ?? 'No conditions were stored.')}</span> : <ul className="cc-mini">{item.conditions.map((condition, index) => (
                <li key={condition.experiment_id}><span className="row"><i className={'key-dot tone-' + whoIs(condition.adapter)} /><span className="truncate" title={condition.name}>{condition.name}</span></span><IntervalBar rate={condition.success_rate} ci={condition.confidence_interval} who={whoIs(condition.adapter)} reference={index ? item.conditions[0].success_rate : undefined} label={condition.name} /><span className="num">{condition.resolved ? `${condition.counts.pass}/${condition.resolved}` : 'none'}</span>
                  <span className="small muted">{!index ? 'first' : condition.paired.count ? <><span className="num">{condition.paired.gained}</span> gained, <span className="num">{condition.paired.lost}</span> lost</> : 'no pairs'}</span></li>))}</ul> },
              { key: 'changes', header: 'What changes', width: 190, render: item => <span className="soft cc-what">{item.conditions.length ? changedAnywhere(item.conditions).join(', ').replace(/^./, letter => letter.toUpperCase()) : '—'}</span> },
              { key: 'created', header: 'Created', width: 142, num: true, sort: item => item.created_at, render: item => dateTime(item.created_at) },
            ]} initialSort={{ key: 'created', down: true }} />
          </Card>
          <p className="hint">Gained and lost count the seeds where a condition and the first one ended differently. Rates leave out attempts without a pass or fail verdict. No test is run here: to decide between two conditions, register a <a href={to('studies')}>study</a>.</p>
        </div>}
    </Page>
  );
}
