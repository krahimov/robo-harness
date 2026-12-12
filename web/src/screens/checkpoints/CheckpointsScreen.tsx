import { PackageOpen } from 'lucide-react';
import { Button, Empty, Loading, Notice, useToast } from '../../ui';
import { api } from '../../types';
import { useStudio } from '../../studio/store';
import { Page } from '../../shell/Page';
import { to, useRoute } from '../../shell/router';
import { CheckpointDetail } from './CheckpointDetail';
import { CheckpointTable } from './CheckpointTable';
import { useCheckpoints } from './checkpoints';
import './checkpoints.css';

/** `#/checkpoints` lists every trained student. `#/checkpoints/<id>` is one of them. */
export default function CheckpointsScreen() {
  const { parts: [id] } = useRoute();
  const { perform, refresh } = useStudio();
  const toast = useToast();
  const { policies, runs, error, reload } = useCheckpoints();
  const activate = (policyId: string) => void perform(async () => {
    await api(`/teacher-student/policies/${policyId}/activate`, {});
    reload(); await refresh();
    toast('This checkpoint is now the one the student server loads for Policy v2.');
  });

  const policy = policies?.find(item => item.id === id);
  if (policy && runs) return <CheckpointDetail key={policy.id} policy={policy} policies={policies!} run={runs.find(item => item.id === policy.run_id)} onActivate={activate} />;
  return (
    <Page screen="checkpoints" title={id ? 'Checkpoint' : undefined} sub={id ? undefined : 'Fine-tuned students from Teacher → Student runs. Training changed their weights, so none is in-context learning.'}>
      {error && <Notice tone="fail" title="The checkpoints could not be loaded." actions={<Button size="sm" onClick={reload}>Try again</Button>}>{error}</Notice>}
      {!policies || !runs ? !error && <Loading label="Loading checkpoints…" />
        : id ? <Empty icon={PackageOpen} title="This checkpoint is not in the records" action={<a className="btn" href={to('checkpoints')}>All checkpoints</a>}>The studio has no trained student with the id {id}. It may belong to another data folder.</Empty>
          : !policies.length ? <Empty icon={PackageOpen} title="No checkpoints yet" action={<a className="btn primary" href={to('teach', 'new')}>Set up a run</a>}>A Teacher → Student run saves one checkpoint for its 1-demo baseline and one for each iteration.</Empty>
            : <CheckpointTable policies={policies} runs={runs} />}
    </Page>
  );
}
