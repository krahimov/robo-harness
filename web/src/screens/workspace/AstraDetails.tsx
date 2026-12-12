import { KeyValues, More, Notice, StatusBadge } from '../../ui';
import { humanize } from '../../ui/format';
import type { Experiment } from '../../types';

/** How the motion-program actor got to its frozen program. Final cases never feed back into development. */
export function AstraDetails({ run }: { run: Experiment }) {
  if (run.adapter !== 'astra') return null;
  if (run.fault_injection) return <Notice title="Controlled recovery diagnostic.">{run.fault_injection} One recorded episode; no development search or final batch was run.</Notice>;
  return (
    <div className="stack tight">
      <KeyValues items={[['Phase', humanize(run.phase || 'queued')], ['Development', <span className="num">{run.attempts?.length || 0} of {run.max_attempts || 3} proposals</span>], ['Final evaluation', <span className="num">{run.holdout_passes || 0} passed, {run.holdout_completed || 0} done, {run.episodes} planned</span>]]} />
      {run.message && <p className="hint" role="status">{run.message}</p>}
      <p className="hint">{run.feedback_mode === 'checkpoints' ? 'Camera checkpoints can revise the remaining motions within an episode. The starting program and the feedback rules stay frozen for the final evaluation.' : 'Only the motion program is revised between development attempts.'} Task, scene, context and judge stay fixed. Final cases never feed back into development. Human acceptance is separate.</p>
      {run.outcome === 'budget_exhausted' && <Notice tone="warn">No development program passed both checks within this budget, so the final evaluation was not run.</Notice>}
      {!!run.attempts?.length && <More open summary={`Development proposals (${run.attempts.length})`}><ol className="ws-proposals">{run.attempts.map(attempt => <li key={attempt.number}><div className="row between"><strong>Proposal {attempt.number}</strong><StatusBadge status={attempt.status} /></div>{attempt.summary && <p className="hint">{attempt.summary}</p>}{attempt.proposal_artifact_id && <a className="small" href={'/api/artifacts/' + attempt.proposal_artifact_id} target="_blank" rel="noreferrer">Saved model response</a>}{!!attempt.program && <More summary="Motion program"><pre>{JSON.stringify(attempt.program, null, 2)}</pre></More>}</li>)}</ol></More>}
      {!!run.frozen_program && <More summary="Frozen program and final seeds"><p className="hint">These seeds are kept out of development feedback. Tuning on their results would turn them into development cases.</p><code>{run.holdout_seeds?.join(', ')}</code><pre>{JSON.stringify(run.frozen_program, null, 2)}</pre></More>}
    </div>
  );
}
