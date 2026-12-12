import { useRef } from 'react';
import { Download, Fingerprint, X } from 'lucide-react';
import { Source } from './Studio';
import type { TsPolicy, TsRun } from './types';

export default function DatasetRecord({ policy, run }: { policy: TsPolicy; run?: TsRun }) {
  const dialog = useRef<HTMLDialogElement>(null);
  // Old records have a run link but no split snapshot. Never borrow seeds from
  // the currently selected run or silently rewrite the old dataset archive.
  const linked = run?.id === policy.run_id ? run : undefined;
  const split = policy.evaluation_split ?? linked;
  const source = policy.evaluation_split ? 'Checkpoint record' : linked ? 'Saved run' : 'Unavailable';
  const program = policy.program_sha256 ?? linked?.source?.program_sha256;
  const manifest = {
    run_id: policy.run_id,
    policy_id: policy.id,
    iteration: policy.iteration,
    program_sha256: program,
    policy_sha256: policy.policy_sha256,
    dataset_sha256: policy.dataset_sha256,
    training_episodes: policy.training_episodes,
    split_source: source,
    dev_seeds: split?.dev_seeds,
    holdout_seeds: split?.holdout_seeds,
  };
  return (
    <>
      <button
        className="text-button"
        aria-label={'Inspect dataset for ' + policy.name}
        onClick={() => dialog.current?.showModal()}
      >
        <Fingerprint size={14} />
        <code>{policy.dataset_sha256?.slice(0, 10) ?? 'Dataset'}</code>
      </button>
      <dialog
        ref={dialog}
        aria-label="Dataset record"
        onClick={(e) => {
          if (e.target === dialog.current) dialog.current.close();
        }}
      >
        <div className="modal-heading">
          <h2>Dataset record</h2>
          <button className="icon-button" aria-label="Close record" onClick={() => dialog.current?.close()}>
            <X size={16} />
          </button>
        </div>
        <div className="modal-body">
          <div className="between">
            <h3>{policy.name}</h3>
            {policy.run_id && <Source href="teacher-student/runs" id={policy.run_id} label="Run" />}
          </div>
          <dl className="dataset-facts">
            <dt>Dataset SHA-256</dt>
            <dd>{policy.dataset_sha256 || 'Unavailable'}</dd>
            <dt>Weights SHA-256</dt>
            <dd>{policy.policy_sha256}</dd>
            {program && (
              <>
                <dt>Program SHA-256</dt>
                <dd>{program}</dd>
              </>
            )}
            <dt>Training episodes</dt>
            <dd>{policy.training_episodes}</dd>
            <dt>Evaluation split</dt>
            <dd>{source}</dd>
          </dl>
          {split &&
            (['dev_seeds', 'holdout_seeds'] as const).map((key) => (
              <div key={key} className="seed-list">
                <h3>
                  {key === 'dev_seeds' ? 'Development' : 'Held out'} · {split[key].length} starts
                </h3>
                {split[key].map((seed) => (
                  <code key={seed}>{seed}</code>
                ))}
              </div>
            ))}
        </div>
        <div className="modal-footer">
          <a
            className="button"
            download={'split-' + policy.id + '.json'}
            href={'data:application/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(manifest, null, 2))}
          >
            <Download size={14} />
            Manifest JSON
          </a>
          <a className="button primary" href={'/api/teacher-student/policies/' + policy.id + '/dataset'}>
            <Download size={14} />
            Training ZIP
          </a>
        </div>
      </dialog>
    </>
  );
}
