import { Badge, Dialog, KeyValues, Notice, Table } from '../ui';
import { embodimentName, humanize } from '../ui/format';
import type { PreflightReport } from '../types';

export function PreflightDialog({ report, onClose }: { report: PreflightReport; onClose: () => void }) {
  return (
    <Dialog wide title="Pre-flight audit" sub="What the model will receive, checked before any episode runs." onClose={onClose}>
      <div className="row"><Badge dot tone={report.ok ? 'pass' : 'fail'}>{report.ok ? 'Ready' : 'Issues found'}</Badge></div>
      {report.warnings.map((warning, index) => <Notice key={index} tone={warning.severity === 'error' ? 'fail' : warning.severity === 'warning' ? 'warn' : 'neutral'}>{warning.message}</Notice>)}
      <KeyValues items={[['Embodiment', embodimentName(report.embodiment)], ['Control rate', <span className="num">{report.frequency} Hz</span>], ['Wrist camera mount', <code>{report.wrist_camera_version}</code>], ['Compiled context', <><span className="num">{report.context_compilation.total_selected_frames}</span> frames, {humanize(report.context_compilation.strategy).toLowerCase()}</>]]} />
      {report.demos.length > 0 && <div style={{ border: '1px solid var(--line)', borderRadius: 10 }}><Table dense label="Demonstrations in context" rows={report.demos} rowKey={demo => demo.id} columns={[
        { key: 'name', header: 'Demonstration', render: demo => demo.name },
        { key: 'frames', header: 'Frames', num: true, align: 'right', render: demo => demo.frames },
        { key: 'mean', header: 'Mean step', num: true, align: 'right', render: demo => `${demo.mean_step_cm.toFixed(2)} cm` },
        { key: 'p95', header: '95th percentile', num: true, align: 'right', render: demo => `${demo.p95_step_cm.toFixed(2)} cm` },
        { key: 'grip', header: 'Gripper / grasp changes', num: true, align: 'right', render: demo => `${demo.gripper_transitions} / ${demo.grasp_transitions}` },
      ]} /></div>}
      {Object.entries(report.cameras).map(([camera, images]) => <div key={camera} className="page-grid cols-2">{([['raw', 'as rendered', images.raw], ['crop', '224 × 224, as the model sees it', images.model_eye_224]] as const).map(([key, label, source]) => <figure key={key}><img src={'data:image/jpeg;base64,' + source} alt={`${camera}, ${label}`} style={{ borderRadius: 10, width: '100%' }} /><figcaption className="hint" style={{ marginTop: 5 }}>{humanize(camera)}, {label}</figcaption></figure>)}</div>)}
    </Dialog>
  );
}
