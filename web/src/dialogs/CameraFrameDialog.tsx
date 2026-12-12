import { Dialog } from '../ui';

export type CameraFrame = { image: string; t: number; camera?: string };
export const CameraFrameDialog = ({ frame, onClose }: { frame: CameraFrame; onClose: () => void }) => (
  <Dialog wide title="Simulator camera" sub={`Rendered by MuJoCo from the recorded state at ${frame.t.toFixed(2)} s. This is what a VLM judge sees.`} onClose={onClose}>
    <img src={'data:image/jpeg;base64,' + frame.image} alt={`MuJoCo camera frame at ${frame.t.toFixed(2)} seconds`} style={{ borderRadius: 10, width: '100%' }} />
  </Dialog>
);
