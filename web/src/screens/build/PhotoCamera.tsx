/** Take a reference photo with a camera of this device. The photo is only uploaded after it is captured. */
import { useEffect, useRef, useState } from 'react';
import { Camera, Loader2 } from 'lucide-react';
import { Button, Dialog, Notice } from '../../ui';

export function PhotoCamera({ onClose, onCapture, onFallback }: { onClose: () => void; onCapture: (file: File) => void; onFallback: () => void }) {
  const video = useRef<HTMLVideoElement>(null);
  const [problem, setProblem] = useState('');
  const [ready, setReady] = useState(false);
  const [capturing, setCapturing] = useState(false);
  useEffect(() => {
    let live = true, stream: MediaStream | undefined;
    navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' }, width: { ideal: 1600 }, height: { ideal: 1200 } }, audio: false }).then(async media => {
      stream = media;
      if (!live) { media.getTracks().forEach(track => track.stop()); return; }
      if (video.current) { video.current.srcObject = media; await video.current.play(); }
    }).catch(reason => { if (live) setProblem((reason as Error).name === 'NotAllowedError' ? 'Camera access was not allowed. Choose a photo file instead.' : 'No camera could be opened. Choose a photo file instead.'); });
    return () => { live = false; stream?.getTracks().forEach(track => track.stop()); };
  }, []);
  function capture() {
    const source = video.current;
    if (!source?.videoWidth) return;
    setCapturing(true);
    const canvas = document.createElement('canvas'); canvas.width = source.videoWidth; canvas.height = source.videoHeight;
    const context = canvas.getContext('2d');
    const failed = () => { setProblem('The photo could not be captured. Try again.'); setCapturing(false); };
    if (!context) { failed(); return; }
    context.drawImage(source, 0, 0);
    canvas.toBlob(blob => { if (blob) onCapture(new File([blob], `workspace-${new Date().toISOString().replaceAll(':', '-')}.jpg`, { type: 'image/jpeg' })); else failed(); }, 'image/jpeg', 0.9);
  }
  return (
    <Dialog title="Take a reference photo" sub="Show the workspace and the objects the robot should handle." onClose={onClose} footer={<><Button onClick={onFallback}>Use device camera or a file</Button><Button variant="primary" icon={Camera} busy={capturing} disabled={!ready || !!problem} onClick={capture}>Capture photo</Button></>}>
      {problem ? <Notice tone="warn">{problem}</Notice> : <div className="bl-camera"><video ref={video} autoPlay playsInline muted onLoadedData={() => setReady(true)} />{!ready && <span role="status"><Loader2 className="spin" size={20} />Opening the camera…</span>}</div>}
    </Dialog>
  );
}
