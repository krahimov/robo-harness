import type { Artifact } from './types';

// The default block may be stationary when a task moves an additional object.
// Keep the 3D path and the height trace on the same recorded body.
export function trackedObject(recording?: Artifact): string | undefined {
  const objects = recording?.frames[0]?.objects;
  if (!objects) return;
  const task = recording?.task;
  const targets = [...(task?.operations ?? []), ...(task?.requirements ?? [])];
  return (
    targets.find((item) => item.object_id && Object.hasOwn(objects, item.object_id))?.object_id ??
    Object.keys(objects)[0]
  );
}
