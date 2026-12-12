import { useRef } from 'react';
import { Box, Camera, FileUp, Plus, RefreshCw, Upload, X } from 'lucide-react';
import type { TaskSpec } from '../types';
import type { SceneStudio } from './useSceneStudio';

export function RobotHint({ studio: s, compact = false }: { studio: SceneStudio; compact?: boolean }) {
  const { config, blocked, patchConfig } = s;
  const fixture = config.embodiment === 'cartesian-gripper-v1' || config.embodiment === 'franka-panda-v1';
  return (
    <select
      className={compact ? 'agent-inline-select' : undefined}
      aria-label="Robot hint"
      disabled={blocked}
      value={config.embodiment}
      onChange={(e) => {
        const embodiment = e.target.value as typeof config.embodiment;
        const required = s.task?.required_embodiment;
        patchConfig({ embodiment, taskId: required && required !== embodiment ? '' : config.taskId });
      }}
    >
      {fixture ? (
        <>
          <option value="cartesian-gripper-v1">Cartesian · idealized grasp</option>
          <option value="franka-panda-v1">Franka Panda</option>
        </>
      ) : (
        <>
          <option value="code-world-v1">Any Robot (Code)</option>
          <option value="unitree-g1-humanoid-v1">Unitree G1 Humanoid</option>
          <option value="unitree-go2-quadruped-v1">Unitree Go2 Quadruped</option>
          <option value="franka-freeform-v1">Franka Panda Arm</option>
          {config.embodiment === 'general-world-v1' && <option value="general-world-v1">General scene</option>}
        </>
      )}
    </select>
  );
}

export default function SceneSettings({
  studio: s,
  onClose,
  onEditTask,
  onCamera,
}: {
  studio: SceneStudio;
  onClose: () => void;
  onEditTask: (task: TaskSpec) => void;
  onCamera: () => void;
}) {
  const meshInput = useRef<HTMLInputElement>(null);
  const { config, patchConfig, blocked } = s;
  const fixture = config.embodiment === 'cartesian-gripper-v1' || config.embodiment === 'franka-panda-v1';
  return (
    <section className="agent-settings" aria-label="Scene settings">
      <header>
        <h2>Scene settings</h2>
        <button className="agent-icon" aria-label="Close scene settings" onClick={onClose}>
          <X size={16} />
        </button>
      </header>
      <div className="agent-settings-body">
        <label>
          Scene name
          <input
            value={config.name}
            disabled={blocked}
            maxLength={100}
            onChange={(e) => patchConfig({ name: e.target.value })}
          />
        </label>
        <div className="agent-field-row">
          <label>
            Author model &amp; connection
            <select
              value={config.provider}
              disabled={blocked}
              onChange={(e) => patchConfig({ provider: e.target.value as typeof config.provider })}
            >
              <option value="claude">Claude Opus 5.5 · high (Claude Code)</option>
              <option value="codex">GPT-6 Astra · Codex subscription</option>
              <option value="openai">GPT-6 Astra · OpenAI API</option>
            </select>
          </label>
          <label>
            Simulation engine
            <select
              value={fixture ? config.builder : 'code'}
              disabled={blocked}
              onChange={(e) => {
                const builder = e.target.value as typeof config.builder;
                if (builder === 'code') patchConfig({ builder, embodiment: 'code-world-v1', taskId: '' });
                else if (fixture) patchConfig({ builder });
                else patchConfig({ builder, embodiment: 'cartesian-gripper-v1', taskId: '' });
              }}
            >
              <option value="code">Code → MuJoCo</option>
              <option value="mujoco">Tabletop · MuJoCo</option>
              <option value="blender">Tabletop · Blender + MuJoCo</option>
            </select>
          </label>
        </div>
        <p>{s.connection?.message ?? 'Checking author connection…'}</p>
        <p>
          {!fixture
            ? 'The author writes Python and MuJoCo XML for the requested robot and scene.'
            : config.builder === 'blender'
              ? 'Generate geometry with the optional Blender worker and simulate in MuJoCo.'
              : 'Use a tabletop scene with versioned task requirements.'}
        </p>
        <button className="agent-text" disabled={blocked} onClick={s.refreshConnection}>
          <RefreshCw size={13} />
          Check connections
        </button>
        <label>
          Robot hint
          <RobotHint studio={s} />
        </label>
        {fixture ? (
          <>
            <label>
              Task requirements
              <select
                disabled={blocked}
                value={config.taskId}
                onChange={(e) => {
                  const task = s.tasks.find((t) => t.id === e.target.value);
                  patchConfig({ taskId: e.target.value, embodiment: task?.required_embodiment ?? config.embodiment });
                }}
              >
                <option value="">From scene</option>
                {s.tasks.map((task) => (
                  <option key={task.id} value={task.id}>
                    {task.name} · v{task.version}
                  </option>
                ))}
              </select>
            </label>
            {s.task && <p>{s.task.description}</p>}
            {s.task?.id && !s.task.required_embodiment && (
              <button className="agent-text" disabled={blocked} onClick={() => s.task && onEditTask(s.task)}>
                Edit as new version
              </button>
            )}
          </>
        ) : (
          <div className="agent-settings-actions">
            <button disabled={blocked} onClick={() => s.template(true, 'franka-freeform-v1')}>
              <Box size={14} />
              Zipper Bag + Pen
            </button>
            <button disabled={blocked} onClick={() => s.template(true, 'unitree-g1-humanoid-v1')}>
              <Box size={14} />
              G1 Humanoid
            </button>
            <button disabled={blocked} onClick={() => s.template(true, 'unitree-go2-quadruped-v1')}>
              <Box size={14} />
              Go2 Quadruped
            </button>
          </div>
        )}
        <details>
          <summary>
            Known measurements <span>{config.measurements.length}</span>
          </summary>
          <p>Give the agent a scale reference from your workspace.</p>
          {config.measurements.map((item, index) => (
            <div className="agent-measurement" key={index}>
              <input
                aria-label={'Measurement ' + (index + 1) + ' name'}
                value={item.label}
                disabled={blocked}
                onChange={(e) =>
                  patchConfig({
                    measurements: config.measurements.map((value, i) =>
                      i === index ? { ...value, label: e.target.value } : value,
                    ),
                  })
                }
              />
              <input
                aria-label={'Measurement ' + (index + 1) + ' value'}
                type="number"
                min="0.001"
                step="any"
                value={item.value}
                disabled={blocked}
                onChange={(e) =>
                  patchConfig({
                    measurements: config.measurements.map((value, i) =>
                      i === index ? { ...value, value: Number(e.target.value) } : value,
                    ),
                  })
                }
              />
              <select
                aria-label={'Measurement ' + (index + 1) + ' unit'}
                value={item.unit}
                disabled={blocked}
                onChange={(e) =>
                  patchConfig({
                    measurements: config.measurements.map((value, i) =>
                      i === index ? { ...value, unit: e.target.value } : value,
                    ),
                  })
                }
              >
                <option>cm</option>
                <option>mm</option>
                <option>m</option>
              </select>
              <button
                className="agent-icon"
                aria-label={'Remove measurement ' + (index + 1)}
                disabled={blocked}
                onClick={() => patchConfig({ measurements: config.measurements.filter((_, i) => i !== index) })}
              >
                <X size={12} />
              </button>
            </div>
          ))}
          <button
            className="agent-text"
            disabled={blocked || config.measurements.length >= 8}
            onClick={() =>
              patchConfig({
                measurements: [...config.measurements, { label: 'Conveyor width', value: 40, unit: 'cm' }],
              })
            }
          >
            <Plus size={13} />
            Add measurement
          </button>
        </details>
        <details>
          <summary>
            Mesh assets <span>{config.assetIds.length} attached</span>
          </summary>
          <p>Import a geometry-only OBJ up to 256 KiB, 400 vertices and 800 triangles.</p>
          <button className="agent-text" disabled={blocked} onClick={() => meshInput.current?.click()}>
            <FileUp size={13} />
            Import OBJ
          </button>
          {s.assets.map((asset) => (
            <label className="agent-check" key={asset.id}>
              <input
                type="checkbox"
                checked={config.assetIds.includes(asset.id)}
                disabled={blocked || (!config.assetIds.includes(asset.id) && config.assetIds.length >= 4)}
                onChange={(e) =>
                  patchConfig({
                    assetIds: e.target.checked
                      ? [...config.assetIds, asset.id]
                      : config.assetIds.filter((id) => id !== asset.id),
                  })
                }
              />
              <span>
                {asset.name}
                <small>
                  {asset.vertex_count} vertices · {asset.face_count} triangles
                </small>
              </span>
            </label>
          ))}
        </details>
        <details>
          <summary>Saved reference photos</summary>
          <div className="agent-photo-library">
            {s.references.map((photo) => (
              <button
                key={photo.id}
                disabled={blocked || config.imageIds.includes(photo.id) || config.imageIds.length >= 4}
                aria-label={'Attach ' + photo.name}
                onClick={() => patchConfig({ imageIds: [...config.imageIds, photo.id] })}
              >
                <img src={photo.url} alt={photo.name} />
                <span>{photo.name}</span>
              </button>
            ))}
          </div>
          <button className="agent-text" disabled={blocked} onClick={onCamera}>
            <Camera size={13} />
            Take a reference photo
          </button>
        </details>
        <p className="agent-muted">
          Photos are stored locally. Sending a request shares the attached photos through your selected author
          connection.
        </p>
        <button
          className="agent-text"
          disabled={blocked || !s.prompt.trim()}
          onClick={() =>
            s.perform('draft', async () => {
              await s.saveDraft();
              s.setNotice('Draft saved.');
            })
          }
        >
          <Upload size={13} />
          Save request as draft
        </button>
        <input
          type="file"
          ref={meshInput}
          accept=".obj"
          hidden
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) s.uploadMesh(file);
            e.target.value = '';
          }}
        />
      </div>
    </section>
  );
}
