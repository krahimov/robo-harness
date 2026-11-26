# Universal `robot-harness-v2` Policy & ICL Bridge

This directory contains a minimal reference server implementing the
`robot-harness-v2` adapter protocol. Use it to wrap:

- **Policy-driven VLAs & visuomotor models:** LeRobot (`ACT`, `Diffusion Policy`,
  `SmolVLA`), OpenPI (`pi0` / `pi0.5`), NVIDIA GR00T, OpenVLA-OFT
- **Fixed-weight In-Context Learning (ICL) models:** custom multi-demo visual
  or sensorimotor foundation models as they become available

## Run the reference bridge locally

```sh
cd backend && uv run python ../integrations/policy_v2/bridge_example.py --port 8792
```

Then start Robot Harness Studio pointed at the bridge:

```sh
STUDIO_POLICY_V2_ENDPOINT=http://127.0.0.1:8792 python3 scripts/dev.py
```

Set `STUDIO_POLICY_V2_TOKEN` (and `BRIDGE_AUTH_TOKEN` on the bridge) if you want
Bearer token authentication. Credentials stay strictly on the backend server.

## Adapting for your own model

1. Update `/capabilities` to honestly report:
   - `paradigm`: `"zero-shot"`, `"in-context"`, `"fine-tuned"`, or `"hybrid"`
   - `fixed_weights`: `true` for zero-shot / fixed-weight ICL, `false` if trained/fine-tuned on task data
   - `cameras`: `["overview", "wrist"]` (or `[]` for state-only models)
   - `action_space`: `"eef_abs"` or `"eef_delta"`
   - `action_chunk_size` & `execute_steps`: receding-horizon chunk dimensions
2. In `/sessions`, encode the compiled `demonstrations` (already budgeted via
   either `uniform` or `contact_aware` sampling) and `instructions`.
3. In `/sessions/{id}/act`, run your policy and return `{"actions": [...], "done": false}`.
