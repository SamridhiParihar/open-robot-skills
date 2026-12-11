---
name: presenting-held-object
description: Lifts an already-grasped object straight up by a set distance, holds it still there for a short pause so it can be seen, and confirms from the hand's own reported pose that the lift really happened, correcting once for a constant height offset. Use when a task asks to lift up, raise, hold up, show or present an object after grasping it and before carrying or placing it.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata: {category: motion, tags: [motion, held-object, lift, present, show, cpu, sim-only]}
gap:
  requires: {}
  allowed_tools:
    - robot.get_ee_pose
    - robot.go_to_pose_cartesian
    - sim.step
  produces_outputs:
    presented: bool
    evidence: string
  exit_conditions:
    presented: The hand rose by the requested distance (within tolerance) and stayed there through the hold.
    failed: The lift could not be executed, ended too far from the requested height, or drifted during the hold.
  canonical_scripts:
    - present_held_object: scripts/present_held_object.py
  examples:
    - title: Canonical subgraph (present, then route on its `route` output)
      path: examples/canonical_subgraph.json
  streaming: false
---

# presenting-held-object

Use once, right after a grasp step has closed on the object and before any
transport or placement step.

## How to wire it (copy `examples/canonical_subgraph.json`)

- ONE `type: script` node `present` running `present_held_object`.
- Two `noop` nodes named exactly `presented` and `failed`.
- Route on the script's `route` output with a conditional edge. Do NOT add a
  separate check/guard script and do NOT raise on `failed`:

```json
"conditional_edges": {
  "present": {"router_field": "route",
              "mapping": {"presented": "presented", "failed": "failed"}}
},
"exit": {"router_field": null, "success_values": ["presented"]},
"on_error": "failed"
```

- In the TOP-LEVEL graph, map BOTH exits of this step:
  `presented` -> the next step, `failed` -> `abort`.

## What the script does

1. Reads the hand (`robot.get_ee_pose`, which reports the WRIST) and converts it
   to the FINGERTIP point by stepping `hand_to_tcp_m` along the gripper's z axis.
2. Asks for a straight-line fingertip move `lift_by_m` higher, same x, y and
   orientation (`robot.go_to_pose_cartesian`, which takes FINGERTIP targets).
3. Reads the hand again, converts to fingertips, and checks it is within
   `tolerance_m` of the target (same frame on both sides, so no false 10 cm error).
4. Holds still for `hold_steps` simulator steps (`sim.step`), then checks the
   fingertips did not drift more than `tolerance_m`.
5. Returns `route` = `presented` or `failed`, plus `evidence` (one readable
   sentence with the numbers). It never raises on a verdict.

Parameters (all optional):

| Name | Default | Meaning |
|---|---|---|
| `lift_by_m` | 0.15 | how far to lift the fingertips, in metres |
| `tolerance_m` | 0.03 | how close the fingertips must end to the target |
| `hold_steps` | 20 | simulator steps to hold still (0 = no hold) |
| `hand_to_tcp_m` | 0.104 | wrist-to-fingertip distance along the gripper z axis (measured on LIBERO Franka) |

## Boundaries

- Does not grasp, carry or release. The object must already be held.
- It checks the hand, not the object: if the object slips out, the hand still
  reports `presented`. Pair it with a grasp check if that matters.
- `sim.step` exists only in simulation. Without it the hold is skipped and the
  evidence says so; the lift itself still works.
