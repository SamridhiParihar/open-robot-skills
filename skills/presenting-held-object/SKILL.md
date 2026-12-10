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
  streaming: false
---

# presenting-held-object

Use once, right after a grasp step has closed on the object and before any
transport or placement step. Add one `type: script` node running
`present_held_object`, then route its `route` output to the two exits.

What the script does:

1. Reads where the hand is now (`robot.get_ee_pose`).
2. Asks for a straight-line move to the same x, y and orientation, `lift_by_m`
   higher (`robot.go_to_pose_cartesian`).
3. Reads the hand again. If it ended more than `tolerance_m` away from the
   target, it assumes a constant offset between the commanded and the reported
   frame and retries ONCE with the target shifted by that error.
4. Holds still for `hold_steps` simulator steps (`sim.step`) so the object is
   visible, then checks the hand did not drift more than `tolerance_m`.
5. Returns `route` = `presented` or `failed`, plus `evidence` (one readable
   sentence with the numbers). It never raises on a verdict.

Parameters (all optional):

| Name | Default | Meaning |
|---|---|---|
| `lift_by_m` | 0.15 | how far to lift, in metres |
| `tolerance_m` | 0.03 | how close the hand must end to the target |
| `hold_steps` | 20 | simulator steps to hold still (0 = no hold) |
| `correct_once` | true | retry once with the measured offset |

## Boundaries

- Does not grasp, carry or release. The object must already be held.
- It checks the hand, not the object: if the object slips out, the hand still
  reports `presented`. Pair it with a grasp check if that matters.
- `sim.step` exists only in simulation. Without it the hold is skipped and the
  evidence says so; the lift itself still works.
