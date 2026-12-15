---
name: opening-hinged-door
description: Opens a hinged door whose hinge is not known in advance (microwave, oven, cabinet, cupboard, fridge door) - grasps the handle, pulls while learning the hinge from the hand path, then pushes the door open from behind while the camera tracks the door angle. Use when a task asks to open any swinging door. Not for drawers or lids. Needs ONE perceiving-object-parts step before it - parent = the appliance, subpart = its door handle (prompt like "handle of the microwave door"), outputs in the target role (target_obb, target_parent_obb, target_parent_cloud). The skill finds the door face itself; do not add a separate door perception step.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata: {category: manipulation, tags: [manipulation, articulated, door, hinge, open, microwave, cabinet]}
gap:
  requires: {}
  allowed_tools:
    - robot.get_ee_pose
    - robot.get_gripper
    - robot.get_observation
    - robot.solve_ik
    - robot.go_to_pose
    - robot.go_to_pose_cartesian
    - robot.open_gripper
    - robot.close_gripper
    - sam3.segment_box
    - geometry.mask_to_world_points
    - articulation.fit_hinge
    - articulation.door_angle
    - articulation.door_point
    - articulation.safe_descent_spot
    - articulation.find_door_face
  required_inputs:
    target_obb: OrientedBoundingBox
    target_parent_obb: OrientedBoundingBox
    target_parent_cloud: PointCloud
  produces_outputs:
    opened: bool
    door_angle_deg: float
    hinge_point: Vec3
    hinge_axis: Vec3
    evidence: string
  exit_conditions:
    opened: The camera sees the door open at least success_deg (default 75 deg).
    failed: Grasp, pull or push did not work, or the door ended below success_deg. evidence says which phase.
  canonical_scripts:
    - open_hinged_door: scripts/open_hinged_door.py
  examples:
    - title: Perceive handle + door, then open
      path: examples/canonical_subgraph.json
  streaming: false
---

# opening-hinged-door

Opens a swinging door when the hinge is **unknown**: the robot learns it while
opening. One `type: script` node running `open_hinged_door`; route its `route`
output to `opened` / `failed` (see "How to wire it").

## Needs (from perception, BEFORE the door is touched)

ONE `perceiving-object-parts` subgraph: parent_prompt = the appliance
("microwave"), subpart_prompt = its door handle ("handle of the microwave
door"), outputs in the `target` role (`target_obb`, `target_mask`,
`target_cloud`, `target_parent_obb`, `target_parent_cloud`).

Subgraph inputs → script inputs: `target_obb` → `handle_obb` (handle box),
`target_parent_obb` → `body_obb` (the whole appliance's upright box — gives the
door's direction), `target_parent_cloud` → `body_cloud` (the whole appliance). The door itself is
found by the script (`articulation.find_door_face`: the flat face just behind
the handle) — no separate door perception step (GaP's planner names perception
outputs only `target_*` / `container_*`, so a 2nd step was unreliable in Exp 2,
and the face was also more accurate: 2° vs 9° off).

## What the script does

1. **Grasp** the handle: pull direction = the closed door's face normal, towards
   the robot; both hand rolls are tried with `robot.solve_ik`, the one with the
   most room to the joint limits wins.
2. **Pull + learn the hinge**: 2 cm steps; after each one
   `articulation.fit_hinge` on the fingertip path. Locks the hinge after
   ≥ 12 cm of travel and two agreeing fits, then follows the arc. A failed move
   ends the pull (arm reach) — no retries.
3. **Hand-over**: let go, lift above the object, twist to point down, close the
   fingers, look at the door, pick a spot
   where the **whole hand** clears the object (`articulation.safe_descent_spot`),
   come down, look again, touch the door from behind.
4. **Push**: look, aim at seen angle + 5° (`articulation.door_point`), repeat;
   stops at 85° (a plane angle folds at 90°). Lifts away and looks once more;
   `opened` only if that fresh reading is ≥ `success_deg`.

**Looking at the door** (cheap, ~1 s): turn the closed door's points about the
learned hinge to the current estimate → project into the camera → box →
`sam3.segment_box` → `geometry.mask_to_world_points` → keep only points where
the door can be → `articulation.door_angle`. A reading counts only if ≥ 30% of
its points lie on one flat surface and it doesn't jump > 30°. Never box the
last segmented points: junk gets in and the box snowballs (Exp 2).

Returns `route` = `opened` / `failed`, `door_angle_deg`, the fitted hinge and
`evidence` (one line per phase). It never raises on a verdict.

## How to wire it

One script node, `START → open_door → END`, no end nodes. Let the subgraph read
the script's `route` field directly — `router_field` must be exactly `"route"`
(NOT `"<node>.route"`: the executor reads a plain key and crashes on a dotted
name): `exit: {"router_field": "route",
"success_values": ["opened"]}` and `on_error: "failed"` (a `failed` route equals
the on_error symbol, which is a legal exit; do NOT add an `opened` or `failed`
node — rules S9/S10/S11). Bind the inputs with `$ref` to the subgraph inputs:
`handle_obb ← in.target_obb`, `body_obb ← in.target_parent_obb`,
`body_cloud ← in.target_parent_cloud` — only these three; the script has no door
input (it finds the door face itself). Never feed the whole appliance's box as
`handle_obb` (the hand would grasp the middle of the appliance). Keep every
parameter at its default (they are tuned in Exp 2; e.g. a smaller
`lift_clearance_m` brings the hand down onto the appliance).
Give both exits a top-level edge: `opened` → next step, `failed` → abort. See
`examples/canonical_subgraph.json`.

## Parameters (all optional)

| Name | Default | Meaning |
|---|---|---|
| `success_deg` | 75 | door angle that counts as open |
| `stop_deg` | 85 | stop pushing here (must stay below 90) |
| `hand_to_tcp_m` | 0.104 | wrist → fingertip distance (Exp 1) |
| `pull_step_m` | 0.02 | pull step length |
| `lock_after_m` | 0.12 | hand travel before the hinge can lock |
| `push_lead_deg` | 5 | aim this far ahead of the seen door angle |

## Boundaries

- Vertical hinges only (doors). Not drawers, not lids.
- Tested on the LIBERO-90 microwave (Exp 2, 10/10 layouts in the standalone
  test). Hand frame assumes a Franka Panda (approach = hand z, fingers = hand y).
- The fitted hinge is the fingertip circle (~3 cm off the real hinge). Fine for
  pushing; don't use it as the exact hinge elsewhere.
- Perception quality decides everything: if the handle or door is not found,
  route the perception subgraph's `not_found` to abort before this skill.
