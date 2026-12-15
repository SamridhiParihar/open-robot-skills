---
name: articulation
description: Hinged-door maths from what the robot sees and does — fit the hinge from the path of a
  grasped handle, measure how far the door is open from camera points, pick a push point on the
  door's inner side, and pick a safe spot to bring the hand down behind an open door. Use when a
  workflow opens a hinged door, lid or cabinet whose hinge is not known in advance.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata: {category: perception, tags: [perception, planning, articulation]}
gap:
  requires: {}
  serving:
    command: ["python", "-m", "gap_core.rpc.server", "--bundle", "articulation"]
    protocol: stdio-msgpack
  tools:
    - articulation.fit_hinge: Fit a hinge (centre, axis, radius) to the points a grasped handle moved through.
    - articulation.door_angle: How far a door is open (deg), from camera points of the door now vs when closed.
    - articulation.door_point: Point on a door's inner side at the handle's radius, for a given door angle.
    - articulation.safe_descent_spot: Nearest spot behind an open door where the whole hand can come down without touching anything.
    - articulation.find_door_face: Find a closed door's points inside the whole object's points - the flat face just behind the handle.
---

# articulation

Small CPU-only maths for opening hinged doors when the hinge is **not known**.
The robot learns it while opening: pull the handle a little, record where the
fingertips went, fit a circle. Built in Exp 2 (LIBERO-90 "open the microwave":
10/10 layouts). No model weights, no GPU, numpy only, no simulator truth.

## When to use

- **`fit_hinge`** — after each small pull step, pass the fingertip positions so
  far (`hand_path`, in order) and `axis_hint` = world up for doors. Trust the
  fit only after ~12 cm of hand travel **and** two fits in a row agree (hinge
  moved < 2 cm). A fit over ~20° can fit a wrong circle perfectly.
- **`door_angle`** — door-only camera points now vs when closed (e.g. a
  "door" mask through `geometry.mask_to_world_points`). Uses the door's biggest
  flat surface, so smeared edge points (handles) don't bias it. ≤ 1° error in
  Exp 2. Folds above 90° — stop pushing at ~85°.
- **`door_point`** — where to put the fingertips to push: `inside` m behind the
  door at the handle's radius. Aim ahead of the door (seen angle + 5°).
- **`safe_descent_spot`** — before bringing the hand down behind the door, pass
  camera points of the cabinet/microwave body + door as `obstacle_points`. It
  checks the whole hand footprint (≈ 24 × 10 cm with margin), not just its
  centre, and returns the nearest clear spot.

- **`find_door_face`** — the door without a separate "door" perception step:
  the vertical face 0.5–8 cm behind the handle with the most points, inside the
  whole object's cloud (e.g. a perceiving-object-parts parent cloud). Pass
  `object_obb` (the object's upright box): the door's direction then comes from
  the box axes — right on 11/11 Exp 2 seeds (without it 8/11).

## Known limits

- The fitted circle is the **fingertip** path (≈ 3 cm inside the handle on the
  LIBERO microwave), so `hinge_point` is ≈ 3 cm off the real hinge. Fine for
  pushing along the same circle; don't use it as the exact hinge.
- Only vertical hinges were tested (doors). Lids (horizontal hinge) are untested.
