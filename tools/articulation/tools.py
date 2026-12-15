"""articulation tool bundle - estimate how a hinged door moves, from what the robot sees and does.

Four ``@tool`` functions (Exp 2: open the LIBERO microwave):
  articulation.fit_hinge          - hinge (centre, axis, radius) from the points the hand moved through
  articulation.door_angle         - how far the door is open, from camera points of the door
  articulation.door_point         - a point on the door's inner side at a given door angle (push target)
  articulation.safe_descent_spot  - where the whole hand can come straight down behind the door
  articulation.find_door_face     - the closed door's points = the flat face just behind the handle

The maths lives in ``_impl.py``; this module is the typed boundary (gap types in and out).
CPU only, numpy only. Uses no simulator truth.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from gap_core.tools import tool
from gap_core.types import PointCloud, Vec3

UP_DEFAULT: Vec3 = {"x": 0.0, "y": 0.0, "z": 1.0}


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


class HingeResult(TypedDict):
    hinge_point: Vec3       # a point on the hinge line (circle centre)
    axis: Vec3              # hinge direction; opening = positive rotation about it
    radius: float           # hand path radius (m)
    residual: float         # RMS distance of the points from the circle (m); small = good fit
    arc_deg: float          # how many degrees the points cover


class DoorAngleResult(TypedDict):
    angle_deg: float        # 0..90; folds above 90 (stop pushing before 90)
    normal: Vec3            # door plane normal now (horizontal)
    inlier_fraction: float  # share of points on the fitted plane


class DoorPointResult(TypedDict):
    position: Vec3
    along_door: Vec3        # horizontal unit direction hinge -> handle (use as finger-closing direction)


class DescentSpotResult(TypedDict):
    found: bool             # False = no clear spot; position is then the nominal (unsafe) spot
    position: Vec3
    along_door: Vec3
    behind: float           # chosen distance behind the door (m)
    shift_out: float        # chosen shift past the handle, away from the hinge (m)
    nominal_hits: int       # obstacle points under the hand at the nominal spot (for logs)


class DoorFaceResult(TypedDict):
    door_points: PointCloud     # points of the flat face just behind the handle (may include a frame strip)
    normal: Vec3                # face normal, pointing towards the handle (outwards)
    handle_offset: float        # how far the handle sits in front of the face (m)
    point_count: int


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _arr(v: Vec3) -> np.ndarray:
    return np.array([v["x"], v["y"], v["z"]], dtype=np.float64)


def _vec3(a) -> Vec3:
    a = np.asarray(a, dtype=np.float64)
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _pts(pc: PointCloud) -> np.ndarray:
    p = pc.get("points") if isinstance(pc, dict) else pc
    return np.zeros((0, 3)) if p is None else np.asarray(p, dtype=np.float64).reshape(-1, 3)


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------


@tool(
    name="articulation.fit_hinge",
    summary="Fit a hinge (centre, axis, radius) to the points a grasped handle moved through.",
    tags=("perception", "articulation"),
)
def fit_hinge(hand_path: PointCloud, axis_hint: Vec3 | None = None) -> HingeResult:
    """Fit a circle to the hand's path while it pulls a door open.

    ``hand_path`` = fingertip positions recorded after each small pull step (>= 3, in order).
    ``axis_hint`` = expected hinge direction (world up for doors) - makes short arcs stable.
    Trust the result only after ~12 cm of hand travel and two fits in a row agree (< 2 cm).
    """
    from gap_skills.tools.articulation import _impl

    f = _impl.fit_hinge(_pts(hand_path), None if axis_hint is None else _arr(axis_hint))
    return {"hinge_point": _vec3(f["point"]), "axis": _vec3(f["axis"]), "radius": f["radius"],
            "residual": f["residual"], "arc_deg": f["arc_deg"]}


@tool(
    name="articulation.door_angle",
    summary="How far a door is open (deg), from camera points of the door now vs when closed.",
    tags=("perception", "articulation"),
)
def door_angle(reference_points: PointCloud, points: PointCloud, up: Vec3 = UP_DEFAULT) -> DoorAngleResult:
    """Compare the door's biggest flat surface (RANSAC plane) now vs in ``reference_points``.

    Both inputs are world-frame points of the door only (e.g. a "microwave door" mask back-projected
    with geometry.mask_to_world_points). Needs no hinge. Value folds above 90 deg.
    """
    from gap_skills.tools.articulation import _impl

    r = _impl.door_angle(_pts(reference_points), _pts(points), _arr(up))
    return {"angle_deg": r["angle_deg"], "normal": _vec3(r["normal"]), "inlier_fraction": r["inlier_fraction"]}


@tool(
    name="articulation.door_point",
    summary="Point on a door's inner side at the handle's radius, for a given door angle.",
    tags=("planning", "articulation"),
)
def door_point(hinge_point: Vec3, axis: Vec3, handle_closed: Vec3, angle_deg: float,
               inside: float = 0.045, up: Vec3 = UP_DEFAULT) -> DoorPointResult:
    """Where to put the fingertips to push the door: ``inside`` m behind the door's inner face,
    at the handle's radius, with the door at ``angle_deg``. Aim a few degrees ahead of the door
    (Exp 2: seen angle + 5) to keep pushing."""
    from gap_skills.tools.articulation import _impl

    p, along = _impl.door_point(_arr(hinge_point), _arr(axis), _arr(handle_closed), angle_deg, inside, _arr(up))
    return {"position": _vec3(p), "along_door": _vec3(along)}


@tool(
    name="articulation.safe_descent_spot",
    summary="Nearest spot behind an open door where the whole hand can come down without touching anything.",
    tags=("planning", "articulation"),
)
def safe_descent_spot(hinge_point: Vec3, axis: Vec3, handle_closed: Vec3, angle_deg: float,
                      obstacle_points: PointCloud, behind: float = 0.10,
                      half_along: float = 0.12, half_across: float = 0.05,
                      up: Vec3 = UP_DEFAULT) -> DescentSpotResult:
    """Checks the hand's footprint (box ``half_along`` x ``half_across`` m, margin included) against
    ``obstacle_points`` (camera points of the cabinet/microwave body + door) at the nominal spot and
    nearby spots; returns the clear one closest to the nominal spot."""
    from gap_skills.tools.articulation import _impl

    r = _impl.safe_descent_spot(_arr(hinge_point), _arr(axis), _arr(handle_closed), angle_deg,
                                _pts(obstacle_points), _arr(up), behind, half_along, half_across)
    return {"found": r["found"], "position": _vec3(r["position"]), "along_door": _vec3(r["along_door"]),
            "behind": float(r["behind"]), "shift_out": r["shift_out"], "nominal_hits": r["nominal_hits"]}


@tool(
    name="articulation.find_door_face",
    summary="Find a closed door's points inside the whole object's points: the flat face just behind the handle.",
    tags=("perception", "articulation"),
)
def find_door_face(object_points: PointCloud, handle_point: Vec3, object_obb: dict | None = None,
                   up: Vec3 = UP_DEFAULT, max_width: float = 0.40) -> DoorFaceResult:
    """``object_points`` = the WHOLE appliance (e.g. perceiving-object-parts' parent cloud),
    ``handle_point`` = handle box centre. Returns the vertical face 0.5-8 cm behind the handle with
    the most points, within ``max_width`` m of the handle. Saves a second ("door") perception step.
    Pass ``object_obb`` (the object's upright box, e.g. perceiving-object-parts' parent_obb): the door's
    normal is then taken from the box axes (Exp 2: right on 11/11 seeds; without it 8/11)."""
    from gap_skills.tools.articulation import _impl

    if object_obb is not None and object_obb.get("orientation") is not None:
        # preferred: the door is flush with the object's upright box -> no random sampling
        r = _impl.find_door_face_box(_pts(object_points), _arr(handle_point), _arr(up),
                                     _impl.box_yaw_deg(object_obb["orientation"]), max_width=max_width)
    else:
        r = _impl.find_door_face(_pts(object_points), _arr(handle_point), _arr(up), max_width=max_width)
    return {"door_points": {"points": r["points"].astype(np.float32)}, "normal": _vec3(r["normal"]),
            "handle_offset": r["handle_offset"], "point_count": int(len(r["points"]))}
