"""articulation tool bundle - the plain maths (numpy only).

Moved from the Exp 2 sim test (exp02_scripts/b1_pull_test.py + hinge_fit.py), where it opened the
LIBERO microwave on 10/10 layouts. Everything here uses only what a robot can know: points the hand
moved through and camera points. No simulator truth.

Words used below:
  hinge axis  - the line the door turns around. `axis` is oriented so that OPENING is a positive
                (right-hand) rotation about it.
  up          - world up direction (door hinges are vertical, so the axis is ~parallel to up).
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- small helpers
def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def flat(v, up):
    """remove the `up` part of a vector (or of each row of an (N, 3) array)."""
    v = np.asarray(v, dtype=np.float64)
    return v - np.outer(v @ up, up) if v.ndim == 2 else v - (v @ up) * up


def rotate_about(p, centre, axis, angle):
    """rotate point p about the line (centre, axis) by `angle` rad, right-hand rule."""
    k = unit(axis)
    v = np.asarray(p, dtype=np.float64) - centre
    return centre + v * np.cos(angle) + np.cross(k, v) * np.sin(angle) + k * (k @ v) * (1 - np.cos(angle))


def signed_angle(a, b, axis):
    """angle (rad) from a to b, measured about `axis`."""
    return float(np.arctan2(np.cross(a, b) @ axis, a @ b))


# ---------------------------------------------------------------- 1. hinge from the hand's path
def _circle_2d(uv):
    """least-squares circle through 2D points (Kasa fit)."""
    A = np.c_[uv, np.ones(len(uv))]
    (a, b, c), *_ = np.linalg.lstsq(A, -(uv ** 2).sum(1), rcond=None)
    centre = np.array([-a / 2, -b / 2])
    return centre, float(np.sqrt(max(centre @ centre - c, 0.0)))


def fit_hinge(points, axis_hint=None):
    """fit the hinge (circle centre + axis) to the points the grasped handle moved through.

    With a short arc the plane of motion is hard to see, so pass `axis_hint` (e.g. world up for a door).
    Exp 2 lesson: trust the fit only after >= ~12 cm of hand travel AND two fits in a row agree
    (a fit over ~20 deg can fit a WRONG circle perfectly). The skill does that check.
    Note: the fitted circle is the path of the FINGERTIPS (~3 cm inside the handle on the LIBERO
    microwave), so `point` is ~3 cm off the true hinge. That is fine for pushing along the same circle.
    """
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(P) < 3:
        raise ValueError(f"fit_hinge needs at least 3 points, got {len(P)}")
    mean = P.mean(0)
    axis = unit(axis_hint) if axis_hint is not None else np.linalg.svd(P - mean, full_matrices=False)[2][2]
    e1 = unit(np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0]))
    e2 = np.cross(axis, e1)
    uv = np.c_[(P - mean) @ e1, (P - mean) @ e2]
    c2, radius = _circle_2d(uv)
    centre = mean + c2[0] * e1 + c2[1] * e2
    v0, v1 = P[0] - centre, P[-1] - centre
    if np.cross(v0, v1) @ axis < 0:          # orient: observed motion (= opening) is positive
        axis = -axis
    resid = np.linalg.norm(uv - c2, axis=1) - radius
    arc = np.degrees(np.arctan2(np.cross(v0, v1) @ axis, v0 @ v1 - (v0 @ axis) * (v1 @ axis)))
    return dict(point=centre, axis=axis, radius=radius,
                residual=float(np.sqrt((resid ** 2).mean())), arc_deg=float(abs(arc)))


# ---------------------------------------------------------------- 2. door angle from camera points
def door_normal(points, up, iters=200, tol=0.004, max_points=3000, seed=0):
    """normal (horizontal, unit) of the door's biggest FLAT surface.

    RANSAC plane on <= max_points of the door's points; the normal must be ~horizontal (the door is
    vertical); refit on the inliers. Exp 2 (run 13 data): max error 0.6 deg. A plain fit over all
    points was 10 deg off, because the handle's points are smeared along the camera rays.
    """
    rng = np.random.default_rng(seed)
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(P) < 50:
        raise ValueError(f"door_normal needs at least 50 points, got {len(P)}")
    P = P[rng.choice(len(P), min(len(P), max_points), replace=False)]
    best = None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n @ up) > 0.3:
            continue
        inl = np.abs((P - a) @ n) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None:
        raise ValueError("door_normal: no vertical plane found in the points")
    Q = P[best]
    n = unit(flat(np.linalg.svd(Q - Q.mean(0), full_matrices=False)[2][2], up))
    return n, float(best.mean())


def door_angle(reference_points, points, up):
    """how far the door has turned (deg, 0..90) from its reference (closed) pose, from camera points.

    A plane has no front/back, so above 90 deg the value folds back (93 reads as 87): stop pushing
    before 90 (Exp 2 uses 85).
    """
    up = unit(up)
    n0, _ = door_normal(reference_points, up)
    n, frac = door_normal(points, up)
    a = np.degrees(signed_angle(n0, n, up))
    if abs(a) > 90:
        a -= np.sign(a) * 180
    return dict(angle_deg=float(abs(a)), normal=n, inlier_fraction=frac)


# ---------------------------------------------------------------- 3. where to touch / come down
def door_point(hinge_point, axis, handle_closed, angle_deg, inside, up):
    """point `inside` m on the door's INNER side, at the handle's radius, when the door is at angle_deg.

    Returns (point, along_door) - along_door = horizontal unit direction hinge -> handle.
    """
    up = unit(up)
    h = rotate_about(handle_closed, hinge_point, axis, np.radians(angle_deg))
    along = unit(flat(h - hinge_point, up))
    t = unit(np.cross(axis, along))          # opening direction at the handle
    return h - inside * t, along


def hand_hits(p, along, obstacle_points, half_along, half_across, up):
    """number of obstacle points under the hand's footprint at fingertip point p (from p's height up).

    Hand footprint seen from above: a box `half_along` x `half_across` around p (margin included),
    long side along the finger-closing direction `along`.
    """
    up = unit(up)
    across = unit(np.cross(up, along))
    d = np.asarray(obstacle_points, dtype=np.float64).reshape(-1, 3) - p
    inside = (np.abs(d @ along) < half_along) & (np.abs(d @ across) < half_across) & (d @ up > -0.01)
    return int(inside.sum())


def safe_descent_spot(hinge_point, axis, handle_closed, angle_deg, obstacle_points, up,
                      behind=0.10, half_along=0.12, half_across=0.05):
    """nearest spot behind the open door where the WHOLE hand can come straight down.

    Exp 2 run 14 lesson (user review): only the hand's centre was planned, so one end of the ~20 cm
    hand landed on the microwave's top corner. Now every candidate is checked against the camera's
    obstacle points (microwave body + door); tries a bit further behind the door or further out past
    its free edge; picks the clear one closest to the nominal spot.
    """
    best = None
    for b in (behind, behind - 0.02, behind + 0.02, behind - 0.04, behind + 0.04):
        for shift in np.arange(0.0, 0.13, 0.02):
            p0, along = door_point(hinge_point, axis, handle_closed, angle_deg, b, up)
            p = p0 + shift * along
            if hand_hits(p, along, obstacle_points, half_along, half_across, up) == 0:
                cost = abs(b - behind) + shift
                if best is None or cost < best[0]:
                    best = (cost, p, along, b, float(shift))
    p0, along0 = door_point(hinge_point, axis, handle_closed, angle_deg, behind, up)
    nominal_hits = hand_hits(p0, along0, obstacle_points, half_along, half_across, up)
    if best is None:
        return dict(found=False, position=p0, along_door=along0, behind=behind, shift_out=0.0,
                    nominal_hits=nominal_hits)
    return dict(found=True, position=best[1], along_door=best[2], behind=best[3], shift_out=best[4],
                nominal_hits=nominal_hits)


# ---------------------------------------------------------------- 4. the door = flat face just behind the handle
def find_door_face(points, handle, up, max_width=0.40, tol=0.01, iters=400, max_points=4000, seed=0):
    """find a closed door's points inside the WHOLE object's points (e.g. a perceiving-object-parts
    parent cloud): the vertical plane with the handle 0.5-8 cm in front of it that holds the most points,
    kept within max_width (horizontal) of the handle. Normal points from the face towards the handle.

    Exp 2: GaP's planner only names perception outputs target_* / container_*, so asking for a second
    'door' perception step was unreliable; one handle step + this is enough. The face can include a
    frame strip or a few stray points - the skill trims it to hinge..handle once the hinge is known.
    """
    up = unit(up)
    rng = np.random.default_rng(seed)
    allP = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    h = np.asarray(handle, dtype=np.float64)
    near = np.linalg.norm(flat(allP - h, up), axis=1) < max_width
    allP = allP[near]
    if len(allP) < 50:
        raise ValueError(f"find_door_face: only {len(allP)} object points within {max_width} m of the handle")
    P = allP[rng.choice(len(allP), min(len(allP), max_points), replace=False)]
    best = None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if abs(n @ up) > 0.1:
            continue
        d = float((h - a) @ n)
        if d < 0:
            n, d = -n, -d
        if not 0.005 < d < 0.08:
            continue
        cnt = int((np.abs((P - a) @ n) < tol).sum())
        if best is None or cnt > best[0]:
            best = (cnt, a, n)
    if best is None:
        raise ValueError("find_door_face: no vertical face found 0.5-8 cm behind the handle")
    _, a, n = best
    face = allP[np.abs((allP - a) @ n) < tol]
    n = unit(flat(np.linalg.svd(face - face.mean(0), full_matrices=False)[2][2], up))
    if (h - face.mean(0)) @ n < 0:
        n = -n
    return dict(points=face, normal=n, handle_offset=float((h - face.mean(0)) @ n))


def find_door_face_box(points, handle, up, box_yaw_deg, max_width=0.40, tol=0.01,
                       min_offset=0.012, max_offset=0.08, bin_m=0.004):
    """door face when the object's upright box is known: the door is flush with the box, so its normal is
    one of the box's horizontal axes. For each axis (and sign with the handle in front) count points by
    distance behind the handle; the axis + distance with the most points wins. No random sampling.
    Exp 2 (11 seeds): normal 89.0-90.0 deg on every seed (box front 89.1), handle 2.3 cm in front;
    the RANSAC version picked a 30-deg-off plane on 2/11 seeds (grasp failed) and 8 deg off on 1."""
    up = unit(up)
    allP = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    h = np.asarray(handle, dtype=np.float64)
    A = allP[np.linalg.norm(flat(allP - h, up), axis=1) < max_width]
    t = np.radians(box_yaw_deg)
    ax = np.array([np.cos(t), np.sin(t), 0.0])
    best = None
    for n0 in (ax, unit(np.cross(up, ax))):
        for n in (n0, -n0):
            d = (h - A) @ n
            m = (d > min_offset) & (d < max_offset)
            if m.sum() < 50:
                continue
            hist, edges = np.histogram(d[m], bins=np.arange(min_offset, max_offset + bin_m, bin_m))
            k = int(np.argmax(hist))
            d0 = 0.5 * (edges[k] + edges[k + 1])
            sel = np.abs(d - d0) < tol
            if best is None or sel.sum() > best[0]:
                best = (int(sel.sum()), n, float(np.median(d[sel])), sel)
    if best is None:
        raise ValueError("find_door_face_box: no box-aligned face 1.2-8 cm behind the handle")
    _, n, d0, sel = best
    return dict(points=A[sel], normal=n, handle_offset=d0)


def box_yaw_deg(orientation):
    """yaw (deg) of an upright box from its wxyz quaternion dict."""
    return float(np.degrees(2.0 * np.arctan2(float(orientation["z"]), float(orientation["w"]))))
