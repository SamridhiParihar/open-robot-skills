"""Open a hinged door (microwave, cabinet) whose hinge is NOT known in advance.

Moved from the Exp 2 sim test (exp02_scripts/b1_pull_test.py: 10/10 LIBERO microwave layouts).
Everything comes from perception + the robot's own readings; no simulator truth.

Four phases in one script (one script = one trace write; the phases share many values):
  1. GRASP     - handle box centre from perception; pull direction = closed door's face normal,
                 pointing towards the hand. Try both hand rolls with robot.solve_ik, keep the one
                 with the most room to the joint limits (Exp 2 run 5: the other roll got stuck).
  2. PULL      - 2 cm "follow" steps, record the fingertips, articulation.fit_hinge after each step.
                 Lock the hinge after >= 12 cm of travel AND two fits in a row agree (Exp 2 run 2:
                 a short arc can fit a wrong circle perfectly). Then follow the arc. A failed move =
                 end of the pull (arm reach) - never retry (Exp 2 run 7: retries pulled the door back).
  3. HAND-OVER - let go, lift high, twist the hand to point down up there, close the fingers, LOOK
                 at the door, articulation.safe_descent_spot (whole hand clear of body + door;
                 Exp 2 run 14), come down, look again and correct, slide to touch the door.
  4. PUSH      - closed loop: look, aim at (seen angle + 5 deg) with articulation.door_point, repeat;
                 stop at seen >= stop_deg (a plane angle folds at 90).

Looking at the door again is cheap: turn the CLOSED door's points (from perception) about the learned
hinge to the current estimate (and a bit further), project them into the camera image, box them,
sam3.segment_box inside that box, geometry.mask_to_world_points, keep only points where the door can
be (gate), articulation.door_angle against the closed door. A reading is used only if enough points
lie on one flat surface (inlier share >= 0.3) and it doesn't jump > 30 deg; "opened" needs a fresh,
gated final reading. (Exp 2 try 2: boxing the LAST segmented points snowballed into junk.)

Frames: robot.go_to_pose_cartesian / go_to_pose / solve_ik take FINGERTIP (TCP) targets;
robot.get_ee_pose reports the WRIST, hand_to_tcp_m behind the fingertips along the hand's z axis
(Exp 1). The hand approaches along its local z and closes its fingers along its local y.
Returns a route (opened / failed) + evidence; never raises on a verdict.
"""

from __future__ import annotations

import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

UP = np.array([0.0, 0.0, 1.0])
A_LOC = np.array([0.0, 0.0, 1.0])       # hand approach axis (hand frame)
C_LOC = np.array([0.0, 1.0, 0.0])       # finger closing axis (hand frame)
# Franka Panda joint limits (rad) - used only to pick the hand roll with the most room
_PANDA_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
_PANDA_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


class Output(TypedDict):
    route: str                 # "opened" | "failed"
    opened: bool
    door_angle_deg: float      # last door angle seen by the camera (deg)
    hinge_point: dict          # Vec3 - fitted hinge (fingertip circle centre, ~3 cm off the real hinge)
    hinge_axis: dict           # Vec3 - opening = positive rotation about it
    evidence: str


# ---------------------------------------------------------------- small maths
def _v(d) -> np.ndarray:
    return np.array([float(d["x"]), float(d["y"]), float(d["z"])])


def _d(a) -> dict:
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def _pts(pc) -> np.ndarray:
    p = pc.get("points") if isinstance(pc, dict) else pc
    return np.zeros((0, 3)) if p is None else np.asarray(p, dtype=np.float64).reshape(-1, 3)


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def _flat(v):
    return v - (v @ UP) * UP


def _flat_rows(V):
    return V - np.outer(V @ UP, UP)


def _quat_to_R(q) -> np.ndarray:
    """wxyz quaternion (a {w,x,y,z} dict from the robot, or a 4-array) -> rotation matrix."""
    w, x, y, z = (float(q[k]) for k in "wxyz") if isinstance(q, dict) else (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _R_to_quat(R) -> np.ndarray:
    t = np.trace(R)
    if t > 0:
        s = 2 * math.sqrt(t + 1)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def _slerp(q0, q1, t):
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    a = math.acos(d)
    return (math.sin((1 - t) * a) * q0 + math.sin(t * a) * q1) / math.sin(a)


def _rot(axis, angle) -> np.ndarray:
    k = _unit(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def _rotate_about(p, centre, axis, angle):
    return centre + _rot(axis, angle) @ (p - centre)


def _hand_R(approach, closing) -> np.ndarray:
    """hand rotation whose approach / closing axes point along the given world directions."""
    a = _unit(approach)
    c = _unit(closing - (closing @ a) * a)
    W = np.c_[a, c, np.cross(a, c)]
    L = np.c_[A_LOC, C_LOC, np.cross(A_LOC, C_LOC)]
    return W @ L.T


# ---------------------------------------------------------------- the script
def run(
    ctx: NodeContext,
    handle_obb: dict,
    body_cloud: dict,
    body_obb: dict | None = None,
    success_deg: float = 75.0,
    stop_deg: float = 85.0,
    hand_to_tcp_m: float = 0.104,
    pull_step_m: float = 0.02,
    lock_after_m: float = 0.12,
    fit_agree_m: float = 0.02,
    arc_step_deg: float = 6.0,
    wrist_follow: float = 0.5,
    lift_clearance_m: float = 0.15,
    push_lead_deg: float = 5.0,
) -> Output:
    log: list[str] = []
    state: dict[str, Any] = {"angle": 0.0, "hinge": None}

    def result(route: str, why: str) -> Output:
        h = state["hinge"]
        return {
            "route": route, "opened": route == "opened", "door_angle_deg": float(state["angle"]),
            "hinge_point": _d(h["p"]) if h else _d([0, 0, 0]),
            "hinge_axis": _d(h["k"]) if h else _d(UP),
            "evidence": why + " | " + "; ".join(log),
        }

    # -------- robot helpers
    def tcp_now():
        pose = ctx.tool("robot.get_ee_pose")["pose"]
        R = _quat_to_R(pose["rotation"])
        return _v(pose["position"]) + hand_to_tcp_m * (R @ A_LOC), R

    def move(p, R, linear=True) -> bool:
        q = _R_to_quat(R)
        pose = {"position": _d(p), "rotation": {"w": q[0], "x": q[1], "y": q[2], "z": q[3]}}
        try:
            ctx.tool("robot.go_to_pose_cartesian" if linear else "robot.go_to_pose", pose=pose)
            return True
        except Exception:  # noqa: BLE001 - a failed move is a verdict, not a crash
            return False

    def gripper() -> float:
        return float(ctx.tool("robot.get_gripper")["position"])

    # -------- camera helpers
    body = _pts(body_cloud)
    door0 = np.zeros((0, 3))
    if len(body) >= 50:
        # no separate door perception: the door = the flat face just behind the handle (Exp 2: GaP's
        # planner names perception outputs only target_*/container_*, a 2nd "door" step was unreliable)
        try:
            face = ctx.tool("articulation.find_door_face", object_points={"points": body},
                            handle_point=handle_obb["center"], object_obb=body_obb)
            door0 = _pts(face["door_points"])
            log.append(f"door face found behind the handle ({len(door0)} pts)")
        except Exception as exc:  # noqa: BLE001
            return result("failed", f"no door face behind the handle in the object's points ({exc})")
    if len(door0) < 150 or len(body) < 50:
        return result("failed", f"too few door/body points from perception ({len(door0)} / {len(body)})")
    state["est"] = 0.0                                  # current door-angle estimate (deg)

    def door_model(theta_deg: float) -> np.ndarray:
        """the CLOSED door's points (from perception) turned about the learned hinge = where the door
        should be now. Exp 2 try 2 lesson: building the next box from the last segmented points let
        table/robot pixels in -> the box snowballed to the whole image -> junk angle (81.6 vs ~65)."""
        h = state["hinge"]
        return (door0 - h["p"]) @ _rot(h["k"], math.radians(theta_deg)).T + h["p"]

    def gate(P, lo_deg, hi_deg):
        """keep only points where the door can be: near the hinge, at door height, in the angle window."""
        h = state["hinge"]
        c_, k_ = h["p"], h["k"]
        ref = _unit(_flat(door0.mean(0) - c_))
        v = P - c_
        v = v - np.outer(v @ UP, UP)
        r = np.linalg.norm(v, axis=1)
        r_max = float(np.linalg.norm(_flat_rows(door0 - c_), axis=1).max()) + 0.03
        ang = np.degrees(np.arctan2(np.cross(ref, v) @ k_, v @ ref))
        z_lo, z_hi = door0[:, 2].min() - 0.03, door0[:, 2].max() + 0.03
        keep = (r > 0.03) & (r < r_max) & (P[:, 2] > z_lo) & (P[:, 2] < z_hi) & (ang > lo_deg) & (ang < hi_deg)
        return P[keep]

    def look(extra_deg: float = 15.0):
        """door angle now, or None. Box = the door model at the estimate and estimate + extra_deg,
        projected into each camera; sam3 inside the box; back to 3D; gate; plane fit; sanity checks.
        Only a reading that passes every check updates the estimate."""
        est = state["est"]
        model = np.vstack([door_model(est), door_model(est + extra_deg)])
        best = None
        for cam in ctx.tool("robot.get_observation")["cameras"]:
            name = str(cam.get("name", "")).lower()
            if "wrist" in name or "hand" in name:
                continue
            cp = cam["pose"]
            Rc, tc = _quat_to_R(cp["rotation"]), _v(cp["position"])
            pc = (model - tc) @ Rc                      # world -> camera
            pc = pc[pc[:, 2] > 0.05]
            if len(pc) < 20:
                continue
            K = np.asarray(cam["intrinsics"])
            u = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]
            vv = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
            H, W = np.asarray(cam["depth"]).shape[:2]
            box = {"x1": float(max(0, u.min() - 15)), "y1": float(max(0, vv.min() - 15)),
                   "x2": float(min(W - 1, u.max() + 15)), "y2": float(min(H - 1, vv.max() + 15))}
            if box["x2"] - box["x1"] < 5 or box["y2"] - box["y1"] < 5:
                continue
            try:
                seg = ctx.tool("sam3.segment_box", image=cam["rgb"], box=box)
                if not seg["masks"]:
                    continue
                P = _pts(ctx.tool("geometry.mask_to_world_points", mask=seg["masks"][0],
                                  depth=cam["depth"], intrinsics=cam["intrinsics"],
                                  camera_pose=cp)["points"])
            except Exception:  # noqa: BLE001
                continue
            P = gate(P, est - 20.0, est + extra_deg + 20.0)
            if len(P) >= 150 and (best is None or len(P) > len(best)):
                best = P
        if best is None:
            return None
        try:
            r = ctx.tool("articulation.door_angle", reference_points={"points": door0}, points={"points": best})
        except Exception:  # noqa: BLE001
            return None
        a, frac = float(r["angle_deg"]), float(r["inlier_fraction"])
        if frac < 0.3 or abs(a - est) > 30.0 + extra_deg:
            return None
        state["est"] = state["angle"] = a
        return a

    # ================================================================ 1. GRASP
    try:
        n0 = _v(ctx.tool("articulation.door_angle", reference_points={"points": door0},
                         points={"points": door0})["normal"])
    except Exception as exc:  # noqa: BLE001
        return result("failed", f"GRASP: could not fit the closed door's face ({exc})")
    h = _v(handle_obb["center"])
    tcp0, _ = tcp_now()
    out = _unit(_flat(n0))
    if out @ (tcp0 - h) < 0:                            # pull towards the robot's side
        out = -out
    approach = -out
    closing = np.cross(approach, UP)                    # fingers horizontal, across a vertical bar
    best = None
    for roll in (+1, -1):
        Rc = _hand_R(approach, roll * closing)
        q = _R_to_quat(Rc)
        try:
            qj = ctx.tool("robot.solve_ik", pose={"position": _d(h + 0.12 * out),
                          "rotation": {"w": q[0], "x": q[1], "y": q[2], "z": q[3]}})["joint_config"]["positions"]
            qj = np.asarray(qj[:7], dtype=float)
            margin = float(np.min(np.minimum(qj - _PANDA_LO, _PANDA_HI - qj)))
            if best is None or margin > best[0]:
                best = (margin, Rc, roll)
        except Exception:  # noqa: BLE001
            continue
    R_grasp = best[1] if best else _hand_R(approach, closing)
    ok = move(h + 0.12 * out, R_grasp, linear=False) and move(h + 0.04 * out, R_grasp) and move(h, R_grasp)
    ctx.tool("robot.close_gripper")
    g = gripper()
    if not ok or g < 0.10:
        return result("failed", f"GRASP: moves ok={ok}, gripper {g:.2f} (fingers closed on nothing?)")
    tcp, R_cmd = tcp_now()
    log.append(f"grasped handle (roll {best[2] if best else '+1'}, off {np.linalg.norm(tcp - h) * 100:.1f} cm)")

    # ================================================================ 2. PULL + learn the hinge
    pts = [tcp.copy()]
    path, prev_fit, locked = 0.0, None, None

    def fit():
        if len(pts) < 4:
            return None
        try:
            r = ctx.tool("articulation.fit_hinge", hand_path={"points": np.array(pts)}, axis_hint=_d(UP))
        except Exception:  # noqa: BLE001
            return None
        return {"p": _v(r["hinge_point"]), "k": _v(r["axis"]), "r": float(r["radius"]),
                "res": float(r["residual"])}

    for k in range(45):
        f = fit()
        good = f is not None and f["res"] < 0.003 and 0.08 < f["r"] < 0.6
        agree = good and prev_fit is not None and np.linalg.norm(_flat(f["p"] - prev_fit["p"])) < fit_agree_m
        if locked is None and good and agree and path >= lock_after_m:
            locked = f
            log.append(f"hinge locked after {path * 100:.0f} cm (r {f['r']:.3f})")
        prev_fit = f if good else prev_fit
        if locked is not None and good:
            v0, v1 = _flat(pts[0] - f["p"]), _flat(pts[-1] - f["p"])
            if math.degrees(math.atan2(abs(np.cross(v0, v1) @ UP), v0 @ v1)) >= 95:
                break
            step = math.radians(arc_step_deg)
            target = _rotate_about(pts[-1], f["p"], f["k"], step)
            R_try = _rot(f["k"], wrist_follow * step) @ R_cmd
        else:
            d = out if len(pts) < 2 else _unit(_flat(pts[-1] - pts[-2]))
            yaw = 0.0
            if len(pts) >= 2:
                prev = out if len(pts) < 3 else _unit(_flat(pts[-2] - pts[-3]))
                yaw = math.atan2(np.cross(prev, d) @ UP, prev @ d)
            target = pts[-1] + pull_step_m * d
            R_try = _rot(UP, wrist_follow * yaw) @ R_cmd
        if not move(target, R_try):
            break                                       # arm reach: end of the pull, never retry
        R_cmd = R_try
        if gripper() < 0.10:
            log.append(f"lost the handle at pull step {k}")
            break
        tcp, _ = tcp_now()
        path += float(np.linalg.norm(tcp - pts[-1]))
        pts.append(tcp.copy())
    hinge = locked or prev_fit
    if hinge is None:
        return result("failed", f"PULL: no hinge fit (hand moved {path * 100:.0f} cm)")
    state["hinge"] = hinge
    log.append(f"pulled {path * 100:.0f} cm ({'locked' if locked else 'NOT locked'} hinge)")
    # trim the closed door to hinge..handle (drops a frame strip / stray points beyond the handle)
    hd = _unit(_flat(pts[0] - hinge["p"]))
    rel = door0 - hinge["p"]
    rel_f = rel - np.outer(rel @ UP, UP)
    s_along = rel_f @ hd
    keep = (s_along > -0.02) & (s_along < hinge["r"] + 0.03) & (np.abs(rel_f @ np.cross(UP, hd)) < 0.06)
    if keep.sum() >= 150:
        door0 = door0[keep]

    # ================================================================ 3. HAND-OVER
    c, kk = hinge["p"], hinge["k"]
    handle_closed = pts[0]
    safe_z = float(max(body[:, 2].max(), door0[:, 2].max()) + lift_clearance_m)
    ctx.tool("robot.open_gripper")
    tcp, R = tcp_now()
    top = tcp.copy()
    top[2] = max(top[2], safe_z)
    ok = move(top, R)
    u = _unit(_flat(tcp - c))
    q0, q1 = _R_to_quat(R), _R_to_quat(_hand_R(-UP, u))
    for i in (1, 2, 3):                                 # twist up high, in small steps
        ok = ok and move(top, _quat_to_R(_slerp(q0, q1, i / 3)))
    ctx.tool("robot.close_gripper")                     # closed fingers = a stiff pusher
    v0, v1 = _flat(pts[0] - c), _flat(pts[-1] - c)
    state["est"] = state["angle"] = math.degrees(math.atan2(abs(np.cross(v0, v1) @ UP), v0 @ v1))
    th = look()
    if th is None:
        th = state["est"]
        log.append(f"door not seen after the pull -> use the pull estimate {th:.0f} deg")

    def descent(theta):
        obst = np.vstack([body, door_model(theta)])
        return ctx.tool("articulation.safe_descent_spot", hinge_point=_d(c), axis=_d(kk),
                        handle_closed=_d(handle_closed), angle_deg=float(theta),
                        obstacle_points={"points": obst})

    sp = descent(th)
    if not sp["found"]:
        return result("failed", f"HAND-OVER: no clear spot to come down behind the door at {th:.0f} deg "
                                f"({sp['nominal_hits']} obstacle points at the nominal spot)")
    far, along = _v(sp["position"]), _v(sp["along_door"])
    R_push = _hand_R(-UP, along)
    above = far.copy()
    above[2] = top[2]
    ok = ok and move(above, R_push) and move(far, R_push)
    th2 = look()
    if ok and th2 is not None and abs(th2 - th) > 3:   # the door moved -> correct the spot
        sp = descent(th2)
        if sp["found"]:
            far, along = _v(sp["position"]), _v(sp["along_door"])
            R_push = _hand_R(-UP, along)
            ok = move(far, R_push)
        th = th2
    elif th2 is not None:
        th = th2
    log.append(f"came down {sp['shift_out'] * 100:.0f} cm past the handle, door {th:.0f} deg")
    spot = ctx.tool("articulation.door_point", hinge_point=_d(c), axis=_d(kk),
                    handle_closed=_d(handle_closed), angle_deg=float(th), inside=0.045)
    ok = ok and move(_v(spot["position"]), _hand_R(-UP, _v(spot["along_door"])))
    if not ok:
        return result("failed", f"HAND-OVER: a move failed (door {th:.0f} deg)")

    # ================================================================ 4. PUSH (closed loop)
    stuck, misses = 0, 0
    while stuck < 3 and misses < 3:
        th = look()
        if th is None:
            misses += 1
            continue
        if th >= stop_deg:
            break
        spot = ctx.tool("articulation.door_point", hinge_point=_d(c), axis=_d(kk),
                        handle_closed=_d(handle_closed), angle_deg=float(th + push_lead_deg), inside=0.045)
        moved = move(_v(spot["position"]), _hand_R(-UP, _v(spot["along_door"])))
        after = look()
        stuck = 0 if (moved and after is not None and after - th > 1.0) else stuck + 1
    tcp, R = tcp_now()
    move(tcp + np.array([0.0, 0.0, 0.12]), R)          # lift away from the door
    final = look(extra_deg=5.0)
    if final is None:
        log.append(f"final look failed (last good reading {state['angle']:.1f} deg)")
        return result("failed", f"PUSH: could not confirm the final door angle with the camera "
                                f"(last good reading {state['angle']:.1f} deg)")
    log.append(f"push ended, door seen {final:.1f} deg")
    if final >= success_deg:
        return result("opened", f"door open {state['angle']:.1f} deg (>= {success_deg:.0f})")
    return result("failed", f"PUSH: door only {state['angle']:.1f} deg (< {success_deg:.0f})")
