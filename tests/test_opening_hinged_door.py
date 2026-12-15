"""opening-hinged-door skill: the whole script against a small fake door world (no sim, no GPU).

The fake world: a door on a hidden vertical hinge. While the gripper holds the handle, the hand can
only move on the handle's circle and the arm can't reach past REACH_DEG (like the real Franka).
With the gripper open, a fingertip just behind the door pushes it further open. The fake camera
returns the door's inner face at its current angle. The real articulation tools do the maths.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "skills" / "opening-hinged-door" / "scripts" / "open_hinged_door.py"
H = np.array([0.835, -0.16, 0.10])      # hidden hinge
R_HANDLE = 0.215                         # fingertip circle radius
FACE = 0.04                              # door's inner face sits this far behind the handle line
LEN, TOP = 0.244, 0.20
REACH_DEG = 40.0                         # real runs: ~13 cm of pull before the arm runs out of reach
UP = np.array([0.0, 0.0, 1.0])


def _quat(R):
    w = math.sqrt(max(1e-12, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return {"w": w, "x": (R[2, 1] - R[1, 2]) / (4 * w), "y": (R[0, 2] - R[2, 0]) / (4 * w),
            "z": (R[1, 0] - R[0, 1]) / (4 * w)}


def _Rq(q):
    w, x, y, z = (q[k] for k in "wxyz")
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _handle(theta_deg):
    t = math.radians(theta_deg)
    return H + R_HANDLE * np.array([-math.cos(t), math.sin(t), 0.0])


def _door_face(theta_deg, n=1500, seed=0):
    rng = np.random.default_rng(seed)
    t = math.radians(theta_deg)
    along = np.array([-math.cos(t), math.sin(t), 0.0])         # hinge -> free edge
    opening = np.array([math.sin(t), math.cos(t), 0.0])        # direction the door moves
    s, z = rng.uniform(0, LEN, n), rng.uniform(0, TOP, n)
    return H + np.outer(s, along) - FACE * opening + np.outer(z, UP)


class FakeDoorWorld:
    def __init__(self, max_door_deg=120.0, fail_moves=False, blind_after_deg=None):
        self.theta, self.max_door = 0.0, max_door_deg
        self.tcp = np.array([0.46, 0.20, 0.37])
        self.R = np.diag([1.0, -1.0, -1.0])                    # pointing down
        self.gripping, self.closed, self.fail_moves = False, False, fail_moves
        self.blind_after_deg = blind_after_deg                 # camera stops seeing the door past this
        self.looks = 0
        cam_R = np.c_[[0, -1, 0], [0, 0, -1], [1, 0, 0]].astype(float)   # looks along +x
        self.cam = {"name": "agentview", "pose": {"position": {"x": -0.3, "y": -0.1, "z": 0.2},
                                                  "rotation": _quat(cam_R)},
                    "intrinsics": np.array([[300.0, 0, 128], [0, 300.0, 128], [0, 0, 1]]),
                    "depth": np.ones((256, 256), np.float32), "rgb": np.zeros((256, 256, 3), np.uint8)}
        self.art = importlib.import_module("gap_skills.tools.articulation.tools")

    def _go(self, pose):
        if self.fail_moves:
            raise RuntimeError("plan failed")
        p = np.array([pose["position"][k] for k in "xyz"])
        if self.gripping:                                       # hand rides on the handle's circle
            v = p - H
            th = math.degrees(math.atan2(v[1], -v[0]))
            if th > REACH_DEG:
                raise RuntimeError("linear plan failed")       # arm reach
            self.theta = max(0.0, th)
            p = _handle(self.theta)
        elif 0.0 <= p[2] <= TOP:                                # fingertip behind the door pushes it
            v = p - H
            r = math.hypot(v[0], v[1])
            polar = math.degrees(math.atan2(v[1], -v[0]))
            if 0.1 < r < 0.3 and polar < self.theta - 1.0:     # only a finger BEHIND the door pushes it
                touch = polar + math.degrees(math.asin(min(1.0, FACE / r)))
                if self.theta < touch < self.theta + 20:
                    self.theta = min(touch, self.max_door)
        self.tcp, self.R = p, _Rq(pose["rotation"])

    def tool(self, name, **kw):
        if name == "robot.get_ee_pose":
            wrist = self.tcp - 0.104 * (self.R @ np.array([0, 0, 1.0]))
            return {"pose": {"position": dict(zip("xyz", map(float, wrist))), "rotation": _quat(self.R)}}
        if name in ("robot.go_to_pose_cartesian", "robot.go_to_pose"):
            return self._go(kw["pose"])
        if name == "robot.solve_ik":
            return {"joint_config": {"positions": [0.0, 0.5, 0.0, -1.5, 0.0, 1.5, 0.0]}, "success": True}
        if name == "robot.close_gripper":
            self.closed = True
            self.gripping = np.linalg.norm(self.tcp - _handle(self.theta)) < 0.015
            return {}
        if name == "robot.open_gripper":
            self.closed = self.gripping = False
            return {}
        if name == "robot.get_gripper":
            return {"position": 0.3 if self.gripping else (0.0 if self.closed else 1.0)}
        if name == "robot.get_observation":
            return {"cameras": [self.cam]}
        if name == "sam3.segment_box":
            return {"masks": [np.ones((256, 256), np.uint8) * 255], "scores": [0.9]}
        if name == "geometry.mask_to_world_points":
            # real masks are never clean (Exp 2 try 2): add table + clutter around the door
            self.looks += 1
            rng = np.random.default_rng(self.looks)
            table = np.c_[rng.uniform(0.3, 1.1, 3000), rng.uniform(-0.6, 0.5, 3000), rng.uniform(-0.06, -0.04, 3000)]
            clutter = np.c_[rng.uniform(0.3, 1.1, 1500), rng.uniform(-0.6, 0.5, 1500), rng.uniform(0.0, 0.4, 1500)]
            parts = [table, clutter]
            if self.blind_after_deg is None or self.theta < self.blind_after_deg:
                parts.append(_door_face(self.theta, seed=self.looks))
            return {"points": {"points": np.vstack(parts).astype(np.float32)}}
        if name.startswith("articulation."):
            return getattr(self.art, name.split(".")[1])(**kw)
        raise KeyError(name)


def _body_surface(seed=3):
    """the whole appliance as a camera sees it: front face (door + a frame strip beyond the handle),
    top and side faces, plus stray points (Exp 2: real parent clouds had points out to x 0.16)."""
    rng = np.random.default_rng(seed)
    yf = H[1] - FACE
    front = np.c_[rng.uniform(H[0] - 0.32, H[0], 3000), np.full(3000, yf) + rng.normal(0, 0.001, 3000),
                  rng.uniform(0.0, TOP, 3000)]
    top = np.c_[rng.uniform(H[0] - 0.32, H[0], 1500), rng.uniform(yf - 0.30, yf, 1500), np.full(1500, 0.22)]
    side = np.c_[np.full(1000, H[0] - 0.32), rng.uniform(yf - 0.30, yf, 1000), rng.uniform(0.0, 0.22, 1000)]
    stray = np.c_[rng.uniform(0.15, 0.5, 300), rng.uniform(-0.6, -0.2, 300), rng.uniform(0.0, 0.2, 300)]
    return np.vstack([front, top, side, stray])


def _inputs(with_door=False):
    inp = {"handle_obb": {"center": dict(zip("xyz", map(float, _handle(0.0))))},
           "body_cloud": {"points": _body_surface()},
           "body_obb": {"center": {"x": float(H[0] - 0.16), "y": float(H[1] - 0.19), "z": 0.11},
                        "extent": {"x": 0.16, "y": 0.15, "z": 0.11},
                        "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}}
    if with_door:
        inp["door_cloud"] = {"points": _door_face(0.0, seed=99)}
    return inp


@pytest.fixture(scope="module")
def script(skills_registry):
    assert skills_registry.get("articulation").kind == "tool"
    importlib.import_module("gap_skills.tools.articulation._impl")
    spec = importlib.util.spec_from_file_location("open_hinged_door", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_opens_the_door_and_learns_the_hinge(script):
    world = FakeDoorWorld()
    out = script.run(world, **_inputs())
    assert out["route"] == "opened", out["evidence"]
    assert out["opened"] and out["door_angle_deg"] >= 75 and world.theta >= 75
    hinge = np.array([out["hinge_point"][k] for k in "xyz"])
    assert np.linalg.norm((hinge - H)[:2]) < 0.03
    assert "hinge locked" in out["evidence"] and "door face found" in out["evidence"]


def test_too_few_points_fails_cleanly(script):
    inp = _inputs()
    inp["body_cloud"] = {"points": np.zeros((10, 3))}
    out = script.run(FakeDoorWorld(), **inp)
    assert out["route"] == "failed" and "too few" in out["evidence"]


def test_grasp_failure_is_a_verdict_not_a_crash(script):
    out = script.run(FakeDoorWorld(fail_moves=True), **_inputs())
    assert out["route"] == "failed" and out["evidence"].startswith("GRASP")


def test_stuck_door_reports_push_failure(script):
    world = FakeDoorWorld(max_door_deg=50.0)
    out = script.run(world, **_inputs())
    assert out["route"] == "failed" and "PUSH" in out["evidence"]
    assert 45 <= out["door_angle_deg"] <= 51


def test_lost_door_is_not_reported_as_open(script):
    """Exp 2 try 2: the script trusted a stale reading after the camera lost the door."""
    world = FakeDoorWorld(blind_after_deg=70.0)
    out = script.run(world, **_inputs())
    assert out["route"] == "failed" and "could not confirm" in out["evidence"]


def test_works_without_the_box_too(script):
    inp = _inputs()
    inp.pop("body_obb")
    out = script.run(FakeDoorWorld(), **inp)
    assert out["route"] == "opened", out["evidence"]
