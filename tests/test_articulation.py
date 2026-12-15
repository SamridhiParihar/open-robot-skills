"""articulation bundle: CPU numerics on synthetic hinged doors (Exp 2).

The bundle is out-of-process (``gap.serving``), so ``load_skills`` registers its
synthetic package ``gap_skills.tools.articulation`` but does not import
``tools.py``; like test_curve.py, the tests import it through that package.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

UP = {"x": 0.0, "y": 0.0, "z": 1.0}
HINGE = np.array([0.835, -0.16, 0.10])     # LIBERO-like microwave hinge
RADIUS = 0.215


def V(a):
    return {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}


def A(v):
    return np.array([v["x"], v["y"], v["z"]])


@pytest.fixture(scope="module")
def impl(skills_registry):
    assert skills_registry.get("articulation").kind == "tool"
    return importlib.import_module("gap_skills.tools.articulation._impl")


@pytest.fixture(scope="module")
def tools(impl):
    return importlib.import_module("gap_skills.tools.articulation.tools")


def _hand_path(impl, open_deg=36.0, n=7, noise=0.0005, seed=0):
    """fingertip path of a door opening (negative rotation about +z, like LIBERO)."""
    rng = np.random.default_rng(seed)
    start = HINGE + np.array([-RADIUS, 0.0, 0.0])
    return np.array([impl.rotate_about(start, HINGE, np.array([0, 0, 1.0]), -np.radians(a))
                     + rng.normal(0, noise, 3) for a in np.linspace(0, open_deg, n)])


def _door_cloud(angle_deg, seed=0):
    """points of a 24 x 20 cm door turned by angle_deg about HINGE, plus smeared 'handle' points."""
    rng = np.random.default_rng(seed)
    th = -np.radians(angle_deg)
    along = np.array([-np.cos(th), -np.sin(th), 0.0])     # hinge -> free edge
    normal = np.array([np.sin(th), -np.cos(th), 0.0])     # door face normal
    s, z = rng.uniform(0, 0.24, 4000), rng.uniform(0, 0.20, 4000)
    face = HINGE + np.outer(s, along) + np.outer(z, [0, 0, 1.0]) + np.outer(rng.normal(0, 0.001, 4000), normal)
    ray = np.array([-0.8, 0.3, 0.4]); ray /= np.linalg.norm(ray)              # camera ray direction
    handle = HINGE + 0.23 * along + 0.10 * np.array([0, 0, 1.0])
    smear = handle + np.outer(rng.uniform(-0.12, 0.12, 600), ray)            # like run 13's handle points
    return np.vstack([face, smear])


def test_fit_hinge_recovers_circle(tools, impl):
    r = tools.fit_hinge({"points": _hand_path(impl)}, UP)
    assert np.linalg.norm((A(r["hinge_point"]) - HINGE)[:2]) < 0.015
    assert abs(r["radius"] - RADIUS) < 0.015
    assert r["axis"]["z"] < -0.99                   # opening is negative about +z -> axis points down
    assert r["residual"] < 0.002 and 30 < r["arc_deg"] < 42


def test_fit_hinge_needs_three_points(tools):
    with pytest.raises(ValueError):
        tools.fit_hinge({"points": np.zeros((2, 3))}, UP)


@pytest.mark.parametrize("angle", [0.0, 20.0, 45.0, 70.0, 85.0])
def test_door_angle_ignores_smeared_handle_points(tools, angle):
    r = tools.door_angle({"points": _door_cloud(0.0, seed=1)}, {"points": _door_cloud(angle, seed=2)}, UP)
    assert abs(r["angle_deg"] - angle) < 1.0
    assert abs(r["normal"]["z"]) < 1e-6


def test_door_point_is_behind_the_handle(tools, impl):
    path = _hand_path(impl, noise=0.0)
    f = impl.fit_hinge(path, np.array([0, 0, 1.0]))
    r = tools.door_point(V(f["point"]), V(f["axis"]), V(path[0]), 0.0, inside=0.045)
    # door closed: "inside" = towards the opening direction's opposite, i.e. -y here (into the microwave)
    assert np.allclose(A(r["position"]), path[0] + np.array([0, -0.045, 0]), atol=2e-3)
    assert np.allclose(A(r["along_door"]), [-1, 0, 0], atol=1e-3)


def test_safe_descent_spot_moves_away_from_the_body(tools, impl):
    up = np.array([0, 0, 1.0])
    path = _hand_path(impl, noise=0.0)
    f = impl.fit_hinge(path, up)
    nom, along = impl.door_point(f["point"], f["axis"], path[0], 30.0, 0.10, up)
    rng = np.random.default_rng(1)
    across = np.cross(up, along)
    body = (nom - np.outer(rng.uniform(0.02, 0.17, 500), along)            # body on the hinge side
            + np.outer(rng.uniform(-0.04, 0.04, 500), across) + np.outer(rng.uniform(0, 0.13, 500), up))
    r = tools.safe_descent_spot(V(f["point"]), V(f["axis"]), V(path[0]), 30.0, {"points": body})
    assert r["found"] and r["nominal_hits"] > 0 and r["shift_out"] > 0
    assert impl.hand_hits(A(r["position"]), A(r["along_door"]), body, 0.12, 0.05, up) == 0
    clear = tools.safe_descent_spot(V(f["point"]), V(f["axis"]), V(path[0]), 30.0, {"points": np.zeros((0, 3))})
    assert clear["found"] and clear["shift_out"] == 0.0 and clear["behind"] == 0.10


def test_find_door_face_picks_the_face_behind_the_handle(tools):
    rng = np.random.default_rng(5)
    y_face = HINGE[1] - 0.03
    front = np.c_[rng.uniform(HINGE[0] - 0.30, HINGE[0], 3000), np.full(3000, y_face), rng.uniform(0, 0.2, 3000)]
    top = np.c_[rng.uniform(HINGE[0] - 0.30, HINGE[0], 2000), rng.uniform(y_face - 0.3, y_face, 2000), np.full(2000, 0.22)]
    back = np.c_[rng.uniform(HINGE[0] - 0.30, HINGE[0], 3000), np.full(3000, y_face - 0.30), rng.uniform(0, 0.2, 3000)]
    handle = HINGE + np.array([-0.215, 0.0, 0.0])
    r = tools.find_door_face({"points": np.vstack([front, top, back])}, V(handle), UP)
    pts = r["door_points"]["points"]
    assert abs(float(np.median(pts[:, 1])) - y_face) < 0.005        # the front face, not the back wall
    assert abs(r["normal"]["y"]) > 0.99 and r["normal"]["y"] > 0     # points towards the handle
    assert 0.02 < r["handle_offset"] < 0.04


def test_find_door_face_with_box_ignores_a_slanted_plane(tools):
    """Exp 2 seeds 3/11: RANSAC picked a plane 30 deg off through the face + handle bar. With the box it can't."""
    rng = np.random.default_rng(7)
    y_face = HINGE[1] - 0.023
    front = np.c_[rng.uniform(HINGE[0] - 0.30, HINGE[0], 4000), np.full(4000, y_face) + rng.normal(0, 0.003, 4000),
                  rng.uniform(0, 0.2, 4000)]
    handle = HINGE + np.array([-0.215, 0.0, 0.0])
    bar = handle + np.c_[rng.normal(0, 0.004, 800), rng.normal(0, 0.004, 800), rng.uniform(-0.07, 0.07, 800)]
    box = {"center": V(HINGE - [0.15, 0.15, 0]), "extent": V([0.15, 0.15, 0.1]),
           "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}
    r = tools.find_door_face({"points": np.vstack([front, bar])}, V(handle), box)
    assert abs(r["normal"]["y"]) > 0.9999 and r["normal"]["y"] > 0
    assert abs(r["handle_offset"] - 0.023) < 0.004
