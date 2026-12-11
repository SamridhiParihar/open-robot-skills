"""presenting-held-object: fingertip-frame lift, hold, verdict.

Runs the canonical script against FakeContext (no robot, no GPU, no sim).
get_ee_pose returns the WRIST; with the top-down rotation below the fingertips
are 0.104 m lower in world z.
"""

from gap.testing import FakeContext

TOP_DOWN = {"w": 0.0, "x": 1.0, "y": 0.0, "z": 0.0}
OFFSET = 0.104


def _script(skills_registry):
    return skills_registry.get("presenting-held-object").canonical_scripts[
        "present_held_object"
    ].module


def _wrist(z, x=0.5, y=0.0):
    return {"pose": {"position": {"x": x, "y": y, "z": z}, "rotation": TOP_DOWN}}


def test_lift_in_fingertip_frame_presents(skills_registry):
    module = _script(skills_registry)
    ctx = FakeContext(
        tool_responses={
            # wrist: start 0.30 (fingertips 0.196), after lift 0.45 (fingertips 0.346), after hold
            "robot.get_ee_pose": [_wrist(0.30), _wrist(0.45), _wrist(0.45)],
            "robot.go_to_pose_cartesian": {},
            "sim.step": {},
        }
    )
    out = module.run(ctx, lift_by_m=0.15, hold_steps=5)

    assert out["route"] == "presented"
    assert abs(out["lifted_by_m"] - 0.15) < 1e-6
    assert ctx.call_count("robot.go_to_pose_cartesian") == 1  # no retry needed
    assert ctx.call_count("sim.step") == 5
    target = ctx.calls_to("robot.go_to_pose_cartesian")[0].kwargs["pose"]["position"]
    assert abs(target["z"] - (0.30 - OFFSET + 0.15)) < 1e-9  # fingertip target, not wrist
    assert abs(target["x"] - 0.5) < 1e-9


def test_short_lift_routes_failed(skills_registry):
    module = _script(skills_registry)
    ctx = FakeContext(
        tool_responses={
            # wrist only rose 10 cm instead of 15 -> 5 cm short
            "robot.get_ee_pose": [_wrist(0.30), _wrist(0.40)],
            "robot.go_to_pose_cartesian": {},
        }
    )
    out = module.run(ctx, lift_by_m=0.15, hold_steps=0)

    assert out["route"] == "failed"
    assert out["presented"] is False
    assert ctx.call_count("robot.go_to_pose_cartesian") == 1


def test_failed_move_routes_failed_without_raising(skills_registry):
    module = _script(skills_registry)

    def _blocked(**kwargs):
        raise RuntimeError("linear plan failed")

    ctx = FakeContext(
        tool_responses={"robot.get_ee_pose": _wrist(0.30), "robot.go_to_pose_cartesian": _blocked}
    )
    out = module.run(ctx)

    assert out["route"] == "failed"
    assert "linear plan failed" in out["evidence"]


def test_no_sim_step_skips_hold_but_still_presents(skills_registry):
    module = _script(skills_registry)
    ctx = FakeContext(
        tool_responses={
            "robot.get_ee_pose": [_wrist(0.30), _wrist(0.45), _wrist(0.45)],
            "robot.go_to_pose_cartesian": {},
        }
    )
    out = module.run(ctx, hold_steps=3)

    assert out["route"] == "presented"
    assert "hold skipped" in out["evidence"]
