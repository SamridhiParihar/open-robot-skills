"""presenting-held-object: lift, optional one-shot correction, hold, verdict.

Runs the canonical script against FakeContext (no robot, no GPU, no sim).
"""

from gap.testing import FakeContext

ROT = {"w": 0.0, "x": 1.0, "y": 0.0, "z": 0.0}


def _script(skills_registry):
    return skills_registry.get("presenting-held-object").canonical_scripts[
        "present_held_object"
    ].module


def _pose(z, x=0.5, y=0.0):
    return {"pose": {"position": {"x": x, "y": y, "z": z}, "rotation": ROT}}


def test_lift_reaches_target_and_presents(skills_registry):
    module = _script(skills_registry)
    ctx = FakeContext(
        tool_responses={
            # start, after lift, after hold
            "robot.get_ee_pose": [_pose(0.20), _pose(0.35), _pose(0.35)],
            "robot.go_to_pose_cartesian": {},
            "sim.step": {},
        }
    )
    out = module.run(ctx, lift_by_m=0.15, hold_steps=5)

    assert out["route"] == "presented"
    assert out["presented"] is True
    assert abs(out["lifted_by_m"] - 0.15) < 1e-6
    assert ctx.call_count("robot.go_to_pose_cartesian") == 1
    assert ctx.call_count("sim.step") == 5
    target = ctx.calls_to("robot.go_to_pose_cartesian")[0].kwargs["pose"]["position"]
    assert abs(target["z"] - 0.35) < 1e-9 and target["x"] == 0.5


def test_constant_offset_is_corrected_once(skills_registry):
    module = _script(skills_registry)
    ctx = FakeContext(
        tool_responses={
            # start, after lift (10 cm too high), after correction, after hold
            "robot.get_ee_pose": [_pose(0.20), _pose(0.45), _pose(0.35), _pose(0.35)],
            "robot.go_to_pose_cartesian": {},
            "sim.step": {},
        }
    )
    out = module.run(ctx, lift_by_m=0.15, hold_steps=1)

    assert out["route"] == "presented"
    moves = ctx.calls_to("robot.go_to_pose_cartesian")
    assert len(moves) == 2
    assert abs(moves[1].kwargs["pose"]["position"]["z"] - 0.25) < 1e-9  # aimed 10 cm lower


def test_failed_move_routes_failed_without_raising(skills_registry):
    module = _script(skills_registry)

    def _blocked(**kwargs):
        raise RuntimeError("linear plan failed")

    ctx = FakeContext(
        tool_responses={
            "robot.get_ee_pose": _pose(0.20),
            "robot.go_to_pose_cartesian": _blocked,
        }
    )
    out = module.run(ctx)

    assert out["route"] == "failed"
    assert out["presented"] is False
    assert "linear plan failed" in out["evidence"]


def test_no_sim_step_skips_hold_but_still_presents(skills_registry):
    module = _script(skills_registry)
    ctx = FakeContext(
        tool_responses={
            "robot.get_ee_pose": [_pose(0.20), _pose(0.35), _pose(0.35)],
            "robot.go_to_pose_cartesian": {},
            # no "sim.step" scripted -> FakeContext raises ToolError, like a real robot
        }
    )
    out = module.run(ctx, hold_steps=3)

    assert out["route"] == "presented"
    assert "hold skipped" in out["evidence"]
