"""Lift a held object straight up, hold it still, and confirm the lift.

The script only moves the hand: it reads the current hand pose, asks for a
straight-line move ``lift_by_m`` higher, reads the pose back, and (once)
corrects for a constant offset between the frame it commands in and the frame
the pose is reported in. Then it holds still for a few simulator steps and
checks the hand did not drift. It returns a ``route`` (``presented`` /
``failed``) instead of raising, so the graph can route on the verdict.
"""

import math
from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    presented: bool
    lifted_by_m: float
    evidence: str


def _xyz(position: dict[str, Any]) -> tuple[float, float, float]:
    return float(position["x"]), float(position["y"]), float(position["z"])


def _distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b)))


def _hand(ctx: NodeContext) -> tuple[tuple[float, float, float], Any]:
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    return _xyz(pose["position"]), pose["rotation"]


def _move(ctx: NodeContext, xyz: tuple[float, float, float], rotation: Any) -> None:
    pose = {"position": {"x": xyz[0], "y": xyz[1], "z": xyz[2]}, "rotation": rotation}
    ctx.tool("robot.go_to_pose_cartesian", pose=pose)


def _failed(evidence: str, lifted_by_m: float = 0.0) -> Output:
    return {
        "route": "failed",
        "presented": False,
        "lifted_by_m": float(lifted_by_m),
        "evidence": evidence,
    }


def run(
    ctx: NodeContext,
    lift_by_m: float = 0.15,
    tolerance_m: float = 0.03,
    hold_steps: int = 20,
    correct_once: bool = True,
) -> Output:
    start, rotation = _hand(ctx)
    target = (start[0], start[1], start[2] + float(lift_by_m))

    try:
        _move(ctx, target, rotation)
    except Exception as exc:  # noqa: BLE001 - a failed move is a verdict, not a crash
        return _failed(f"lift move to z={target[2]:.3f} failed: {exc}")

    reached, _ = _hand(ctx)
    error = _distance(reached, target)
    corrected = False
    if error > float(tolerance_m) and correct_once:
        # Constant frame offset (e.g. fingertip vs hand): aim off by the error.
        aim = tuple(t - (r - t) for t, r in zip(target, reached))
        try:
            _move(ctx, aim, rotation)
        except Exception as exc:  # noqa: BLE001
            return _failed(
                f"correction move failed after first error {error:.3f} m: {exc}",
                reached[2] - start[2],
            )
        reached, _ = _hand(ctx)
        error = _distance(reached, target)
        corrected = True

    lifted = reached[2] - start[2]
    if error > float(tolerance_m):
        return _failed(
            f"hand ended {error:.3f} m from the target (asked z={target[2]:.3f}, "
            f"reached z={reached[2]:.3f}, corrected={corrected})",
            lifted,
        )

    held_note = f"held {int(hold_steps)} steps"
    if int(hold_steps) > 0:
        try:
            for _ in range(int(hold_steps)):
                ctx.tool("sim.step")
        except Exception:  # noqa: BLE001 - no simulator: skip the pause, keep the lift
            held_note = "hold skipped (no sim.step)"
        after, _ = _hand(ctx)
        drift = _distance(after, reached)
        if drift > float(tolerance_m):
            return _failed(f"hand drifted {drift:.3f} m during the hold", after[2] - start[2])

    return {
        "route": "presented",
        "presented": True,
        "lifted_by_m": float(lifted),
        "evidence": (
            f"lifted {lifted:.3f} m to z={reached[2]:.3f} (error {error:.3f} m, "
            f"corrected={corrected}), {held_note}"
        ),
    }
