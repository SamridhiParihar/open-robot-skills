"""Lift a held object straight up, hold it still, and confirm the lift.

Two tools report the hand at two different points:

- ``robot.go_to_pose_cartesian`` takes a target for the FINGERTIPS (the TCP):
  the connector adds its TCP offset when planning.
- ``robot.get_ee_pose`` reports the WRIST (the hand link), about 10 cm behind
  the fingertips along the gripper's own z axis.

So the script converts every wrist reading to fingertips (``_hand_to_tcp``)
before it commands or compares anything. That keeps "what we asked for" and
"what we read back" in the same frame. It returns a ``route``
(``presented`` / ``failed``) instead of raising, so the graph routes on it.
"""

import math
from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    presented: bool
    lifted_by_m: float
    evidence: str


Vec = tuple[float, float, float]


def _rotate(q: dict[str, Any], v: Vec) -> Vec:
    """Rotate vector ``v`` by quaternion ``q`` (wxyz dict)."""
    w, x, y, z = float(q["w"]), float(q["x"]), float(q["y"]), float(q["z"])
    tx = 2.0 * (y * v[2] - z * v[1])
    ty = 2.0 * (z * v[0] - x * v[2])
    tz = 2.0 * (x * v[1] - y * v[0])
    return (
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    )


def _hand_to_tcp(position: dict[str, Any], rotation: dict[str, Any], hand_to_tcp_m: float) -> Vec:
    """Wrist reading -> fingertip point: step ``hand_to_tcp_m`` along the gripper z axis."""
    offset = _rotate(rotation, (0.0, 0.0, float(hand_to_tcp_m)))
    return (
        float(position["x"]) + offset[0],
        float(position["y"]) + offset[1],
        float(position["z"]) + offset[2],
    )


def _distance(a: Vec, b: Vec) -> float:
    return math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b)))


def _tcp_now(ctx: NodeContext, hand_to_tcp_m: float) -> tuple[Vec, Any]:
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    return _hand_to_tcp(pose["position"], pose["rotation"], hand_to_tcp_m), pose["rotation"]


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
    hand_to_tcp_m: float = 0.104,
) -> Output:
    start, rotation = _tcp_now(ctx, hand_to_tcp_m)
    target = (start[0], start[1], start[2] + float(lift_by_m))

    pose = {"position": {"x": target[0], "y": target[1], "z": target[2]}, "rotation": rotation}
    try:
        ctx.tool("robot.go_to_pose_cartesian", pose=pose)
    except Exception as exc:  # noqa: BLE001 - a failed move is a verdict, not a crash
        return _failed(f"lift move to fingertip z={target[2]:.3f} failed: {exc}")

    reached, _ = _tcp_now(ctx, hand_to_tcp_m)
    error = _distance(reached, target)
    lifted = reached[2] - start[2]
    if error > float(tolerance_m):
        return _failed(
            f"fingertips ended {error:.3f} m from the target "
            f"(asked z={target[2]:.3f}, reached z={reached[2]:.3f})",
            lifted,
        )

    held_note = f"held {int(hold_steps)} steps"
    if int(hold_steps) > 0:
        try:
            for _ in range(int(hold_steps)):
                ctx.tool("sim.step")
        except Exception:  # noqa: BLE001 - no simulator: skip the pause, keep the lift
            held_note = "hold skipped (no sim.step)"
        after, _ = _tcp_now(ctx, hand_to_tcp_m)
        drift = _distance(after, reached)
        if drift > float(tolerance_m):
            return _failed(f"hand drifted {drift:.3f} m during the hold", after[2] - start[2])

    return {
        "route": "presented",
        "presented": True,
        "lifted_by_m": float(lifted),
        "evidence": (
            f"lifted {lifted:.3f} m to fingertip z={reached[2]:.3f} "
            f"(error {error:.3f} m), {held_note}"
        ),
    }
