"""Gripper channel faults: a hand's recorded jaw opening that does not follow its jaws.

RealOmni 10K-H (`priors/onboarding/umi.md`, 'RealOmni gripper channel faults'): the DAS
gripper's `gripper_m` is the upstream recording's `/robotN/sensor/magnetic_encoder`, clipped
to the rails 0 and 0.103002 m. In some episodes, on either hand, it is

- **constant**: one value over the whole episode (mostly the open rail) while the wrist view
  shows the jaws open and close;
- **railed**: only the two rails, toggling, and inverted: 0 while the jaws are open, 0.103
  while they close on an object (an encoder whose direction is reversed, clipped at both ends).

Both are in the upstream recording, not made by r4r; neither keeps the opening. Per hand, from
the state alone (never the first or the last frame):

- `constant`: every value the same;
- `railed`: under `between` of the values more than `tolerance` from both rails, and each rail
  holding at least `rail_share` of them.

A dataset opts in with `gripper_faults` in its priors (`{"rails": [lo, hi], ...}` in the state's
units): other datasets record binary grippers on purpose. `constant_at` limits `constant` to
channels held at those values, `railed: false` turns `railed` off (robocoin lane104: an idle
arm's channel held at 0, closed, while its jaws stay open; idle channels held at 1 are right,
and working channels toggle between 0 and 1 on purpose). The export (`r4r.merge._published`)
writes a faulty hand's gripper, aperture and fingertips NaN (its finger joints'
`r4r/joint_offsets` NaN, so the published replayer gives NaN too) and names the fault in
`r4r/ee/<arm>/gripper_fault`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from r4r.data.priors import JsonObject


@dataclass(frozen=True, slots=True)
class GripperFaults:
    # The raw values the encoder clips at (state units)
    rails: tuple[float, float]
    # Distance to a rail that still counts as on it (state units)
    tolerance: float = 0.002
    # Largest share of values off both rails in a railed channel
    between: float = 0.02
    # Smallest share of values on each rail in a railed channel
    rail_share: float = 0.02
    # A constant channel is a fault only at these values (None: at any value). robocoin lane104:
    # an idle arm's channel held at 0 (closed) while its jaws stay open; held at 1 it is right
    constant_at: tuple[float, ...] | None = None
    # Look for railed channels
    railed: bool = True
    # Optional count of single-frame rail-to-rail teleports (lo <-> hi with zero intermediate
    # frames) that flags a partially-railed / magnetic-encoder wrap-around channel even when
    # part of the episode is continuous (None: disabled)
    rail_jumps: int | None = None

    @staticmethod
    def parse(raw: JsonObject) -> GripperFaults:
        known = {
            "rails",
            "tolerance",
            "between",
            "rail_share",
            "constant_at",
            "railed",
            "rail_jumps",
            "notes",
        }
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"gripper_faults: unknown keys {sorted(unknown)}")
        lo, hi = (float(v) for v in raw["rails"])  # type: ignore[union-attr]
        return GripperFaults(
            rails=(lo, hi),
            tolerance=float(raw.get("tolerance", 0.002)),  # type: ignore[arg-type]
            between=float(raw.get("between", 0.02)),  # type: ignore[arg-type]
            rail_share=float(raw.get("rail_share", 0.02)),  # type: ignore[arg-type]
            constant_at=None
            if raw.get("constant_at") is None
            else tuple(float(v) for v in raw["constant_at"]),  # type: ignore[union-attr]
            railed=bool(raw.get("railed", True)),
            rail_jumps=None if raw.get("rail_jumps") is None else int(raw["rail_jumps"]),  # type: ignore[arg-type]
        )


def fault(values: np.ndarray, config: GripperFaults) -> str | None:
    """`constant`, `railed` or None (module doc) for one hand's raw gripper values `[T]`."""

    inner = np.asarray(values, np.float64)[1:-1]
    inner = inner[np.isfinite(inner)]
    if len(inner) < 3:
        return None
    if inner.min() == inner.max():
        if config.constant_at is None or any(
            abs(inner[0] - v) <= config.tolerance for v in config.constant_at
        ):
            return "constant"
        return None
    if not config.railed:
        return None
    lo, hi = config.rails
    low = np.abs(inner - lo) <= config.tolerance
    high = np.abs(inner - hi) <= config.tolerance
    if np.mean(low) >= config.rail_share and np.mean(high) >= config.rail_share:
        between = 1.0 - float(np.mean(low | high))
        if between < config.between:
            return "railed"
        if config.rail_jumps is not None:
            teleports = int(np.sum((low[:-1] & high[1:]) | (high[:-1] & low[1:])))
            if teleports >= config.rail_jumps:
                return "railed"
    return None


def channels(robot_json: JsonObject, effectors: dict[str, list[str]]) -> dict[str, JsonObject]:
    """Per arm, the state column driving its own (finger) joints and those joints' indices in
    `robot_json["joints"]`: `{arm: {"feature", "index", "joints": [k, ...]}}`. Arms whose
    fingers no single state column drives are left out."""

    out: dict[str, JsonObject] = {}
    joints = robot_json["joints"]
    for arm, own in effectors.items():
        ks = [k for k, j in enumerate(joints) if j["joint"] in own and j.get("feature")]
        sources = {(joints[k]["feature"], int(joints[k]["index"])) for k in ks}
        if len(sources) == 1:
            feature, index = sources.pop()
            out[arm] = {"feature": feature, "index": index, "joints": ks}
    return out


def episode_faults(
    config: GripperFaults, found: dict[str, JsonObject], columns: dict[str, np.ndarray]
) -> dict[str, str]:
    """`{arm: fault}` of one episode, from its raw state `columns` (feature -> `[T, n]`)."""

    out = {}
    for arm, c in found.items():
        values = np.asarray(columns[c["feature"]], np.float64)
        values = values.reshape(len(values), -1)[:, c["index"]]
        kind = fault(values, config)
        if kind is not None:
            out[arm] = kind
    return out
