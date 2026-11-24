"""Idle robot: an episode in which the robot does nothing for most of its duration.

Per frame window of `window` s, the robot moves when any of its recorded signals (the state's
columns: joints, grippers, a base or tracked pose; and the action's, when numeric) spans more
than `move` of that column's range over the root (`ranges`, the 1st-99th percentile spread over
the root's frames) inside the window. The episode's idle share is the share of its interior
windows (first and last frame left out) in which nothing moves. Columns constant over the whole
root carry no information and are left out.

An episode is `idle_robot` when its idle share is at least `share` (docs/episode-integrity.md,
"Source-fault removal": user decision 2026-11-24, uneventful episodes are removed;
experiments/production/SOURCE-FAULTS.md has the threshold's validation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class IdleConfig:
    window: float = 1.0  # seconds
    move: float = 0.02  # share of a column's root range that counts as motion within a window
    share: float = 0.8  # idle share at or above which the episode is idle


def column_ranges(samples: np.ndarray) -> np.ndarray:
    """The root's per-column range (1st-99th percentile) from sampled frames [N, D]; NaN-safe."""

    lo = np.nanpercentile(samples, 1, axis=0)
    hi = np.nanpercentile(samples, 99, axis=0)
    return hi - lo


def idle_share(values: np.ndarray, ranges: np.ndarray, fps: float, config: IdleConfig) -> float:
    """Share of an episode's interior windows in which no informative column moves by more
    than `config.move` of its range; NaN when the episode has no full window."""

    values = np.asarray(values, np.float64)[1:-1]
    use = np.isfinite(ranges) & (ranges > 0)
    if not use.any():
        return float("nan")
    values = values[:, use] / ranges[use]
    width = max(2, round(config.window * fps))
    count = len(values) // width
    if count == 0:
        return float("nan")
    blocks = values[: count * width].reshape(count, width, -1)
    with np.errstate(invalid="ignore"):
        spread = np.nanmax(blocks, axis=1) - np.nanmin(blocks, axis=1)
    moving = np.nanmax(np.nan_to_num(spread, nan=0.0), axis=1) > config.move
    return float(1.0 - moving.mean())


ROBOT_CAMERAS = ("wrist", "hand", "gripper", "eef")


def video_still(changes: dict[str, float], threshold: float = 3.0) -> bool | None:
    """Whether the robot's own views stay still: the median image change (grey levels between
    evenly spaced interior frames, 160 px wide, blurred) of every camera riding a hand or wrist
    (by name; every camera when none does) under `threshold`. A state that holds still while a
    hand camera moves is a driving base or a state that does not record the arms (agibot g2:
    0 of 4 such sheets idle); a person working in a scene camera's view does not count. None
    when no camera was measured."""

    if not changes:
        return None
    riding = {k: v for k, v in changes.items() if any(s in k.lower() for s in ROBOT_CAMERAS)}
    return max((riding or changes).values()) < threshold
