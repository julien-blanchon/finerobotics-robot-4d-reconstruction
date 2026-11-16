"""Choose a static camera's pose among candidates by the motion check (`r4r.checks.motion`).

A per-episode camera record can be wrong as a whole: DROID's TRI episodes carry the calibration
of another setup of the same day (docs/verification.md). Whether a pose is right shows in the
episode's own video: drawn with it, the robot's silhouette change `S_t ⊕ S_t'` covers the
image change (`support`, the share of the change inside the drawn robot's region) and needs
no shift to do so (`error_px`). Each candidate is scored on the same decoded frame pairs; the
best one replaces the record only when the record fails and the candidate passes:

- the record fails: motion shift above `bad_px` with enough evidence (gain);
- a candidate passes: motion shift at most `good_px` and support at least `min_support`;
- among passing candidates the one with the highest support wins.

Candidates come from the dataset (other episodes' records of the same setup and day, a
maintainer's re-estimates); this module only scores them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from r4r.checks import motion
from r4r.checks.edges import ShiftConfig, ShiftResult
from r4r.checks.scene import View

if TYPE_CHECKING:
    from r4r.checks.scene import Scene


@dataclass(frozen=True, slots=True, kw_only=True)
class ChoiceConfig:
    shift: ShiftConfig = field(default_factory=ShiftConfig)
    # The record fails above this motion shift (video pixels) when the shift helps at least
    # `min_gain`
    bad_px: float = 15.0
    min_gain: float = 0.1
    # A candidate passes with a motion shift at most this and this much support
    good_px: float = 8.0
    min_support: float = 0.3


def held(view: View, world_from_camera: np.ndarray) -> View:
    """The view with its camera held at one pose `world_from_camera` [4, 4] for every frame."""

    camera_from_world = np.linalg.inv(world_from_camera)
    steps = len(view.camera_from_world)
    return View(
        view.name,
        view.role,
        view.fisheye,
        view.size,
        np.repeat(camera_from_world[None], steps, 0),
        view.intrinsics,
        view.distortion,
    )


def score(
    scene: Scene,
    view: View,
    pairs: dict[int, tuple[int, np.ndarray, np.ndarray]],
    poses: list[np.ndarray],
    config: ChoiceConfig,
) -> list[ShiftResult]:
    """The motion check of the view held at each pose `world_from_camera` [4, 4]."""

    return [motion.check(scene, held(view, pose), pairs, config.shift) for pose in poses]


def failed(result: ShiftResult, config: ChoiceConfig) -> bool:
    """Whether a pose's motion check says it is off."""

    return bool(
        result.frames and result.gain >= config.min_gain and result.error_px > config.bad_px
    )


def passed(result: ShiftResult, config: ChoiceConfig) -> bool:
    """Whether a pose's motion check says it is right."""

    return bool(
        result.frames
        and result.error_px <= config.good_px
        and np.isfinite(result.support)
        and result.support >= config.min_support
    )


def choose(record: ShiftResult, candidates: list[ShiftResult], config: ChoiceConfig) -> int | None:
    """Index of the candidate that replaces a failed record (the passing one with the most
    support); `-1` to keep the record; `None` when the record fails and no candidate passes."""

    if not failed(record, config):
        return -1
    good = [i for i, r in enumerate(candidates) if passed(r, config)]
    if not good:
        return None
    return max(good, key=lambda i: candidates[i].support)
