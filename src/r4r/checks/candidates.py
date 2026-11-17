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

import cv2
import numpy as np

from r4r.checks import motion
from r4r.checks.edges import NO_RESULT, ShiftConfig, ShiftResult, best_shift, correlate, resized
from r4r.checks.render import project, silhouette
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


@dataclass(frozen=True, slots=True)
class Changes:
    """Frame pairs of one static camera prepared once for scoring many poses: per pair the
    timestep, the later one and the measured change `D` at the working scale."""

    pairs: list[tuple[int, int, np.ndarray]]
    scale: float
    shape: tuple[int, int]


def changes(pairs: dict[int, tuple[int, np.ndarray, np.ndarray]], config: ShiftConfig) -> Changes:
    """The measured change of every pair (`r4r.checks.motion.change`), decoded frames dropped."""

    out, scale, shape = [], 1.0, (0, 0)
    for t, (later, first, second) in pairs.items():
        a, scale = resized(first, config.width)
        b, _ = resized(second, config.width)
        shape = a.shape[:2]
        out.append((t, later, motion.change(a, b)))
    return Changes(out, scale, shape)


def motion_at(
    scene: Scene,
    view: View,
    prepared: Changes,
    config: ShiftConfig,
    *,
    pose: np.ndarray | None = None,
    use: slice = slice(None),
    reach: int | None = None,
    bodies: set[int] | None = None,
) -> ShiftResult:
    """`r4r.checks.motion.check` of the view (held at `pose`, `world_from_camera`, when given)
    on prepared pairs (`use` of them), shifts searched up to `reach` working pixels."""

    if pose is not None:
        view = held(view, pose)
    reach = round(config.radius * config.width) if reach is None else reach
    total, used, explained = None, 0, []
    for t, later, measured in prepared.pairs[use]:
        if not (view.calibrated(t) and view.calibrated(later) and motion.still(view, t, later)):
            continue
        masks = (
            silhouette(scene, view, t, prepared.scale, prepared.shape, bodies),
            silhouette(scene, view, later, prepared.scale, prepared.shape, bodies),
        )
        moved = cv2.bitwise_xor(*masks)
        region = cv2.dilate(cv2.bitwise_or(*masks), np.ones((5, 5), np.uint8))
        area = int(np.count_nonzero(moved))
        if area < config.min_pixels:
            continue
        template = (moved > 0).astype(np.float32) / area
        agreement = correlate(measured, template, reach, 0.0)
        total = agreement if total is None else total + agreement
        explained.append(float(measured[region > 0].sum() / max(measured.sum(), 1e-9)))
        used += 1
    if total is None:
        return NO_RESULT
    return best_shift(-total / used, reach, prepared.scale, used, float(np.mean(explained)))


def drawn(view: View, world_from_camera: np.ndarray, points: dict[int, np.ndarray]) -> np.ndarray:
    """Pixels [N, 2] of world points (timestep -> [3]) seen from one camera pose."""

    camera_from_world = np.linalg.inv(world_from_camera)
    out = []
    for t, p in points.items():
        local = camera_from_world[:3, :3] @ p + camera_from_world[:3, 3]
        out.append(project(view, t, local[None], 1.0)[0])
    return np.array(out)


def disagreement(
    view: View,
    record: ShiftResult,
    record_pose: np.ndarray,
    pose: np.ndarray,
    anchor: dict[int, np.ndarray],
) -> float:
    """How far (video pixels, median over timesteps) a candidate pose moves the drawn anchor
    (the end effector) from where the record's shift says it should be drawn."""

    moved = drawn(view, pose, anchor) - drawn(view, record_pose, anchor)
    return float(np.median(np.linalg.norm(moved - np.array(record.shift), axis=1)))


@dataclass(frozen=True, slots=True)
class Screened:
    """One camera of one episode: its record's motion check, the candidates scored in full
    (index into the candidates, result), the chooser's pick (`choose`)."""

    record: ShiftResult
    scored: list[tuple[int, ShiftResult]]
    pick: int | None
    apart: dict[int, float] = field(default_factory=dict)  # candidate -> `disagreement`


def screen(
    scene: Scene,
    view: View,
    prepared: Changes,
    poses: list[np.ndarray],
    config: ChoiceConfig,
    *,
    coarse_pairs: int = 3,
    keep: int = 6,
    anchor: dict[int, np.ndarray] | None = None,
) -> Screened:
    """The record's motion check; when it fails, the candidates `poses` (`world_from_camera`)
    coarse to fine: all on `coarse_pairs` of the pairs, then the `keep` best on every pair
    (coarse shift within 1.5 `good_px` first, then by support; shifts above twice `bad_px`
    dropped), and `choose`. With an `anchor` (world points per timestep, e.g. the end
    effector), each fully scored candidate's `disagreement` is reported, not used: as a veto
    it dropped right-looking picks (docs/verification.md)."""

    record = motion_at(scene, view, prepared, config.shift)
    if not failed(record, config):
        return Screened(record, [], -1)
    count = len(prepared.pairs)
    step = max(1, count // coarse_pairs)
    rough = slice(step // 2, None, step)
    ranked = []
    for i, pose in enumerate(poses):
        found = motion_at(scene, view, prepared, config.shift, pose=pose, use=rough)
        if found.frames and found.error_px <= 2 * config.bad_px and np.isfinite(found.support):
            ranked.append((found.error_px > 1.5 * config.good_px, -found.support, i))
    best = [i for *_, i in sorted(ranked)[:keep]]
    scored = [(i, motion_at(scene, view, prepared, config.shift, pose=poses[i])) for i in best]
    apart: dict[int, float] = {}
    if anchor:
        own = np.linalg.inv(view.camera_from_world[0])
        apart = {i: disagreement(view, record, own, poses[i], anchor) for i in best}
    pick = choose(record, [r for _, r in scored], config)
    if pick is not None and pick >= 0:
        pick = scored[pick][0]
    return Screened(record, scored, pick, apart)
