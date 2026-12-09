"""The checks of one reconstructed episode, as rows of the shared result table
(`r4r.checks.eval`): frames sampled and decoded once, then

- `sync` for every calibrated camera: does the video move when the state says the robot (or
  the camera) moves (`r4r.checks.sync`)? The episode is flagged when the mean `ρ` over its
  cameras is below `CheckConfig.sync_flag`;
- `frozen` once per episode (added by `r4r check`, `r4r.checks.frozen`): the arms' recorded
  state never moves while the video does (`episode_frozen`);
- `edge`, `motion` and their combination `camera` for every calibrated scene camera: the 2D
  shift that puts the drawn robot on the image, an estimate of the camera's pixel error. It is
  reported, not used as a flag: against clicked fingertips it separates cameras above 30 px
  from the rest only with AUC ~0.85 (docs/verification.md, "Automatic per-episode checks").

Wrist cameras get no shift estimate: their drawn gripper stays in place in the image and the
real one often differs from the description (YAM, OmniPicker).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from r4r.checks import edges, motion, sync
from r4r.checks.edges import ShiftConfig

if TYPE_CHECKING:
    from pathlib import Path

    from r4r.checks.scene import Scene


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckConfig:
    # Frame pairs sampled per episode (the shift checks use every other one), and the gap
    # (seconds) to the second frame of each pair
    moments: int = 16
    gap: float = 0.3
    shift: ShiftConfig = field(default_factory=ShiftConfig)
    # The motion shift counts only when moving the drawn robot improves the agreement by this
    # share (else the evidence is too weak: few or no still pairs, the robot barely moving)
    min_gain: float = 0.1
    # An episode whose mean sync ρ over its cameras is below this is flagged: 3.4 % of the
    # click-set and simulated episodes (several of them real mismatches), 62 % / 88 % of the
    # same episodes with the state 1 s / 3 s late (docs/verification.md)
    sync_flag: float = 0.35
    # A flagged episode the windowed second stage (`r4r check --sync-windows`,
    # `r4r.checks.windows`) finds in sync over at least this many windows is not flagged (spot
    # check: of 12 cleared AgiBot episodes the one wrongly cleared had 8; docs/verification.md)
    sync_windows_min: int = 10


def moments(steps: int, count: int, gap: int) -> list[int]:
    """`count` timesteps spread over an episode of `steps`, each with `gap` steps after it, both
    within `usable_steps` (never the first or the last frame)."""

    from r4r.data.episode import usable_steps

    usable = usable_steps(steps)
    starts = np.linspace(0, steps - 1 - gap, count + 2)[1:-1].round().astype(int)
    return sorted({int(s) for s in starts if s in usable and s + gap in usable})


def estimate(edge: edges.ShiftResult, moved: edges.ShiftResult, config: CheckConfig) -> float:
    """The camera's error estimate (video pixels): the motion shift when its evidence holds,
    else the edge shift."""

    if moved.frames and moved.gain >= config.min_gain:
        return moved.error_px
    return edge.error_px


# The `sync_windows` class of an episode whose arms barely move ("no motion") and whose scene
# cameras' error estimates are all small: nothing to time, and the robot is drawn in place
STILL = "still, drawn in place"


def episode_sync(rows: list[dict], config: CheckConfig) -> tuple[float, bool]:
    """An episode's mean sync `ρ` over its cameras and whether it is flagged: `ρ` below
    `sync_flag`, unless a `sync_windows` row finds it in sync over enough windows or `STILL`."""

    values = [1.0 - r["score"] for r in rows if r["method"] == "sync" and np.isfinite(r["score"])]
    if not values:
        return float("nan"), False
    rho = float(np.mean(values))
    cleared = any(
        r["method"] == "sync_windows"
        and (
            (r.get("detail") == "in sync" and r["confidence"] >= config.sync_windows_min)
            # the arms barely move (no informative window) and the drawn robot sits on the
            # scene cameras' images (`r4r.produce.check_shard`, `still_px`)
            or r.get("detail") == STILL
        )
        for r in rows
    )
    return rho, rho < config.sync_flag and not cleared


# Solid-black / dead camera frame thresholds (matching r4r.checks.integrity.BLACK_GREY)
BLACK_GREY = 12.0
BLACK_STD = 6.0


def episode_video_black(rows: list[dict]) -> bool:
    """Whether any calibrated camera of the episode decoded as solid black."""

    return any(r["method"] == "video_black" and float(r.get("score", 0.0)) > 0 for r in rows)


def episode_frozen(rows: list[dict]) -> bool | None:
    """Whether the episode's arm state is frozen (`r4r.checks.frozen`: the `frozen` row), None
    when it was not checked."""

    found = [r for r in rows if r["method"] == "frozen" and np.isfinite(r["score"])]
    return bool(found[0]["score"] > 0) if found else None


def check_episode(scene: Scene, root: Path, fps: float, config: CheckConfig) -> list[dict]:
    """Rows (`sync` per calibrated camera; `edge`, `motion` and `camera` per scene camera)."""

    from r4r.data.lerobot import keyframes

    views = dict(scene.views)
    if not views:
        return []
    began = time.process_time()
    gap = max(1, round(config.gap * fps))
    starts = moments(len(scene.frames), config.moments, gap)
    if not starts:  # shorter than one frame pair
        return []
    steps = sorted(set(starts) | {s + gap for s in starts})
    decoded = keyframes(root, scene.episode, [int(scene.frames[t]) for t in steps], list(views))
    rows = []
    for name, view in views.items():
        frame = {t: decoded[name][i].permute(1, 2, 0).numpy() for i, t in enumerate(steps)}
        pairs = {t: (t + gap, frame[t], frame[t + gap]) for t in starts}
        base = {"dataset": scene.dataset, "episode": scene.episode, "camera": name}
        base |= {"role": view.role}
        rho, used = sync.check(scene, view, pairs)
        rows.append(base | {"method": "sync", "score": 1.0 - rho, "confidence": used / len(starts)})
        black_frames = sum(
            float(img.mean()) < BLACK_GREY and float(img.std()) < BLACK_STD
            for img in frame.values()
        )
        if frame and black_frames / len(frame) >= 0.5:
            rows.append(
                base
                | {
                    "method": "video_black",
                    "score": 1.0,
                    "confidence": black_frames / len(frame),
                }
            )
        if view.role != "scene":
            continue
        half = starts[::2]
        edge = edges.check(scene, view, {t: frame[t] for t in half}, config.shift)
        moved = motion.check(scene, view, {t: pairs[t] for t in half}, config.shift)
        for method, found in (("edge", edge), ("motion", moved)):
            rows.append(
                base
                | {
                    "method": method,
                    "score": found.error_px,
                    "estimate_px": found.error_px,
                    "confidence": found.gain,
                    "shift_u": found.shift[0],
                    "shift_v": found.shift[1],
                }
            )
        error = estimate(edge, moved, config)
        rows.append(base | {"method": "camera", "score": error, "estimate_px": error})
    seconds = time.process_time() - began
    return [r | {"seconds": seconds} for r in rows]
