"""Second-stage sync check on a flagged episode: a windowed state/video time offset (after
SyncHeC, arXiv 2611.02999, which estimates the offset on frames where the joints move fast).

Signal per wrist camera (it rides the arm, so its motion is the joint state's motion seen in
the image), at `rate` Hz: the measured image change `m(t) = mean |g_t − g_{t+1}|` of blurred
grey frames and the predicted camera motion `p(t)` between the poses at `t` and `t + 1`
(`r4r.checks.sync.camera_motion`). In windows of `window` s (step `step` s), for each shift `d`
within ±`reach` s, the score is the Pearson correlation of `log m(t)` with `log p(t + d)` over
the window's samples whose predicted motion `p(t + d)` is above `speed` (fast joints only),
averaged over the wrist cameras with at least `min_fast` such samples. Each informative window
gives its best `d`.

The episode is

- `in sync`: at least `agree` of its informative windows within `tolerance` s of the most common
  offset `d*`, and `|d*| <= tolerance`;
- `offset`: the same agreement at a larger `d*` (re-timing would fix it);
- `jumps`: windows agree in runs of 3 or more at two or more levels (frame drops);
- `no fit`: no offset explains the video (the state stream does not belong to it);
- `no motion`: fewer than 4 informative windows.

Scene cameras (`WindowConfig.scene`, used only when the episode has no wrist camera): the
predicted signal is the drawn robot's change between samples, the area of `S_t ⊕ S_{t+1}` (the
silhouettes, `r4r.checks.render.silhouette`) as a share of the image, and the measured one the
image change inside the drawn robot's region around the sample (the silhouettes of the samples
within `reach` of it, dilated), so people walking in the background do not enter it. On
ActionNet's GR1 head camera (its only camera; priors/onboarding/fourier__gr1t1.md, "Video/state
lag"), with `step` 0.75 s and `agree` 0.7: 15 of the 18 pilot episodes the whole-episode check
flagged are `in sync` over 11-30 windows, and none of 36 episodes drawn over another episode's
video (24 of the same task) is (their best share at one offset 0.26-0.58); the image change over
the whole frame instead of the region clears 1 of the 18.

`r4r check --sync-windows` runs it on flagged episodes only and clears the flag of an episode
`in sync` over at least `CheckConfig.sync_windows_min` windows (`episode_sync`). On 41 AgiBot
G1/G2 flagged episodes, no episode was `offset` (±1 s, nor ±5 s); 25-28 % of the flagged hours
were `in sync`; every one of 20 unflagged episodes was `in sync` (docs/verification.md).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

from r4r.checks.sync import camera_motion

if TYPE_CHECKING:
    from pathlib import Path

    from r4r.checks.scene import Scene


@dataclass(frozen=True, slots=True, kw_only=True)
class WindowConfig:
    rate: float = 10.0  # samples per second
    window: float = 3.0  # seconds
    step: float = 1.5
    reach: float = 1.0  # shifts searched, seconds either way
    speed: float = 0.01  # predicted camera motion per sample (~6 deg/s at 10 Hz)
    min_fast: int = 8  # fast samples a camera needs in a window
    agree: float = 0.4  # share of windows at the common offset
    tolerance: float = 0.15  # seconds
    width: int = 80  # working image width (pixels)
    chunk: int = 120  # frames decoded at once
    # Scene cameras when the episode has no wrist camera (a humanoid's head camera, ActionNet):
    # the drawn robot's change instead of the camera's motion (module doc, "Scene cameras")
    scene: bool = False
    scene_width: int = 160  # working width of the scene signal (pixels)
    scene_speed: float = 0.002  # drawn-robot change per sample (share of the image's pixels)
    scene_dilate: int = 7  # the drawn robot's region grown by this (pixels at `scene_width`)


def _grey(image: np.ndarray, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    small = cv2.resize(image, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0).astype(np.float32)


def signals(
    scene: Scene, root: Path, fps: float, config: WindowConfig
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per wrist camera, the measured and predicted motion per sample (`[N]` each)."""

    from r4r.data.episode import usable_steps
    from r4r.data.lerobot import keyframes

    every = max(1, round(fps / config.rate))
    usable = usable_steps(len(scene.frames))
    steps = np.arange(usable.start, usable.stop, every)
    names = [n for n, v in scene.views.items() if v.role == "wrist"]
    if not names and config.scene:
        names = [n for n, v in scene.views.items() if v.role == "scene"]
        if names and len(steps) >= 2:
            return {n: _scene_signal(scene, root, n, steps, config) for n in names}
    if not names or len(steps) < 2:
        return {}
    greys: dict[str, list[np.ndarray]] = {n: [] for n in names}
    for k in range(0, len(steps), config.chunk):
        part = steps[k : k + config.chunk]
        decoded = keyframes(root, scene.episode, [int(scene.frames[t]) for t in part], names)
        for n in names:
            greys[n] += [
                _grey(decoded[n][i].permute(1, 2, 0).numpy(), config.width)
                for i in range(len(part))
            ]
    out = {}
    for n in names:
        g = np.stack(greys[n])
        view = scene.views[n]
        pairs = itertools.pairwise(steps)
        predicted = np.array([camera_motion(view, int(a), int(b)) for a, b in pairs])
        out[n] = (np.mean(np.abs(g[1:] - g[:-1]), axis=(1, 2)), predicted)
    return out


def _scene_signal(
    scene: Scene, root: Path, name: str, steps: np.ndarray, config: WindowConfig
) -> tuple[np.ndarray, np.ndarray]:
    """A scene camera's measured change inside the drawn robot's region and the drawn robot's
    change (share of the image's pixels), per sample pair (`[N - 1]` each)."""

    from r4r.checks.render import silhouette
    from r4r.data.lerobot import keyframes

    view = scene.views[name]
    greys, masks = [], []
    kernel = np.ones((config.scene_dilate, config.scene_dilate), np.uint8)
    for k in range(0, len(steps), config.chunk):
        part = steps[k : k + config.chunk]
        decoded = keyframes(root, scene.episode, [int(scene.frames[t]) for t in part], [name])
        for i, t in enumerate(part):
            image = decoded[name][i].permute(1, 2, 0).numpy()
            grey = _grey(image, config.scene_width)
            greys.append(grey)
            scale = config.scene_width / image.shape[1]
            masks.append(silhouette(scene, view, int(t), scale, grey.shape) > 0)
    reach = round(config.reach * config.rate)
    predicted = np.array([np.count_nonzero(a ^ b) for a, b in itertools.pairwise(masks)])
    # as a share of the image, rescaled so that `scene_speed` lands on `speed` (the threshold
    # `windows` applies; the correlation of logs does not depend on the scale)
    predicted = predicted / masks[0].size * (config.speed / config.scene_speed)
    measured = np.zeros(len(predicted))
    for i in range(len(predicted)):
        near = np.any(masks[max(0, i - reach) : i + reach + 2], axis=0).astype(np.uint8)
        region = cv2.dilate(near, kernel) > 0
        if np.count_nonzero(region) >= 20:
            measured[i] = float(np.mean(np.abs(greys[i + 1] - greys[i])[region]))
    return measured, predicted


def windows(found: dict[str, tuple[np.ndarray, np.ndarray]], config: WindowConfig) -> list[dict]:
    """Per window: start (s) and, when informative, the best offset `dt` (s; the state at
    `t + dt` explains the image at `t`), its score and the score at 0."""

    if not found:
        return []
    n = min(len(m) for m, _ in found.values())
    win, step = round(config.window * config.rate), round(config.step * config.rate)
    reach = round(config.reach * config.rate)
    shifts = np.arange(-reach, reach + 1)
    out = []
    for start in range(reach, max(reach + 1, n - win - reach + 1), step):
        idx = np.arange(start, min(start + win, n - reach))
        if len(idx) < win // 2:
            break
        curves = []
        for m, p in found.values():
            if np.sum(p[idx] > config.speed) < config.min_fast:
                continue
            curve = np.full(len(shifts), np.nan)
            for j, d in enumerate(shifts):
                q = p[idx + d]
                keep = q > config.speed
                if (
                    keep.sum() >= config.min_fast
                    and np.ptp(m[idx][keep]) > 0
                    and np.ptp(q[keep]) > 0
                ):
                    curve[j] = np.corrcoef(np.log(m[idx][keep] + 1e-3), np.log(q[keep]))[0, 1]
            if np.isfinite(curve).any():
                curves.append(curve)
        row: dict = {"start": start / config.rate}
        if curves:
            score = np.nanmean(np.array(curves), axis=0)
            best = int(np.nanargmax(score))
            row |= {
                "dt": float(shifts[best] / config.rate),
                "score": float(score[best]),
                "at_zero": float(score[reach]) if np.isfinite(score[reach]) else None,
            }
        out.append(row)
    return out


def _wrists(scene: Scene) -> bool:
    return any(v.role == "wrist" for v in scene.views.values())


def classify(rows: list[dict], config: WindowConfig) -> tuple[str, float, int]:
    """The episode's class (module doc), its common offset (s) and its informative windows."""

    dts = np.array([r["dt"] for r in rows if "dt" in r])
    if len(dts) < 4:
        return "no motion", 0.0, len(dts)
    tol = config.tolerance + 1e-9
    levels = np.round(np.arange(-config.reach, config.reach + 1e-9, 1 / config.rate), 6)
    shares = [float(np.mean(np.abs(dts - d) <= tol)) for d in levels]
    level = levels[int(np.argmax(shares))]
    common = float(np.median(dts[np.abs(dts - level) <= tol]))  # the windows' own offsets
    if max(shares) >= config.agree:
        return ("in sync" if abs(common) <= tol else "offset"), common, len(dts)
    runs, start = [], 0
    for i in range(1, len(dts) + 1):
        if i == len(dts) or abs(dts[i] - dts[i - 1]) > tol:
            if i - start >= 3:
                runs.append((i - start, round(float(np.median(dts[start:i])), 1)))
            start = i
    covered = sum(length for length, _ in runs) / len(dts)
    if covered >= 0.5 and len({level for _, level in runs}) >= 2:
        return "jumps", common, len(dts)
    return "no fit", common, len(dts)


def check(scene: Scene, root: Path, fps: float, config: WindowConfig | None = None) -> dict:
    """The `sync_windows` row of an episode (`r4r.checks.eval.COLUMNS`): `detail` the class,
    `score` the common offset (s), `confidence` the informative windows."""

    import time

    config = config or WindowConfig()
    began = time.process_time()
    rows = windows(signals(scene, root, fps, config), config)
    kind, common, informative = classify(rows, config)
    return {
        "dataset": scene.dataset,
        "episode": scene.episode,
        "camera": "",
        "role": "scene" if config.scene and not _wrists(scene) else "wrist",
        "method": "sync_windows",
        "detail": kind,
        "score": common,
        "confidence": float(informative),
        "seconds": time.process_time() - began,
    }
