"""Checks of an egocentric conversion: overlays, 2D hand error and lag, head trajectory, intrinsics.

Frames are chosen inside the episode, never the first or last. The 2D reference is MediaPipe's hand
landmarker (optional dependency, `HandDetector`), whose 21 landmarks share the OpenPose order; a
projected hand is matched to the nearest detection (handedness from the image is not trusted on
egocentric views).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from r4r.ego.hands import EDGES

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from r4r.ego.lens import Lens

# Human head limits (a walking or turning person; jumps beyond these are tracking faults)
MAX_SPEED = 3.0  # m/s
MAX_ACCEL = 30.0  # m/s²
MAX_ANGULAR = 12.0  # rad/s
JUMP = 0.25  # m in one frame
# A detection is the same hand as a projection when their median joint distance is below this
# fraction of the image width
MATCH_FRACTION = 0.2
HAND_COLOURS = ((255, 80, 80), (80, 160, 255))  # left red, right blue (RGB)
DETECTION_COLOUR = (60, 255, 60)


INNER_MARGIN, INNER_MARGIN_MIN = 0.02, 5


def inner_frames(length: int, count: int) -> list[int]:
    """`count` frame indices spread over an episode, away from its first and last frames.

    A margin of 2 % of the episode (at least 5 frames, so a lag shift of a few frames never lands
    on an end frame either) is kept at each end; very short episodes keep one frame.
    """
    margin = max(INNER_MARGIN_MIN, round(INNER_MARGIN * length))
    margin = min(margin, (length - 1) // 2)
    if length < 3 or margin < 1:
        return []
    picks = (
        np.linspace(margin, length - 1 - margin, min(count, length - 2 * margin))
        .round()
        .astype(int)
    )
    return sorted(set(picks.tolist()))


def project_hands(lens: Lens, joints: np.ndarray) -> np.ndarray:
    """Pixels [..., 21, 2] of camera-frame joints [..., 21, 3] (NaN where unknown or invalid)."""
    uv, _ = lens.project(np.nan_to_num(joints, nan=0.0))
    return np.where(np.isfinite(joints).all(-1)[..., None], uv, np.nan)


def draw(
    image: np.ndarray, hands_uv: np.ndarray, detections: np.ndarray | None = None, label: str = ""
) -> np.ndarray:
    """Image with projected hands [2, 21, 2] (left red, right blue) and detections [n, 21, 2] (green)."""
    out = np.ascontiguousarray(image.copy())
    groups = [(hands_uv[s], HAND_COLOURS[s]) for s in range(len(hands_uv))]
    if detections is not None:
        groups += [(d, DETECTION_COLOUR) for d in detections]
    for points, colour in groups:
        for a, b in EDGES:
            if np.isfinite(points[[a, b]]).all():
                cv2.line(out, _pt(points[a]), _pt(points[b]), colour, 1, cv2.LINE_AA)
        for p in points:
            if np.isfinite(p).all():
                cv2.circle(out, _pt(p), 2, colour, -1, cv2.LINE_AA)
    if label:
        cv2.putText(
            out, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA
        )
    return out


def _pt(p: np.ndarray) -> tuple[int, int]:
    return int(round(float(p[0]))), int(round(float(p[1])))


def save(path: Path, images: Sequence[np.ndarray], columns: int = 3) -> None:
    """A grid of RGB images to a PNG."""
    h = max(i.shape[0] for i in images)
    w = max(i.shape[1] for i in images)
    padded = [
        cv2.copyMakeBorder(i, 0, h - i.shape[0], 0, w - i.shape[1], cv2.BORDER_CONSTANT)
        for i in images
    ]
    while len(padded) % columns:
        padded.append(np.zeros_like(padded[0]))
    rows = [np.concatenate(padded[r : r + columns], 1) for r in range(0, len(padded), columns)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))


class HandDetector:
    """MediaPipe hand landmarker (IMAGE mode): 21 landmarks per hand in pixels."""

    def __init__(self, model: Path, upscale: float = 2.0, hands: int = 4) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=hands,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._upscale = upscale

    def close(self) -> None:
        """Release the landmarker (before interpreter shutdown)."""
        self._landmarker.close()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Detected hands [n, 21, 2] in pixels of `image`."""
        import mediapipe as mp

        h, w = image.shape[:2]
        big = cv2.resize(
            image, None, fx=self._upscale, fy=self._upscale, interpolation=cv2.INTER_CUBIC
        )
        result = self._landmarker.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(big))
        )
        hands = [np.array([[p.x * w, p.y * h] for p in hand]) for hand in result.hand_landmarks]
        return np.stack(hands) if hands else np.zeros((0, 21, 2))


def match(projected: np.ndarray, detections: np.ndarray, width: int) -> np.ndarray:
    """Index [2] of the detection [n, 21, 2] matching each projected hand [2, 21, 2], -1 for none.

    Nearest by median joint distance, below `MATCH_FRACTION · width`; one detection per hand.
    """
    out = np.full(len(projected), -1)
    if len(detections) == 0 or not np.isfinite(projected).any():
        return out
    distance = np.linalg.norm(projected[:, None] - detections[None], axis=-1)  # [2, n, 21]
    finite = np.isfinite(distance)
    median = np.full(distance.shape[:2], np.inf)
    some = finite.any(-1)
    median[some] = np.nanmedian(distance[some], -1)
    used: set[int] = set()
    for side in np.argsort(median.min(1)):
        best = int(np.argmin(median[side]))
        if median[side, best] < MATCH_FRACTION * width and best not in used:
            used.add(best)
            out[side] = best
    return out


def match_errors(projected: np.ndarray, detections: np.ndarray, width: int) -> np.ndarray:
    """Per-joint pixel errors [2, 21] of projected hands against their matched detection (NaN: none)."""
    out = np.full(projected.shape[:2], np.nan)
    for side, index in enumerate(match(projected, detections, width)):
        if index >= 0:
            out[side] = np.linalg.norm(projected[side] - detections[index], axis=-1)
    return out


@dataclass(frozen=True, slots=True)
class LagFit:
    """Median 2D error per frame offset of the hand stream; `best` minimises it."""

    offsets: tuple[int, ...]
    median_px: tuple[float, ...]
    best: int
    confident: bool


def fit_lag(
    project_at: Callable[[np.ndarray], np.ndarray],
    frames: np.ndarray,
    detections: Sequence[np.ndarray],
    width: int,
    offsets: Sequence[int] = tuple(range(-6, 7)),
) -> LagFit:
    """The frame offset `k` that best aligns hands of frame `f + k` with the image of frame `f`.

    `project_at(frames)` gives projected hands [F, 2, 21, 2]. Matched joints of every offset are
    scored on the same (hand, frame) pairs, those matched at offset 0. The fit is confident when the
    best offset beats offset 0 by more than 5 % or is offset 0 with both neighbours ≥ 5 % worse.
    """
    base = np.stack(
        [match_errors(p, d, width) for p, d in zip(project_at(frames), detections, strict=True)]
    )
    keep = np.isfinite(base).all(-1)
    medians = []
    for k in offsets:
        errors = np.stack(
            [
                match_errors(p, d, width)
                for p, d in zip(project_at(frames + k), detections, strict=True)
            ]
        )
        medians.append(float(np.nanmedian(errors[keep])) if keep.any() else float("nan"))
    values = np.array(medians)
    if not np.isfinite(values).any():  # no hand matched a detection: nothing to fit
        return LagFit(tuple(offsets), tuple(medians), 0, False)
    best = int(np.nanargmin(values))
    zero = list(offsets).index(0)
    if offsets[best] == 0:
        neighbours = values[[max(zero - 1, 0), min(zero + 1, len(values) - 1)]]
        confident = bool((neighbours >= 1.05 * values[zero]).all())
    else:
        confident = bool(values[best] < 0.95 * values[zero])
    return LagFit(tuple(offsets), tuple(medians), int(offsets[best]), confident)


def self_calibrate(points: np.ndarray, pixels: np.ndarray) -> dict[str, float]:
    """Pinhole `fx fy cx cy` that best maps camera-frame points [N, 3] to pixels [N, 2] (linear LS).

    `u = fx · x/z + cx`, `v = fy · y/z + cy`, solved per axis; the published 3D and a 2D detector
    give a lens estimate (`self` calibration) and show whether an offset is a principal point,
    focal or timing problem. Residual median in pixels.
    """
    ok = np.isfinite(points).all(-1) & np.isfinite(pixels).all(-1) & (points[:, 2] > 0)
    if ok.sum() < 8:
        return {
            "fx": float("nan"),
            "fy": float("nan"),
            "cx": float("nan"),
            "cy": float("nan"),
            "median_px": float("nan"),
            "n": int(ok.sum()),
        }
    p, uv = points[ok], pixels[ok]
    out = {}
    residuals = []
    for axis, (f, c) in enumerate((("fx", "cx"), ("fy", "cy"))):
        a = np.stack([p[:, axis] / p[:, 2], np.ones(len(p))], 1)
        solution, *_ = np.linalg.lstsq(a, uv[:, axis], rcond=None)
        out[f], out[c] = float(solution[0]), float(solution[1])
        residuals.append(a @ solution - uv[:, axis])
    out["median_px"] = float(np.median(np.hypot(*residuals)))
    out["n"] = int(ok.sum())
    return out


def self_calibrate_square(points: np.ndarray, pixels: np.ndarray) -> dict[str, float]:
    """`self_calibrate` with square pixels (`fx = fy`): one focal and the principal point.

    Better conditioned when the points cover a small part of the image (hands low in a
    head-camera view), where a free `fy` absorbs depth errors.
    """
    ok = np.isfinite(points).all(-1) & np.isfinite(pixels).all(-1) & (points[:, 2] > 0)
    nan = float("nan")
    if ok.sum() < 8:
        return {"fx": nan, "fy": nan, "cx": nan, "cy": nan, "median_px": nan, "n": int(ok.sum())}
    p, uv = points[ok], pixels[ok]
    n = len(p)
    a = np.zeros((2 * n, 3))
    a[0::2, 0], a[0::2, 1] = p[:, 0] / p[:, 2], 1.0
    a[1::2, 0], a[1::2, 2] = p[:, 1] / p[:, 2], 1.0
    solution, *_ = np.linalg.lstsq(a, uv.ravel(), rcond=None)
    residual = (a @ solution - uv.ravel()).reshape(n, 2)
    f, cx, cy = (float(v) for v in solution)
    return {
        "fx": f,
        "fy": f,
        "cx": cx,
        "cy": cy,
        "median_px": float(np.median(np.linalg.norm(residual, axis=-1))),
        "n": n,
    }


def trajectory(episode_from_head: np.ndarray, fps: float) -> dict[str, float]:
    """Head trajectory sanity: speed, acceleration, angular speed, jumps, height range, tracked share."""
    ok = np.isfinite(episode_from_head).all((-1, -2))
    p = episode_from_head[:, :3, 3]
    r = episode_from_head[:, :3, :3]
    both = ok[1:] & ok[:-1]
    step = np.linalg.norm(np.diff(p, axis=0), axis=-1)[both]
    speed = step * fps
    rel = np.einsum("tji,tjk->tik", r[:-1], r[1:])[both]
    angle = np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)) * fps
    triple = ok[2:] & ok[1:-1] & ok[:-2]
    accel = np.linalg.norm(p[2:] - 2 * p[1:-1] + p[:-2], axis=-1)[triple] * fps * fps
    pct = lambda v, q: float(np.percentile(v, q)) if len(v) else float("nan")  # noqa: E731
    out = {
        "tracked": float(ok.mean()),
        "speed_p50": pct(speed, 50),
        "speed_p99": pct(speed, 99),
        "speed_max": pct(speed, 100),
        "accel_p99": pct(accel, 99),
        "angular_p99": pct(angle, 99),
        "angular_max": pct(angle, 100),
        "jumps": int((step > JUMP).sum()),
        "height_range": pct(p[ok, 2], 100) - pct(p[ok, 2], 0) if ok.any() else float("nan"),
        "path_m": float(step.sum()),
    }
    out["ok"] = bool(
        out["speed_p99"] < MAX_SPEED
        and out["accel_p99"] < MAX_ACCEL
        and out["angular_p99"] < MAX_ANGULAR
        and out["jumps"] == 0
    )
    return out


def intrinsics(lens: Lens) -> dict[str, float]:
    """Field of view (deg) and principal-point offset (fraction of the image) of a lens."""
    fov = lens.fov_deg()
    offset = max(
        abs(lens.cx - (lens.width - 1) / 2) / lens.width,
        abs(lens.cy - (lens.height - 1) / 2) / lens.height,
    )
    return {
        "fov_h": fov["h"],
        "fov_v": fov["v"],
        "fov_d": fov["d"],
        "principal_offset": float(offset),
        "ok": bool(offset < 0.1),
    }
