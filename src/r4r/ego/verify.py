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
# Focal scales tried by the rotation check
FOCAL_SCALES = np.geomspace(0.4, 2.5, 161)
# A detection is the same hand as a projection when their median joint distance is below this
# fraction of the image width
MATCH_FRACTION = 0.2
HAND_COLOURS = ((255, 80, 80), (80, 160, 255))  # left red, right blue (RGB)
DETECTION_COLOUR = (60, 255, 60)
# Frames kept away from an episode's ends by inner_frames
EDGE_MARGIN = 8


INNER_MARGIN, INNER_MARGIN_MIN = 0.02, 5


def inner_frames(length: int, count: int) -> list[int]:
    """`count` frame indices spread over an episode, away from its first and last frames.

    The stricter of two margins is kept at each end: 2 % of the episode (at least 5 frames) and
    `EDGE_MARGIN` frames (so lag-shifted frames, `fit_lag` ±6, stay inside too); very short
    episodes keep what fits, never the first or last frame.
    """
    margin = max(EDGE_MARGIN, INNER_MARGIN_MIN, round(INNER_MARGIN * length))
    margin = min(margin, (length - 1) // 2)
    if length < 3 or margin < 1:
        return []
    picks = (
        np.linspace(margin, length - 1 - margin, min(count, length - 2 * margin))
        .round()
        .astype(int)
    )
    return sorted(set(picks.tolist()))


def inner(frames: np.ndarray, length: int) -> np.ndarray:
    """Frame indices clipped to the episode's inside (never the first or last frame)."""
    return np.clip(frames, 1, max(length - 2, 1))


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
    keep = np.isfinite(base).any(-1)  # hands with some joints (Aria-like sets lack many)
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


def rotation_tracks(
    first: Sequence[np.ndarray], second: Sequence[np.ndarray]
) -> list[tuple[np.ndarray, np.ndarray] | None]:
    """Tracked points `(uv_first [n, 2], uv_second [n, 2])` of each image pair (None: too few).

    Corners tracked with pyramidal Lucas–Kanade, kept when they agree with one RANSAC homography
    (a rotating camera moves a distant scene by `K R K⁻¹`; moving foreground is rejected).
    """
    out: list[tuple[np.ndarray, np.ndarray] | None] = []
    for a, b in zip(first, second, strict=True):
        ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
        gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
        corners = cv2.goodFeaturesToTrack(ga, 400, 0.01, 8)
        if corners is None or len(corners) < 30:
            out.append(None)
            continue
        moved, status, _ = cv2.calcOpticalFlowPyrLK(ga, gb, corners, None)
        ok = status.ravel() == 1
        if ok.sum() < 30:
            out.append(None)
            continue
        h, inliers = cv2.findHomography(corners[ok], moved[ok], cv2.RANSAC, 1.5)
        if h is None or inliers.sum() < 30:
            out.append(None)
            continue
        keep = inliers.ravel() == 1
        out.append((corners[ok][keep, 0].astype(float), moved[ok][keep, 0].astype(float)))
    return out


def rotation_matrix(tracks: tuple[np.ndarray, np.ndarray], lens: Lens) -> np.ndarray:
    """`camera_second_from_camera_first`: the rotation best mapping the first rays onto the second (Kabsch)."""
    a, _ = lens.unproject(tracks[0])
    b, _ = lens.unproject(tracks[1])
    ok = np.isfinite(a).all(-1) & np.isfinite(b).all(-1)
    u, _, vt = np.linalg.svd(b[ok].T @ a[ok])
    return u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt


def rotation_angle(tracks: tuple[np.ndarray, np.ndarray], lens: Lens) -> float:
    """Angle (rad) of the rotation best mapping the first rays onto the second (Kabsch)."""
    a, _ = lens.unproject(tracks[0])
    b, _ = lens.unproject(tracks[1])
    ok = np.isfinite(a).all(-1) & np.isfinite(b).all(-1)
    u, _, vt = np.linalg.svd(b[ok].T @ a[ok])
    r = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    return float(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))


def focal_from_rotation(
    tracks: Sequence[tuple[np.ndarray, np.ndarray] | None],
    reference: dict[int, np.ndarray],
    lens: Lens,
    scales: np.ndarray = FOCAL_SCALES,
    min_angle: float = np.radians(1.0),
) -> dict:
    """Focal check: the image rotation of frame pairs against an independent rotation angle.

    `tracks`: tracked points of pairs `(f, f + gap)` spread over the episode (`rotation_tracks`);
    `reference[k]`: the reference angle of each pair shifted by `k` frames (gyro `|∫ω dt|` or a
    published camera rotation; angles are frame independent, so no camera-IMU alignment is
    needed). The lag is the `k` whose reference correlates best with the image angles under
    `lens`; then the focal scale `s` (focal `s · f`, centre kept) that minimises the median relative
    angle error over pairs turning more than `min_angle`. Pairs must be chosen without looking at
    either angle (spread frames): picking the fastest reference turns biases the ratio.

    Returns lag, correlation, scale, implied focal, median relative error at `s` and at 1, and the
    pair count. A plausibility check, not a calibration: the Kabsch angle also takes up the parallax
    of a translating head, so near scenes inflate the image angle. On ee4c2f1e (scene 0.2–0.6 m)
    it reads 1.2–1.3× although stereo-triangulated features moved by the published pose (rotation
    and translation, lag 0) land within 0.7–1.5 px with the recorded K; on 22310db8-stereo (far
    scenes) it reads 1.01–1.05. Trust it only on far scenes.
    """
    from dataclasses import replace

    image = np.array([np.nan if t is None else rotation_angle(t, lens) for t in tracks])
    correlation = {}
    for k, ref in reference.items():
        ok = np.isfinite(image) & np.isfinite(ref) & (ref > min_angle)
        correlation[k] = float(np.corrcoef(image[ok], ref[ok])[0, 1]) if ok.sum() >= 5 else np.nan
    if not np.isfinite(list(correlation.values())).any():
        return {"lag": None, "scale": float("nan"), "focal_px": float("nan"), "pairs": 0}
    lag = max((k for k in correlation if np.isfinite(correlation[k])), key=correlation.get)
    ref = reference[lag]
    keep = [
        i
        for i, t in enumerate(tracks)
        if t is not None and np.isfinite(ref[i]) and ref[i] > min_angle
    ]
    costs = []
    for s in scales:
        candidate = replace(lens, fx=lens.fx * s, fy=lens.fy * s)
        rel = [abs(rotation_angle(tracks[i], candidate) - ref[i]) / ref[i] for i in keep]
        costs.append(float(np.median(rel)))
    best = int(np.argmin(costs))
    at_one = int(np.argmin(np.abs(scales - 1.0)))
    return {
        "lag": int(lag),
        "correlation": correlation[lag],
        "scale": float(scales[best]),
        "focal_px": float(lens.fx * scales[best]),
        "median_rel_angle_error_best": costs[best],
        "median_rel_angle_error_given": costs[at_one],
        "pairs": len(keep),
    }


def head_angle(world_from_head: np.ndarray) -> Callable[[int, int], float]:
    """Rotation angle (rad) of the head between frames `i` and `j` (NaN outside or untracked)."""

    def angle(i: int, j: int) -> float:
        if i < 0 or j >= len(world_from_head):
            return float("nan")
        r = world_from_head[i, :3, :3].T @ world_from_head[j, :3, :3]
        return float(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))

    return angle


def gyro_angle(gyro: np.ndarray, times: np.ndarray) -> Callable[[int, int], float]:
    """`|∫ω dt|` (rad, trapezoid) of per-frame angular rates [T, 3] between frames `i` and `j`."""

    def angle(i: int, j: int) -> float:
        if i < 0 or j >= len(gyro):
            return float("nan")
        w = gyro[i : j + 1]
        step = np.diff(times[i : j + 1])[:, None]
        return float(np.linalg.norm(((w[1:] + w[:-1]) / 2 * step).sum(0)))

    return angle


def content_box(images: Sequence[np.ndarray], threshold: int = 24) -> dict[str, int]:
    """First/last rows and columns holding picture (a pixel above `threshold` in any image)."""
    brightest = np.max([image.max(-1) for image in images], 0)
    rows = np.flatnonzero(brightest.max(1) > threshold)
    cols = np.flatnonzero(brightest.max(0) > threshold)
    if len(rows) == 0:
        return {"top": -1, "bottom": -1, "left": -1, "right": -1}
    return {
        "top": int(rows[0]),
        "bottom": int(rows[-1]),
        "left": int(cols[0]),
        "right": int(cols[-1]),
    }


def straight_lines(
    images: Sequence[np.ndarray], lens: Lens, min_length: int = 100, band: float = 2.0,
    k1s: np.ndarray | None = None,
) -> dict:  # fmt: skip
    """Straight-line check of a pinhole lens: per long edge segment (Canny + Hough), the radial
    `k1` (added to the lens's own) that makes its edge pixels straightest after undistortion;
    the median over segments and the corner displacement (px) it implies. A lens whose distortion is
    right has median `k1` ≈ 0 (`error_px`: the corner displacement of that median)."""
    k1s = np.linspace(-0.3, 0.3, 61) if k1s is None else k1s
    found = []
    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 60, 160)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 360, 60, minLineLength=min_length, maxLineGap=4)
        ys, xs = np.nonzero(edges)
        pts = np.stack([xs, ys], 1).astype(float)
        for x0, y0, x1, y1 in ([] if lines is None else lines[:, 0]):
            a, b = np.array([x0, y0], float), np.array([x1, y1], float)
            d = (b - a) / np.linalg.norm(b - a)
            rel = pts - a
            along = rel @ d
            across = rel @ np.array([-d[1], d[0]])
            keep = (np.abs(across) < band) & (along > 0) & (along < np.linalg.norm(b - a))
            if keep.sum() < min_length * 0.6:
                continue
            seg = pts[keep]
            costs = []
            for k in k1s:
                mx = (seg[:, 0] - lens.cx) / lens.fx
                my = (seg[:, 1] - lens.cy) / lens.fy
                r2 = mx * mx + my * my
                # undistort approximately: divide by the added radial factor (small k)
                s = 1 + k * r2
                u = np.stack([mx / s, my / s], 1)
                u = u - u.mean(0)
                _, _, vt = np.linalg.svd(u, full_matrices=False)
                t, n = u @ vt[0], u @ vt[1]
                length = float(np.ptp(t))
                c2 = np.polyfit(t, n, 2)[0]
                costs.append(abs(c2) * length)  # sagitta / length (x4): scale free
            found.append(float(k1s[int(np.argmin(costs))]))
    if not found:
        return {"segments": 0, "k1_median": None, "error_px": None}
    k1 = float(np.median(found))
    corner = np.hypot(max(lens.cx, lens.width - 1 - lens.cx) / lens.fx, max(lens.cy, lens.height - 1 - lens.cy) / lens.fy)
    return {
        "segments": len(found),
        "k1_median": k1,
        "k1_iqr": [float(np.percentile(found, 25)), float(np.percentile(found, 75))],
        "error_px": float(abs(k1) * corner**3 * lens.fx),
    }
