"""Head attitude from inertial data, for orientation-only head poses (docs/ego-spec.md).

- `mahony`: a 6-axis complementary (Mahony) filter: gyro integration with the accelerometer's
  gravity pulling roll and pitch back; yaw is relative (no magnetometer) and drifts with the gyro
  bias. Returns `world_from_imu` with z up; the episode frame then zeroes the yaw at the first frame.
- `nearest`: per video frame, the nearest real sample (never interpolated, docs/ego-spec.md Time).
- `fit_lag`: the IMU-vs-video lag from the image rotation about the optical axis (roll: free of
  the parallax a moving head adds to the other two axes), against the gyro.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

GRAVITY = 9.80665
UP = np.array([0.0, 0.0, 1.0])


def exp_so3(w: np.ndarray) -> np.ndarray:
    """Rotation matrix of a rotation vector [3]."""
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3)
    k = w / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * kx + (1 - np.cos(theta)) * kx @ kx


def log_so3(r: np.ndarray) -> np.ndarray:
    """Rotation vector [3] of a rotation matrix."""
    theta = float(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
    if theta < 1e-9:
        return np.zeros(3)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return theta / (2 * np.sin(theta)) * v


def tilt(up_in_imu: np.ndarray) -> np.ndarray:
    """`world_from_imu` (yaw 0) that maps the measured up direction onto world z."""
    up = up_in_imu / np.linalg.norm(up_in_imu)
    axis = np.cross(up, UP)
    s, c = float(np.linalg.norm(axis)), float(up @ UP)
    return exp_so3(axis / s * np.arctan2(s, c)) if s > 1e-9 else np.eye(3) if c > 0 else np.diag([1.0, -1, -1])


def mahony(
    t: np.ndarray, specific_force: np.ndarray, gyro: np.ndarray, kp: float = 1.0,
    gate: float = 2.0, init: int = 10,
) -> np.ndarray:  # fmt: skip
    """`world_from_imu` [N, 3, 3] (z up) of 6-axis samples: times [N] (s), specific force [N, 3]
    (m/s², +g up at rest), angular rate [N, 3] (rad/s). Initial tilt from the first `init` samples;
    the accelerometer corrects only while its norm is within `gate` m/s² of g."""
    r = tilt(specific_force[:init].mean(0))
    out = np.empty((len(t), 3, 3))
    out[0] = r
    for i in range(1, len(t)):
        a = specific_force[i]
        norm = float(np.linalg.norm(a))
        correction = np.cross(a / norm, r.T @ UP) if abs(norm - GRAVITY) < gate else 0.0
        w = (gyro[i] + gyro[i - 1]) / 2 + kp * correction
        r = r @ exp_so3(w * (t[i] - t[i - 1]))
        u, _, vt = np.linalg.svd(r)
        out[i] = r = u @ vt
    return out


def nearest(sample_times: np.ndarray, query: np.ndarray, max_gap: float) -> tuple[np.ndarray, np.ndarray]:
    """Index of the nearest sample of each query time and whether it is within `max_gap` s."""
    j = np.clip(np.searchsorted(sample_times, query), 1, len(sample_times) - 1)
    j = np.where(np.abs(sample_times[j - 1] - query) <= np.abs(sample_times[j] - query), j - 1, j)
    return j, np.abs(sample_times[j] - query) <= max_gap


def roll_series(
    world_from_camera_at: Sequence[np.ndarray], pairs: Sequence[tuple[int, int]]
) -> np.ndarray:  # pragma: no cover (thin)
    """Optical-axis rotation (rad) of each pair from camera attitudes."""
    return np.array([log_so3(world_from_camera_at[j].T @ world_from_camera_at[i])[2] for i, j in pairs])


def fit_lag(image_roll: np.ndarray, imu_roll_at: dict[int, np.ndarray], min_pairs: int = 20,
            min_corr: float = 0.8) -> dict:  # fmt: skip
    """The lag (frames) whose IMU roll series best correlates with the image's.

    `image_roll`: optical-axis rotation of frame pairs measured in the image (NaN: no tracks);
    `imu_roll_at[k]`: the same pairs from the IMU shifted by `k` frames. Confident when at least
    `min_pairs` pairs and the best correlation ≥ `min_corr`; else `lag` None (not guessed).
    """
    corr = {}
    for k, ref in imu_roll_at.items():
        ok = np.isfinite(image_roll) & np.isfinite(ref)
        corr[k] = float(np.corrcoef(image_roll[ok], ref[ok])[0, 1]) if ok.sum() >= min_pairs else np.nan
    good = {k: c for k, c in corr.items() if np.isfinite(c)}
    if not good:
        return {"lag": None, "corr": None, "pairs": int(np.isfinite(image_roll).sum())}
    best = max(good, key=good.get)
    sub = best
    if best - 1 in good and best + 1 in good:  # parabola through the peak: sub-frame lag
        a, b, c = good[best - 1], good[best], good[best + 1]
        den = a - 2 * b + c
        sub = best + (0.5 * (a - c) / den if den < 0 else 0.0)
    return {
        "lag": float(sub) if good[best] >= min_corr else None,
        "corr": round(good[best], 3),
        "pairs": int(np.isfinite(image_roll).sum()),
    }


LAGS = range(-10, 7)  # frames searched for an IMU-vs-video lag


def video_lag(
    images: dict[int, np.ndarray], lens, imu_roll, gap: int = 6, step: int = 8,  # noqa: ANN001
    lags: Sequence[int] = LAGS,
) -> dict:  # fmt: skip
    """`fit_lag` on decoded frames `images` (frame index -> RGB): pairs `(i, i + gap)` every `step`
    frames; `imu_roll(i, j, k)` the IMU's optical-axis rotation (rad) from frame i to j shifted by
    k frames (NaN outside its data). Image roll: Kabsch rotation of tracked features (`verify`)."""
    from r4r.ego import verify

    pairs = [(i, i + gap) for i in sorted(images)[::step] if i + gap in images]
    tracks = verify.rotation_tracks([images[i] for i, _ in pairs], [images[j] for _, j in pairs])
    image = np.array([
        np.nan if t is None else log_so3(verify.rotation_matrix(t, lens))[2] for t in tracks
    ])  # fmt: skip
    reference = {k: np.array([imu_roll(i, j, k) for i, j in pairs]) for k in lags}
    return fit_lag(image, reference)


def rate_roll(sample_times: np.ndarray, gyro_camera: np.ndarray, frame_times: np.ndarray, fps: float):  # noqa: ANN201
    """`imu_roll` of a full-rate gyro already in the camera frame: `sample_times` [N] (s), angular
    rates [N, 3] (rad/s), video `frame_times` [T] (s, same clock): `−∫ω_z dt` (trapezoid over the
    samples) from frame i's time + k/fps to frame j's (NaN outside the samples)."""
    w = gyro_camera[:, 2]
    integral = np.concatenate([[0.0], np.cumsum((w[1:] + w[:-1]) / 2 * np.diff(sample_times))])

    def roll(i: int, j: int, k: float) -> float:
        a, b = frame_times[i] + k / fps, frame_times[j] + k / fps
        if a < sample_times[0] or b > sample_times[-1]:
            return float("nan")
        return float(-(np.interp(b, sample_times, integral) - np.interp(a, sample_times, integral)))

    return roll


def gyro_rotation(gyro_camera: np.ndarray, times: np.ndarray):  # noqa: ANN201
    """`imu_rotation(i, j, k)`: `−∫ω dt` [3] (rad, small-angle) of per-frame angular rates in the
    camera frame [T, 3] (rad/s) at frame times [T], from frame i + k to j + k (NaN outside)."""

    def rotation(i: int, j: int, k: int) -> np.ndarray:
        a, b = i + k, j + k
        if a < 0 or b >= len(times):
            return np.full(3, np.nan)
        w = gyro_camera[a : b + 1]
        return -np.sum((w[1:] + w[:-1]) / 2 * np.diff(times[a : b + 1])[:, None], 0)

    return rotation


def axis_agreement(image_xy: np.ndarray, imu_xy: np.ndarray, min_pairs: int = 20, min_corr: float = 0.3) -> dict:
    """Is the camera's assumed roll about its optical axis right, or off by 180°? `image_xy` [n, 2]:
    the x/y (pitch/yaw) components of the image rotation of frame pairs; `imu_xy` [n, 2]: the same
    from the IMU mapped to the camera. Rz(180) negates x and y but keeps z (so the roll-based lag
    fit cannot tell): correlation ≥ `min_corr`: as assumed; ≤ −`min_corr`: flipped; else None."""
    ok = np.isfinite(image_xy).all(1) & np.isfinite(imu_xy).all(1)
    if ok.sum() < min_pairs:
        return {"flipped": None, "corr": None, "pairs": int(ok.sum())}
    corr = float(np.corrcoef(image_xy[ok].ravel(), imu_xy[ok].ravel())[0, 1])
    flipped = None if not np.isfinite(corr) or abs(corr) < min_corr else corr < 0
    return {"flipped": flipped, "corr": round(corr, 3), "pairs": int(ok.sum())}


def landscape_check(images: dict[int, np.ndarray], lens, imu_rotation, lag: int, gap: int = 6,  # noqa: ANN001
                    step: int = 8) -> dict:  # fmt: skip
    """`axis_agreement` of the image rotation (Kabsch on tracked features, `verify`) and
    `imu_rotation(i, j, lag)` on pairs `(i, i + gap)` every `step` decoded frames."""
    from r4r.ego import verify

    pairs = [(i, i + gap) for i in sorted(images)[::step] if i + gap in images]
    tracks = verify.rotation_tracks([images[i] for i, _ in pairs], [images[j] for _, j in pairs])
    image = np.array([np.full(3, np.nan) if t is None else log_so3(verify.rotation_matrix(t, lens)) for t in tracks])
    imu = np.array([imu_rotation(i, j, lag) for i, j in pairs]).reshape(-1, 3)
    if not len(image):
        return {"flipped": None, "corr": None, "pairs": 0}
    return axis_agreement(image[:, :2], imu[:, :2])


def gyro_roll(gyro_camera: np.ndarray, times: np.ndarray):  # noqa: ANN201
    """`imu_roll` of per-frame angular rates already in the camera frame [T, 3] (rad/s) at frame
    times [T]: `−∫ω_z dt` (trapezoid) from frame i + k to j + k."""

    def roll(i: int, j: int, k: int) -> float:
        a, b = i + k, j + k
        if a < 0 or b >= len(times):
            return float("nan")
        w = gyro_camera[a : b + 1, 2]
        return float(-np.sum((w[1:] + w[:-1]) / 2 * np.diff(times[a : b + 1])))

    return roll
