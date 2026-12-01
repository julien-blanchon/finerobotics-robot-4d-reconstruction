"""HubEgo-100K: a head-worn phone, lens from the per-device diagonal field of view (reports/g1.md).

- Video `ego` 512×288 from the phone's 1920×1080 landscape stream (99 % ultra-wide). iOS and
  Android correct the ultra-wide's distortion in video by default, so the delivered image is
  treated as a pinhole without distortion.
- Intrinsics: `source/fov_diag_deg` per episode (constant per device model and lens), read as the
  diagonal field of view of the delivered 16:9 frame: `f = ½ · hypot(W, H) / tan(fov/2)`, square
  pixels, centred principal point. Source `spec` (a device field of view, not a calibration);
  `samples` checks it against the phone gyro (`verify.focal_from_gyro`).
- No head pose (only the phone IMU: accel + gyro in the phone's sensor frame), no hands: those stay
  NaN.
- Time: `publisher.observation.capture_time_s` is each row's capture time (stream-copied video
  keeps real time, gaps included); the IMU is interpolated at it.
"""

from __future__ import annotations

import numpy as np

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.hands import unify
from r4r.ego.lens import Lens
from r4r.ego.source import Root, column, episode_meta, episode_rows, info

KEY = "ego"
COLUMNS = ("publisher.observation.imu", "publisher.observation.capture_time_s")


def fov_lens(fov_diag_deg: float, width: int, height: int) -> Lens:
    """Centred square-pixel pinhole whose diagonal field of view is `fov_diag_deg`."""
    f = 0.5 * np.hypot(width, height) / np.tan(np.radians(fov_diag_deg) / 2)
    return Lens(
        model="pinhole",
        fx=f,
        fy=f,
        cx=(width - 1) / 2,
        cy=(height - 1) / 2,
        coeffs=(0.0, 0.0, 0.0),
        width=width,
        height=height,
    )


def no_hands(length: int):  # noqa: ANN201 (Hands)
    """Unified hands of a source without hands: everything NaN / invalid."""
    present = np.ones((length, 2, 21), bool)
    return unify(np.full((length, 2, 21, 3), np.nan), present, np.zeros((length, 2), bool), None)


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of the HubEgo root (lens only)."""
    meta = episode_meta(root, episode)
    rows = episode_rows(root, episode, COLUMNS)
    height, width = info(root)["features"][f"observation.images.{KEY}"]["shape"][:2]
    lens = fov_lens(float(meta["source/fov_diag_deg"]), width, height)
    t = len(rows)
    capture = rows["publisher.observation.capture_time_s"].to_numpy(float)
    return EgoEpisode(
        dataset="hubego-100k",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=np.full((t, 4, 4), np.nan),
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=False,
        metric=False,
        cameras=(Camera(key=KEY, lens=lens, source="spec", head_from_camera=np.eye(4)),),
        hands=no_hands(t),
        hand_source="none",
        notes={
            "device": f"{meta['source/device_make']} {meta['source/device_model']}",
            "os": meta["source/os"],
            "lens": meta["source/lens"],
            "fov_diag_deg": float(meta["source/fov_diag_deg"]),
            "video_method": meta["source/video_method"],
            "capture_time_vs_index_max_s": float(np.max(np.abs(capture - np.arange(t) / 30.0))),
            "_imu": column(rows, "publisher.observation.imu", 6),
            "_capture_time_s": capture,
        },
    )
