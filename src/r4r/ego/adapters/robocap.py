"""RoboCap-10K: a six-camera head rig (undistorted pinhole), SLAM pose of left_front, 21-joint hands.

Publisher conventions (reports/g1.md, checked on overlays):

- Cameras: `left/right_front` (stereo), `left/right_eye` (looking down), `left/right_side`, all
  undistorted by the publisher to pinholes; per-row `observation.camera.<cam>.intrinsics` are the
  publisher K in delivered pixels (512×288), distortion 0.
- Pose: `publisher.observation.camera_pose` `[x y z qx qy qz qw]`, the left_front **body** (FLU:
  x forward, y left, z up) in a metric, gravity-aligned z-up SLAM world; `camera_pose.valid`.
- Rig: `source/camera_extrinsics/<cam>` = `T_view_from_left_front` (FLU to FLU, 4×4 row-major),
  present only on episode-calibrated episodes (`source/calibration == "episode"`, ~4 %). Other
  episodes take the median of the same device's episode entries (`device_median`); a device with
  no episode entry leaves its non-main cameras without pose (the fleet spread is 5-15°).
- `source/calibration == "none"` (~4 % of episodes, 331 devices that never have a calibration):
  no intrinsics at all (NaN columns). The left_front K is then self-calibrated from the
  publisher's 3D hands against MediaPipe 2D on inner frames (`self_calibrate_main`, source
  `self`); the other cameras keep NaN intrinsics and pose (the fleet cx spread is ±40 px at 512).
- Hands: `publisher.observation.hand.keypoints` [2 × 21 × 3] left then right, OpenPose order, in
  the left_front FLU frame, metres; `hand.valid` [4] = left, right usable, left, right interpolated.
"""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import FLU_FROM_OPENCV, from_pose7, invert, transform
from r4r.ego.hands import hand_valid, to_openpose, unify
from r4r.ego.lens import Lens
from r4r.ego.source import Root, column, episode_meta, episode_rows, filesystem, frames, info

DETECTOR = Path("/tmp/blanchon1/ego/models/hand_landmarker.task")
SELF_CAL_FRAMES = 60

MAIN = "left_front"
CAMERAS = ("left_front", "right_front", "left_eye", "right_eye", "left_side", "right_side")
COLUMNS = (
    "publisher.observation.camera_pose",
    "publisher.observation.camera_pose.valid",
    "publisher.observation.camera_pose.time_ns",
    "publisher.observation.capture_time_ns",
    "publisher.observation.hand.keypoints",
    "publisher.observation.hand.valid",
    *(f"observation.camera.{c}.intrinsics" for c in CAMERAS),
)
OPENCV_IN_FLU = transform(FLU_FROM_OPENCV, np.zeros(3))  # flu_from_opt


def head_from_view(view_from_left_front: np.ndarray) -> np.ndarray:
    """A view camera (OpenCV) in the left_front camera (OpenCV) of a FLU→FLU `T_view_from_left_front`."""
    return invert(OPENCV_IN_FLU) @ invert(view_from_left_front) @ OPENCV_IN_FLU


def _orthonormal(matrix: np.ndarray) -> np.ndarray:
    """The nearest rigid transform of a 4×4 (median of rigid transforms)."""
    u, _, vt = np.linalg.svd(matrix[:3, :3])
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        rotation = u @ np.diag([1.0, 1.0, -1.0]) @ vt
    return transform(rotation, matrix[:3, 3])


def device_median(extrinsics: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Median rig transform of a device's episode calibrations [n, 4, 4] and its spread (p95 mm, deg)."""
    median = _orthonormal(np.median(extrinsics, 0))
    shift = np.linalg.norm(extrinsics[:, :3, 3] - median[:3, 3], axis=-1) * 1000
    cos = (np.einsum("nij,ij->n", extrinsics[:, :3, :3], median[:3, :3]) - 1) / 2
    angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return median, {
        "n": len(extrinsics),
        "p95_mm": float(np.percentile(shift, 95)),
        "p95_deg": float(np.percentile(angle, 95)),
    }


@functools.cache
def _episode_calibrations(root: Root) -> pd.DataFrame:
    """Device id and per-camera extrinsics of every episode-calibrated episode of the root."""
    files = sorted(filesystem().glob(root.path("meta/episodes/chunk-*/file-*.parquet")))
    wanted = [
        "source/device_id",
        "source/calibration",
        *(f"source/camera_extrinsics/{c}" for c in CAMERAS),
    ]
    parts = []
    for name in files:
        table = pq.read_table(name, columns=wanted, filesystem=filesystem()).to_pandas()
        parts.append(table[table["source/calibration"] == "episode"])
    return pd.concat(parts, ignore_index=True)


@functools.cache
def device_rig(root: Root, device: str) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Median `T_view_from_left_front` per camera of a device's episode calibrations (empty: none)."""
    table = _episode_calibrations(root)
    table = table[table["source/device_id"] == device]
    rig, spread = {}, {}
    if len(table) == 0:
        return rig, spread
    for camera in CAMERAS:
        stack = np.stack(
            [
                np.asarray(v, np.float64).reshape(4, 4)
                for v in table[f"source/camera_extrinsics/{camera}"]
            ]
        )
        rig[camera], spread[camera] = device_median(stack)
    return rig, spread


def load(root: Root, episode: int, detector_path: Path = DETECTOR) -> EgoEpisode:
    """The canonical episode of the RoboCap-10K root (`self_calibrate_main` when K is missing)."""
    loaded = load_published(root, episode)
    if loaded.notes["calibration"] == "none":
        loaded = self_calibrate_main(root, loaded, detector_path)
    return loaded


def self_calibrate_main(root: Root, episode: EgoEpisode, detector_path: Path) -> EgoEpisode:
    """The episode with the main camera's pinhole K fitted from its 3D hands vs MediaPipe 2D.

    Inner frames only; each detection is matched to the projected hand through a provisional K
    (the fleet median, matching only), then a square-pixel `f cx cy` solves a linear least squares (a free `fy` drifted 15 % from
    `fx` on samples; the publisher's K always has `fx ≈ fy`).
    """
    from r4r.ego import verify

    main = episode.cameras[0]
    provisional = dataclasses.replace(main.lens, **FLEET_MEDIAN_K)
    picks = verify.inner_frames(episode.length, SELF_CAL_FRAMES)
    detector = verify.HandDetector(detector_path)
    try:
        images = frames(root, episode.episode, main.key, picks)
        detections = [detector(image) for image in images]
    finally:
        detector.close()
    projected = verify.project_hands(provisional, episode.hands.joints)
    points, pixels = [], []
    for f, d in zip(picks, detections, strict=True):
        for side, index in enumerate(verify.match(projected[f], d, main.lens.width)):
            if index >= 0:
                points.append(episode.hands.joints[f, side])
                pixels.append(d[index])
    fit = verify.self_calibrate_square(
        np.concatenate(points) if points else np.zeros((0, 3)),
        np.concatenate(pixels) if pixels else np.zeros((0, 2)),
    )
    lens = dataclasses.replace(main.lens, fx=fit["fx"], fy=fit["fy"], cx=fit["cx"], cy=fit["cy"])
    cameras = (dataclasses.replace(main, lens=lens, source="self"), *episode.cameras[1:])
    notes = episode.notes | {"self_calibration": fit, "self_calibration_frames": len(picks)}
    return dataclasses.replace(episode, cameras=cameras, notes=notes)


# Median left_front K over the fleet's devices (delivered 512×288 px), used only to match
# detections to hands before a self-calibration
FLEET_MEDIAN_K = {"fx": 135.5, "fy": 135.5, "cx": 255.2, "cy": 144.2}


def load_published(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode from the publisher's columns only (NaN lenses when K is missing)."""
    meta = episode_meta(root, episode)
    rows = episode_rows(root, episode, COLUMNS)
    features = info(root)["features"]
    device = str(meta["source/device_id"])
    calibration = str(meta["source/calibration"])

    if calibration == "episode":
        rig = {
            c: np.asarray(meta[f"source/camera_extrinsics/{c}"], np.float64).reshape(4, 4)
            for c in CAMERAS
        }
        rig_source, spread = "episode", {}
    else:
        rig, spread = device_rig(root, device)
        rig_source = "device_median" if rig else "none"

    cameras = []
    for key in CAMERAS:
        height, width = features[f"observation.images.{key}"]["shape"][:2]
        k = column(rows, f"observation.camera.{key}.intrinsics", 4)
        assert np.allclose(k, k[0], equal_nan=True), f"{key}: per-row intrinsics vary"
        lens = Lens(
            model="pinhole",
            fx=k[0, 0],
            fy=k[0, 1],
            cx=k[0, 2],
            cy=k[0, 3],
            coeffs=(0.0, 0.0, 0.0),
            width=width,
            height=height,
        )
        if key == MAIN:
            mount = np.eye(4)
        else:
            mount = head_from_view(rig[key]) if key in rig else None
        cameras.append(Camera(key=key, lens=lens, source="upstream", head_from_camera=mount))

    world_from_body = from_pose7(column(rows, "publisher.observation.camera_pose", 7))
    world_from_head = world_from_body @ OPENCV_IN_FLU
    pose_valid = rows["publisher.observation.camera_pose.valid"].to_numpy(float) == 1
    world_from_head[~pose_valid] = np.nan

    flu = column(rows, "publisher.observation.hand.keypoints", 126).reshape(-1, 2, 21, 3)
    joints = flu @ FLU_FROM_OPENCV  # x_opencv = FLU_FROM_OPENCVᵀ x_flu, row vectors
    joints, present = to_openpose(joints, "openpose")
    flags = column(rows, "publisher.observation.hand.valid", 4)
    valid = hand_valid(flags[:, :2] == 1, joints, present)
    pose_dt = (
        rows["publisher.observation.camera_pose.time_ns"].to_numpy()
        - rows["publisher.observation.capture_time_ns"].to_numpy()
    ) / 1e6
    return EgoEpisode(
        dataset="robocap-10k",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_head,
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=True,
        metric=True,
        cameras=tuple(cameras),
        hands=unify(joints, present, valid, None),
        hand_source="publisher:robocap-openpose21-left_front-flu",
        notes={
            "source_frame": "SLAM world z-up; camera_pose = left_front body FLU, quaternion xyzw; rig T_view_from_left_front FLU→FLU",
            "head": "left_front camera",
            "device": device,
            "calibration": calibration,
            "rig_source": rig_source,
            "rig_spread": spread,
            "cameras_without_pose": [c.key for c in cameras if c.head_from_camera is None],
            "pose_invalid_fraction": float((~pose_valid).mean()),
            "hand_interpolated_fraction": (flags[:, 2:] == 1).mean(0).tolist(),
            "pose_minus_capture_ms_max": float(np.abs(pose_dt).max()),
        },
    )
