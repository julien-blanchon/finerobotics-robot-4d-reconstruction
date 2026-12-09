"""Human-1M-100K roots: every vendor shares the columns; the lens differs.

- 22310db8 stereo, stereo-wrist, -b: double sphere per episode (recorded);
- ee4c2f1e stereo-720p: rectified pinhole per episode (8 values, the last 4 zero) of a 1280×960
  sensor squeezed to 1280×720 (fx/fy = 4/3), principal point per device anywhere in x
  (cx 307–934 of 1280): checked against MediaPipe, the per-episode cx is right (a free fit of the
  hands follows it to ~2 px);
- 22310db8-mono, dc2746cb, d0d4ed55 ×3: no intrinsics anywhere; `SELF_K` (self-calibrated).

Publisher conventions (reports/g1.md, checked on overlays):

- `source/camera_intrinsics/<cam>`: double sphere `fx fy cx cy xi alpha` in source pixels
  (head 1920×1200, wrist 1280×960; the principal points sit at the centres of those rasters);
- `publisher.observation.state.camera_position` / `camera_rotation`: the main-left camera in the
  world, `qx qy qz qw`, OpenCV axes; the world is z-up and metric (origin arbitrary);
- `source/camera_extrinsics/T_main_left_main_right`: 4×4 row-major, the right camera in the left
  camera's frame (`left_from_right`);
- `hand_{left,right}_cam`: 21 × 3 joints in the main-left camera frame, metres, MediaPipe order;
  valid where `*_hand_mask == 1` (NaN masks are not set) and the joints are not all zero.
- Wrist cameras move with the wrists: lens only, no pose.
"""

from __future__ import annotations

import numpy as np

from r4r.ego.adapters.egoverse import frozen_head_track
from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import matrix_to_quat, quat_to_matrix, transform
from r4r.ego.hands import hand_valid, to_openpose, unify
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, column, episode_meta, episode_rows, info

# Source raster of each publisher lens, by camera kind (head / wrist)
SOURCE_SIZE = {
    "double_sphere": {"main": (1920, 1200), "wrist": (1280, 960)},
    # ee4c2f1e: rectified pinhole of a 1280×960 sensor squeezed to 1280×720 (fx/fy = 4/3)
    "pinhole": {"main": (1280, 720)},
}
# Self-calibrated pinhole `fx fy cx cy` (delivered pixels) of the roots without intrinsics, per
# root and camera: fitted from the published 3D camera-frame hands against MediaPipe 2D on inner
# frames of 12 spread episodes (`python -m r4r.ego.selfcal`; results in
# `samples/human-1m-100k-self/selfcal__*.json`). They are the focal of the publisher's 3D hands,
# not a lens calibration: the per-episode focal varies (2–8 %, outlier devices 145–374 px).
SELF_K: dict[str, dict[str, tuple[float, float, float, float]]] = {
    "22310db8-mono-1080p": {"main": (200.826, 200.826, 257.332, 145.665)},
    "dc2746cb-mono-1080p": {"main": (199.714, 199.714, 256.953, 142.722)},
    "d0d4ed55-mono-1080p": {"main": (200.265, 200.265, 256.404, 141.727)},
    # d0d4ed55-stereo-1200p: hand fit + self-calibration refit (fix3 2026-12-05, user-approved; was 196.3), both
    # eyes of the rectified pair (main_right was NaN before the 2026-12-03 fill)
    "d0d4ed55-stereo-1200p": {
        "main": (192.000, 192.000, 253.222, 159.761),
        "main_right": (192.000, 192.000, 253.222, 159.761),
    },
    "d0d4ed55-stereo-wrist-720p": {"main": (188.856, 188.856, 257.533, 141.515)},
}
# Vendors whose NaN hand masks still carry real hands (all-zero hands stay invalid)
NAN_MASK_MEANS_UNSTATED = ("d0d4ed55", "dc2746cb")
# Per-root spread of the self-calibration (square-pixel focal fitted per episode, delivered px;
# `selfcal__*.json`) and the episodes whose device is far off the root K
SELF_K_SPREAD: dict[str, dict] = {
    "22310db8-mono-1080p": {"focal_range": [193.3, 204.0], "focal_std": 3.4, "outliers": {}},
    "dc2746cb-mono-1080p": {
        "focal_range": [192.5, 206.2],
        "focal_std": 4.1,
        "outliers": {"24258": 373.6, "145548": 250.7},
    },
    "d0d4ed55-mono-1080p": {
        "focal_range": [190.0, 205.5],
        "focal_std": 4.4,
        "outliers": {"376448": 144.7, "600000": 156.5},
    },
    "d0d4ed55-stereo-1200p": {"focal_range": [180.1, 211.2], "focal_std": 10.6, "outliers": {}},
    "d0d4ed55-stereo-wrist-720p": {
        "focal_range": [160.4, 198.3],
        "focal_std": 11.2,
        "outliers": {},
        "note": "free fits are anisotropic (fy/fx 0.85-0.9); one square focal kept",
    },
}
COLUMNS = (
    "publisher.observation.state.hand_left_cam",
    "publisher.observation.state.hand_right_cam",
    "publisher.observation.state.camera_position",
    "publisher.observation.state.camera_rotation",
    "publisher.left_hand_mask",
    "publisher.right_hand_mask",
    "publisher.left_hand_confidence",
    "publisher.right_hand_confidence",
    "publisher.collector_id",
)


def lens_of(
    params: object, key: str, width: int, height: int, dataset: str, self_k: dict | None = None
) -> tuple[Lens, str]:
    """A camera's lens in delivered pixels and its `source`, from `source/camera_intrinsics/<cam>`.

    6 values: double sphere `fx fy cx cy xi alpha`; 8 values with the last 4 zero: a rectified
    pinhole; none: the self-calibrated K of `SELF_K` (`self`), else NaN (`none`).
    """
    kind = key.split("_")[0]
    values = None if params is None else np.asarray(params, np.float64).ravel()
    if values is not None and len(values) == 6 and np.isfinite(values).all():
        source_w, source_h = SOURCE_SIZE["double_sphere"][kind]
        rich = Lens(
            model="double_sphere",
            fx=values[0],
            fy=values[1],
            cx=values[2],
            cy=values[3],
            coeffs=(values[4], values[5]),
            width=source_w,
            height=source_h,
        )
        return rich.mapped(PixelMap.resize(source_w, source_h, width, height), width, height), (
            "recorded"
        )
    if values is not None and len(values) == 8 and np.isfinite(values[:4]).all():
        assert not np.any(values[4:]), f"non-zero distortion {values}"
        source_w, source_h = SOURCE_SIZE["pinhole"][kind]
        rich = Lens(
            model="pinhole",
            fx=values[0],
            fy=values[1],
            cx=values[2],
            cy=values[3],
            coeffs=(0.0, 0.0, 0.0),
            width=source_w,
            height=source_h,
        )
        return rich.mapped(PixelMap.resize(source_w, source_h, width, height), width, height), (
            "recorded"
        )
    assert values is None or not np.isfinite(values).any(), f"unknown intrinsics {values}"
    k = (SELF_K if self_k is None else self_k).get(dataset, {}).get(key)
    source = "self" if k is not None else "none"
    fx, fy, cx, cy = k if k is not None else (np.nan,) * 4
    lens = Lens(
        model="pinhole",
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        coeffs=(0.0, 0.0, 0.0),
        width=width,
        height=height,
    )
    return lens, source


def load(root: Root, episode: int, self_k: dict | None = None) -> EgoEpisode:
    """The canonical episode of a Human-1M root (`self_k` overrides `SELF_K`)."""
    meta = episode_meta(root, episode)
    rows = episode_rows(root, episode, COLUMNS)
    features = info(root)["features"]
    dataset = root.root.split("/")[-1]
    keys = [
        k.removeprefix("observation.images.") for k, v in features.items() if v["dtype"] == "video"
    ]
    main = "main_left" if "main_left" in keys else "main"
    keys.sort(key=lambda k: (k != main, k))

    cameras = []
    rig = next((k for k in meta.index if k.startswith("source/camera_extrinsics/T_main")), None)
    left_from_right = None if rig is None else np.asarray(meta[rig], np.float64).reshape(4, 4)
    for key in keys:
        height, width = features[f"observation.images.{key}"]["shape"][:2]
        lens, lens_source = lens_of(
            meta.get(f"source/camera_intrinsics/{key}"), key, width, height, dataset, self_k
        )
        mount = {main: np.eye(4), "main_right": left_from_right}.get(key)
        info_block = None
        if lens_source == "self":
            info_block = {
                "self_calibration": {
                    "method": "published 3D camera-frame hands vs MediaPipe 2D, 12 episodes, "
                    "one K per root (r4r.ego.selfcal)",
                    "meaning": "the focal of the publisher's 3D hands, not a lens calibration",
                    **SELF_K_SPREAD.get(dataset, {}),
                }
            }
        cameras.append(
            Camera(
                key=key,
                lens=lens,
                source=lens_source,
                head_from_camera=mount,
                calibration_info=info_block,
            )
        )

    position = column(rows, "publisher.observation.state.camera_position", 3)
    rotation = quat_to_matrix(
        column(rows, "publisher.observation.state.camera_rotation", 4), "xyzw"
    )
    world_from_head = transform(rotation, position)
    lost = ~np.isfinite(world_from_head).all((-1, -2)) | (np.abs(position).sum(-1) == 0)
    world_from_head[lost] = np.nan
    ok_head = np.isfinite(world_from_head).all((-1, -2))
    pose7 = np.full((len(world_from_head), 7), np.nan)
    if ok_head.any():
        pose7[ok_head, :3] = world_from_head[ok_head, :3, 3]
        pose7[ok_head, 3:] = matrix_to_quat(world_from_head[ok_head, :3, :3])
    frozen_reason = frozen_head_track(pose7, ok_head)
    if frozen_reason is not None:
        world_from_head[:] = np.nan

    joints = np.stack(
        [
            column(rows, f"publisher.observation.state.hand_{side}_cam", 63).reshape(-1, 21, 3)
            for side in ("left", "right")
        ],
        1,
    )
    joints, present = to_openpose(joints, "openpose")
    masks = np.stack(
        [rows[f"publisher.{side}_hand_mask"].to_numpy(float) for side in ("left", "right")], 1
    )
    # A NaN mask is "not stated": real hands for the vendors where that was checked (their
    # non-zero NaN-mask hands match MediaPipe as well as mask-1 hands), unset elsewhere
    unstated_valid = dataset.split("-")[0] in NAN_MASK_MEANS_UNSTATED
    flags = (masks == 1) | (np.isnan(masks) & unstated_valid)
    confidence = np.stack(
        [rows[f"publisher.{side}_hand_confidence"].to_numpy(float) for side in ("left", "right")], 1
    )
    valid = hand_valid(flags, joints, present)
    mask_nan = np.stack(
        [
            np.isnan(rows[f"publisher.{side}_hand_mask"].to_numpy(float))
            for side in ("left", "right")
        ],
        1,
    )
    return EgoEpisode(
        dataset=dataset,
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_head,
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=True,
        metric=True,
        cameras=tuple(cameras),
        hands=unify(joints, present, valid, confidence),
        hand_source="publisher:human1m-mediapipe21-camera",
        notes={
            "source_frame": "world z-up (publisher), camera OpenCV, quaternion xyzw camera→world",
            "head": f"{main} camera",
            "vendor": meta["source/vendor_id"],
            "collector": str(np.asarray(rows["publisher.collector_id"].iloc[0]).ravel()[0]),
            "hand_mask_nan_fraction": mask_nan.mean(0).tolist(),
            "source_size_assumed": SOURCE_SIZE,
            "hands_flag_but_zero": float((flags & ~valid & present.any(-1)).mean()),
            **(
                {"pose": f"none: {frozen_reason}", "frozen_slam": True}
                if frozen_reason is not None
                else {}
            ),
        },
    )
