"""Human-1M-100K roots with double-sphere calibration (vendor 22310db8: stereo, stereo-wrist, -b).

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

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import quat_to_matrix, transform
from r4r.ego.hands import hand_valid, to_openpose, unify
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, column, episode_meta, episode_rows, info

SOURCE_SIZE = {"main": (1920, 1200), "wrist": (1280, 960)}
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
MAIN = "main_left"


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of a 22310db8 double-sphere root."""
    meta = episode_meta(root, episode)
    rows = episode_rows(root, episode, COLUMNS)
    features = info(root)["features"]
    keys = [
        k.removeprefix("observation.images.") for k, v in features.items() if v["dtype"] == "video"
    ]
    keys.sort(key=lambda k: (k != MAIN, k))

    cameras = []
    left_from_right = np.asarray(
        meta["source/camera_extrinsics/T_main_left_main_right"], np.float64
    ).reshape(4, 4)
    for key in keys:
        params = np.asarray(meta[f"source/camera_intrinsics/{key}"], np.float64)
        source_w, source_h = SOURCE_SIZE[key.split("_")[0]]
        height, width = features[f"observation.images.{key}"]["shape"][:2]
        lens = Lens(
            model="double_sphere",
            fx=params[0],
            fy=params[1],
            cx=params[2],
            cy=params[3],
            coeffs=(params[4], params[5]),
            width=source_w,
            height=source_h,
        ).mapped(PixelMap.resize(source_w, source_h, width, height), width, height)
        mount = {"main_left": np.eye(4), "main_right": left_from_right}.get(key)
        cameras.append(Camera(key=key, lens=lens, source="recorded", head_from_camera=mount))

    position = column(rows, "publisher.observation.state.camera_position", 3)
    rotation = quat_to_matrix(
        column(rows, "publisher.observation.state.camera_rotation", 4), "xyzw"
    )
    world_from_head = transform(rotation, position)
    lost = ~np.isfinite(world_from_head).all((-1, -2)) | (np.abs(position).sum(-1) == 0)
    world_from_head[lost] = np.nan

    joints = np.stack(
        [
            column(rows, f"publisher.observation.state.hand_{side}_cam", 63).reshape(-1, 21, 3)
            for side in ("left", "right")
        ],
        1,
    )
    joints, present = to_openpose(joints, "openpose")
    flags = np.stack(
        [rows[f"publisher.{side}_hand_mask"].to_numpy(float) == 1 for side in ("left", "right")], 1
    )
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
        dataset=root.root.split("/")[-1],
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
            "head": "main_left camera",
            "vendor": meta["source/vendor_id"],
            "collector": str(np.asarray(rows["publisher.collector_id"].iloc[0]).ravel()[0]),
            "hand_mask_nan_fraction": mask_nan.mean(0).tolist(),
            "source_size_assumed": SOURCE_SIZE,
        },
    )
