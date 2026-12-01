"""EgoSuite (LightwheelAI EgoSuite-Open100K), 22 roots: head stereo with per-frame K and pose, world hands.

Publisher conventions (reports/g2.md, checked on overlays):

- Cameras: rectified `head_left` / `head_right` (1920×1456, delivered 512×388) and, on EgoPro
  roots, `left_wrist` / `right_wrist` (1920×1536, delivered 512×410; schema D: right only). Native
  rasters from `source/devices`. Per-frame `state.<cam>.intrinsic_K` (row-major 3×3, constant
  within an episode); `calibration.<cam>.distortion` is empty: pinhole.
- Pose: `state.head_left|head_right.pose_in_world` `[x y z qw qx qy qz]`, OpenCV camera→world; the
  world is metric and z-up. head_right hangs from head_left by their (constant) relative pose.
- Wrist cameras: K only, no extrinsics: pose NaN.
- Hands: `state.left_hand|right_hand` [21 × (x y z qw qx qy qz)], world, OpenPose order (upstream
  names Wrist, Thumb MCP/PIP/DIP/Tip, Index…Little MCP/PIP/DIP/Tip); a frame is invalid where
  `validity.pose.hand.is_bad`, for the sides named in `problem_type` (`"right:occlusion"`; both
  when no side is named).
- Body (EgoStand-body, EgoPro A/B): `state.body` [22 × 7], SMPL's 22 body joints in the world.
"""

from __future__ import annotations

import json

import numpy as np

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import from_pose7, invert
from r4r.ego.hands import hand_valid, to_openpose, unify
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, column, episode_meta, episode_rows, info

MAIN = "head_left"
ORDER = ("head_left", "head_right", "left_wrist", "right_wrist")
SMPL22 = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar",
    "right_collar", "head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
)  # fmt: skip
STATE = "publisher.observation.state"
HAND_BAD = "publisher.observation.validity.pose.hand"
BODY = f"{STATE}.body"


def problem_sides(problems: object) -> tuple[bool, bool]:
    """Which hands (`left`, `right`) a `problem_type` entry names (`'["right:occlusion"]'`)."""
    entries = json.loads(problems) if isinstance(problems, str) else list(problems)
    sides = {str(e).split(":", 1)[0] for e in entries}
    return "left" in sides, "right" in sides


def hand_flags(is_bad: np.ndarray, problems: list) -> np.ndarray:
    """Per-hand usable flags [T, 2]: a bad frame drops the sides it names, both when it names none."""
    flags = np.ones((len(is_bad), 2), bool)
    for t in np.flatnonzero(is_bad):
        left, right = problem_sides(problems[t])
        flags[t] = (not left, not right) if left or right else (False, False)
    return flags


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of an EgoSuite root."""
    meta = episode_meta(root, episode)
    features = info(root)["features"]
    keys = [
        k.removeprefix("observation.images.") for k, v in features.items() if v["dtype"] == "video"
    ]
    keys = [k for k in ORDER if k in keys]
    assert keys[0] == MAIN, f"no head camera in {root.root}"
    has_body = BODY in features
    wanted = [
        f"{STATE}.{MAIN}.pose_in_world",
        f"{STATE}.head_right.pose_in_world",
        f"{STATE}.left_hand",
        f"{STATE}.right_hand",
        f"{HAND_BAD}.is_bad",
        f"{HAND_BAD}.problem_type",
        "publisher.observation.time.unix_ns",
        *(f"{STATE}.{k}.intrinsic_K" for k in keys),
        *([BODY] if has_body else []),
    ]
    rows = episode_rows(root, episode, wanted)
    devices = {d["device_type"]: d for d in json.loads(meta["source/devices"])}

    world_from_head = from_pose7(column(rows, f"{STATE}.{MAIN}.pose_in_world", 7), "wxyz")
    world_from_right = from_pose7(column(rows, f"{STATE}.head_right.pose_in_world", 7), "wxyz")
    lost = ~np.isfinite(world_from_head).all((-1, -2)) | (
        np.abs(world_from_head[:, :3, 3]).sum(-1) == 0
    )
    world_from_head[lost] = np.nan
    stereo = invert(world_from_head) @ world_from_right
    ok = np.isfinite(stereo).all((-1, -2))
    left_from_right = np.median(stereo[ok], 0)
    u, _, vt = np.linalg.svd(left_from_right[:3, :3])
    left_from_right[:3, :3] = u @ vt
    stereo_spread_mm = float(
        np.abs(stereo[ok, :3, 3] - left_from_right[:3, 3]).max(initial=0.0) * 1000
    )

    cameras = []
    for key in keys:
        k = column(rows, f"{STATE}.{key}.intrinsic_K", 9).reshape(-1, 3, 3)
        assert np.allclose(k, k[0]), f"{key}: K varies within the episode"
        native = devices[f"{key}_camera"]["resolution"]
        source_w, source_h = int(native["width"]), int(native["height"])
        height, width = features[f"observation.images.{key}"]["shape"][:2]
        lens = Lens(
            model="pinhole",
            fx=k[0, 0, 0],
            fy=k[0, 1, 1],
            cx=k[0, 0, 2],
            cy=k[0, 1, 2],
            coeffs=(0.0, 0.0, 0.0),
            width=source_w,
            height=source_h,
        ).mapped(PixelMap.resize(source_w, source_h, width, height), width, height)
        mount = {"head_left": np.eye(4), "head_right": left_from_right}.get(key)
        cameras.append(Camera(key=key, lens=lens, source="recorded", head_from_camera=mount))

    poses = np.stack(
        [
            column(rows, f"{STATE}.{side}_hand", 147).reshape(-1, 21, 7)
            for side in ("left", "right")
        ],
        1,
    )
    world_joints, present = to_openpose(poses[..., :3], "openpose")
    joints = (world_joints - world_from_head[:, None, None, :3, 3]) @ world_from_head[
        :, None, :3, :3
    ]
    is_bad = rows[f"{HAND_BAD}.is_bad"].to_numpy(bool)
    flags = hand_flags(is_bad, list(rows[f"{HAND_BAD}.problem_type"]))
    valid = hand_valid(flags, joints, present)

    body = None
    if has_body:
        body = column(rows, BODY, 154).reshape(-1, 22, 7)[..., :3]
        body = np.where((np.abs(body).sum((-1, -2)) > 0)[:, None, None], body, np.nan)
    stamps = rows["publisher.observation.time.unix_ns"].to_numpy()
    return EgoEpisode(
        dataset=f"egosuite-{root.root.split('/')[-1]}",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_head,
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=True,
        metric=True,
        cameras=tuple(cameras),
        hands=unify(joints, present, valid, None),
        hand_source="publisher:egosuite-openpose21-world",
        body=body,
        body_joints=SMPL22 if has_body else (),
        body_source="publisher:egosuite-body22-world (SMPL joint order)",
        notes={
            "source_frame": "world z-up metric (publisher); camera OpenCV; quaternion wxyz camera→world",
            "head": "head_left camera",
            "head_right_from_left_median": left_from_right.tolist(),
            "stereo_spread_mm": stereo_spread_mm,
            "wrist_cameras_without_pose": [k for k in keys if k.endswith("wrist")],
            "hand_bad_fraction": float(is_bad.mean()),
            "hand_flag_drop_fraction": (~flags).mean(0).tolist(),
            "row_dt_ms": np.unique(np.round(np.diff(stamps) / 1e6, 1)).tolist()[:8],
            "native_size": {k: devices[f"{k}_camera"]["resolution"] for k in keys},
        },
    )
