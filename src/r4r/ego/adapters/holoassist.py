"""HoloAssist: HoloLens 2 PV camera, its world pose and the OpenXR 26-joint hands (reports/g3.md).

- Intrinsics: `observation.hand_pose.camera` `[fx fy cx cy w h]` in delivered pixels (512×288),
  `camera_distortion` `k1 k2 p1 p2` all zero: pinhole.
- Pose: `publisher.observation.camera_pose` `[x y z qx qy qz qw]`, the PV camera in a z-up world
  (metres); its body axes are x forward, y left, z up (FLU). This is the reading that reproduces the
  publisher's derived camera-frame joints `observation.hand_pose.*` to 1e-7 m.
- Hands: `publisher.observation.hand_joints` [2, 26 × (x y z qx qy qz qw)] in the world, OpenXR /
  HoloLens 2 order; `hand_joint_valid` [2, 26] and `hand_tracked` [2] flags. The unified joints
  are their positions brought into the camera frame.
- Time: rows are the source's 30 fps grid with dropped ticks removed (`source_time_s` steps of
  1/15 s and more), but the delivered video is NOT row-aligned: it spans the same source interval
  uniformly, `τ(f) = t₀ + f · (t_end − t₀)/(T − 1)` (ep 0: 406 s of source in 331 s of video, so
  row f lags frame f by up to ~8 s; a hand detector puts the best per-frame offset on that line).
  Every per-row stream (camera pose, hands) is taken at the row nearest `τ(f)`, never
  interpolated; `notes.video_time` records the stretch and the worst residual.
"""

from __future__ import annotations

import numpy as np

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import FLU_FROM_OPENCV, apply, from_pose7, invert, transform
from r4r.ego.hands import OPENPOSE, hand_valid, to_openpose, unify
from r4r.ego.lens import Lens
from r4r.ego.source import Root, column, episode_rows, info

KEY = "head"
COLUMNS = (
    "publisher.observation.camera_pose",
    "publisher.observation.hand_joints",
    "publisher.observation.hand_joint_valid",
    "publisher.observation.hand_tracked",
    "publisher.observation.source_time_s",
    "observation.hand_pose.camera",
    "observation.hand_pose.camera_distortion",
    *(f"observation.hand_pose.{s}_{n}" for s in ("left", "right") for n in OPENPOSE),
)


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of the HoloAssist root."""
    rows = episode_rows(root, episode, COLUMNS)
    stamps = rows["publisher.observation.source_time_s"].to_numpy(float)
    pick, video_time = video_rows(stamps)
    rows = rows.iloc[pick].reset_index(drop=True)
    camera = column(rows, "observation.hand_pose.camera", 6)
    distortion = column(rows, "observation.hand_pose.camera_distortion", 4)
    assert np.allclose(camera, camera[0]) and not np.any(distortion), "constant pinhole K expected"
    fx, fy, cx, cy, width, height = camera[0]
    lens = Lens(
        model="pinhole",
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        coeffs=(0.0, 0.0, 0.0),
        width=int(width),
        height=int(height),
    )

    world_from_body = from_pose7(column(rows, "publisher.observation.camera_pose", 7))
    world_from_head = world_from_body @ transform(FLU_FROM_OPENCV, np.zeros(3))

    t = len(rows)
    poses = np.stack([np.stack(v) for v in rows["publisher.observation.hand_joints"]]).reshape(
        t, 2, 26, 7
    )
    joint_flags = np.stack(
        [np.stack(v) for v in rows["publisher.observation.hand_joint_valid"]]
    ).reshape(t, 2, 26)
    world_joints, present = to_openpose(poses[..., :3].astype(np.float64), "openxr26")
    flags_21 = to_openpose(joint_flags[..., None].astype(float), "openxr26")[0][..., 0] > 0
    joints = apply(invert(world_from_head)[:, None], world_joints)
    tracked = np.stack([np.asarray(v, bool) for v in rows["publisher.observation.hand_tracked"]])
    valid = hand_valid(tracked, joints, present & flags_21)

    derived = np.stack(
        [
            np.stack([column(rows, f"observation.hand_pose.{s}_{n}", 3) for n in OPENPOSE], 1)
            for s in ("left", "right")
        ],
        1,
    )
    agree = np.nanmax(
        np.where(valid[..., None], np.linalg.norm(joints - derived, axis=-1), np.nan), initial=0.0
    )
    return EgoEpisode(
        dataset="holoassist",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_head,
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=True,
        metric=True,
        cameras=(Camera(key=KEY, lens=lens, source="recorded", head_from_camera=np.eye(4)),),
        hands=unify(joints, present & flags_21, valid, None),
        hand_source="publisher:hololens2-openxr26-world",
        notes={
            "source_frame": "world z-up (publisher); PV camera body FLU (x forward, y left, z up); quaternion xyzw",
            "head": "PV camera",
            "max_diff_vs_publisher_hand_pose_m": float(agree),
            "video_time": {
                "model": "uniform over the rows' source span",
                "stretch": float(
                    (stamps[-1] - stamps[0]) / max(len(stamps) - 1, 1) * info(root)["fps"]
                ),
                "max_residual_s": float(np.max(np.abs(stamps[pick] - video_time))),
                "rows_reused": int(len(pick) - len(np.unique(pick))),
            },
            "source_dt_s": {
                str(k): int(v)
                for k, v in zip(
                    *np.unique(np.round(np.diff(stamps), 3), return_counts=True), strict=True
                )
            },
        },
    )


def video_rows(stamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row nearest each video frame's source time, and those times `τ(f)` (uniform span model)."""
    t = len(stamps)
    video_time = stamps[0] + np.arange(t) * (stamps[-1] - stamps[0]) / max(t - 1, 1)
    after = np.clip(np.searchsorted(stamps, video_time), 1, t - 1)
    before = after - 1
    pick = np.where(
        np.abs(stamps[before] - video_time) <= np.abs(stamps[after] - video_time), before, after
    )
    return (pick if t > 1 else np.zeros(t, int)), video_time
