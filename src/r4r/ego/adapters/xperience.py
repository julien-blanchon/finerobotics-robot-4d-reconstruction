"""Xperience-10M (Ropedia): rectified stereo-left head camera, SLAM head pose, camera-frame mocap hands.

Upstream (`ropedia-ai/xperience-10m`, HOMIE-toolkit `data_loader.py`): one `annotation.hdf5` per
upstream episode (~5 min at 20 fps) with `slam/{quat_wxyz,trans_xyz}` = world→body (SLAM/VIO,
metric, z up), `calibration/cam01/T_c0_b` (body → rectified stereo-left camera, per device),
`calibration/cam01/K` and `hand_mocap/*_joints_3d` (stereo-left camera frame, metres).

The root splits each upstream episode into chunks: the first chunks are episodes 0–13806 (one per
upstream episode, in upstream order), the continuations 13807+ follow in the same order.
`data/xperience-10m.upstream.parquet` maps every episode to its upstream episode, chunk and
frame offset, with that episode's `T_c0_b` (27 devices, constant per device):

- 12,692 first chunks match an upstream episode exactly by their first `camera_pose` row; 1,115
  (upstream episodes without SLAM) by the upstream order, 95 of those by their session (ep count
  and short-episode lengths);
- continuations: consecutive chunks whose lengths add up to the upstream frame count (12,411
  exact, 1,255 one frame short; 28 off by more than 10 frames, `length_residual`). Within a
  chain, 26.9k of 27.0k chunk boundaries continue the pose (median gap 3 mm).

- Intrinsics: `observation.hand_pose.camera` = 200/200/256/256 at 512×512, distortion 0, identical
  to upstream `calibration/cam01/K`.
- Pose: `publisher.observation.camera_pose` is the upstream `slam` world→body row as is (t, quat
  xyzw); the camera is `world_from_camera = inv(T_c0_b · body_from_world)` (HOMIE's own reading).
  Checked on the upstream sample: depth clouds of frames 1–5 s apart, moved by these poses, agree
  to 2–3 cm median (11 cm, 4 cm without T_c0_b); the rotation axis between frames agrees with the
  image (cos 0.97); the camera roll is 0° in the z-up world.
- Hands: `observation.hand_pose.*` (= upstream `hand_mocap` joints), camera frame, metres, 21 joints.
  The "41–58 px" hand error was the delivered video layout, not the hands: within a video file the
  segments are in upstream order while `meta/episodes` lists them in episode order, so most
  episodes played another chunk's footage (fixed by re-ordering the video files, priors
  `xperience-10m.video-starts.parquet`).
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pandas as pd

from r4r.ego.adapters import hand_pose
from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import from_pose7, invert
from r4r.ego.source import Root, column, episode_rows, info

KEY = "head"
UPSTREAM = Path(__file__).resolve().parents[1] / "data" / "xperience-10m.upstream.parquet"
LENS_VERDICT = {  # lens audit 2026-12-02
    "verification": "plausible",
    "verification_methods": ["plumb_line_scan"],
    "error_px": 2.0,
    "references": [
        "https://huggingface.co/datasets/ropedia-ai/xperience-10m",
        "https://huggingface.co/datasets/ropedia-ai/xperience-10m/discussions/11",
        "r4r lens audit 2026-12-02 (docs/ego-spec.md, Reliable values for every dataset)",
    ],
}
COLUMNS = (
    *hand_pose.COLUMNS,
    "publisher.observation.camera_pose",
    "publisher.observation.camera_pose_valid",
    "publisher.observation.mocap_valid",
    "publisher.observation.hand_valid",
)


@functools.cache
def upstream() -> pd.DataFrame:
    """Per episode: upstream session/episode, chunk, frame offset, device and `T_c0_b` (16, row-major)."""
    return pd.read_parquet(UPSTREAM).set_index("episode_index")


def world_from_camera(pose7: np.ndarray, valid: np.ndarray, t_c0_b: np.ndarray) -> np.ndarray:
    """Camera poses [T, 4, 4] from the SLAM world→body rows [T, 7] (xyzw), NaN where not valid."""
    body_from_world = from_pose7(np.where(valid[:, None], pose7, np.nan))
    out = invert(t_c0_b @ body_from_world)
    out[~np.isfinite(body_from_world).all((-1, -2))] = np.nan
    return out


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of the Xperience-10M root."""
    rows = episode_rows(root, episode, COLUMNS)
    lens, lens_notes = hand_pose.lens(rows)
    hands = hand_pose.hands(rows)
    source = upstream().loc[episode]
    t_c0_b = np.asarray(source["T_c0_b"], np.float64).reshape(4, 4)
    valid = column(rows, "publisher.observation.camera_pose_valid", 1)[:, 0] > 0
    pose = world_from_camera(column(rows, "publisher.observation.camera_pose", 7), valid, t_c0_b)
    publisher_valid = column(rows, "publisher.observation.hand_valid", 2) > 0
    return EgoEpisode(
        dataset="xperience-10m",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=pose,
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=True,
        metric=True,
        cameras=(
            Camera(
                key=KEY,
                lens=lens,
                source="upstream",
                head_from_camera=np.eye(4),
                calibration_info=LENS_VERDICT,
            ),
        ),
        hands=hands,
        hand_source="publisher:observation.hand_pose camera frame (upstream hand mocap, 21 joints)",
        notes={
            "pose": "upstream slam world→body through the device's cam01/T_c0_b",
            "upstream": f"{source['upstream_session']}/{source['upstream_episode']}",
            "chunk": int(source["chunk"]),
            "frame_offset": int(source["frame_offset"]),
            "device_id": str(source["device_id"]),
            "length_residual": int(source["length_residual"]),
            "camera_pose_valid": float(valid.mean()),
            "mocap_valid": float(column(rows, "publisher.observation.mocap_valid", 1).mean()),
            "hand_valid_matches_publisher": bool((publisher_valid == hands.valid).all()),
            **lens_notes,
        },
    )
