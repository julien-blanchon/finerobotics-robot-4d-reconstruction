"""Xperience-10M (Ropedia): rectified stereo-left head camera, camera-frame mocap hands (reports/g2.md).

- Intrinsics: `observation.hand_pose.camera` = 200/200/256/256 at 512×512, distortion 0, identical
  to upstream `calibration/cam01/K` (the rectified stereo pair; the delivered `head` video is
  upstream `stereo_left.mp4`).
- Pose: `publisher.observation.camera_pose` is most likely the raw SLAM world→body pose; the camera
  needs the per-device `calibration/cam01/T_c0_b`, which lives in each upstream episode's
  `annotation.hdf5`, and the root does not record which upstream episode it came from
  (`source/repository` None). Camera pose NaN.
- Hands: `observation.hand_pose.*` (= `publisher.observation.hand_joints` [2, 21, 3]), camera frame,
  metres, all 21 joints, from the upstream hand mocap (gloves) re-expressed in the camera;
  `hand_valid` per side. Published as is (`HAND_QA` in the feature info): against MediaPipe on
  the samples they sit 41–58 px (median, 512 px) off the hands in the image, a per-frame
  placement error of the mocap relative to the camera (hand size right, no lag within ±3 s, no
  per-episode rigid transform removes it). Not refitted to 2D detections: that would make the
  MediaPipe check circular.
"""

from __future__ import annotations

import numpy as np

from r4r.ego.adapters import hand_pose
from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.source import Root, column, episode_rows, info

KEY = "head"
HAND_QA = {
    "placement_error_px_512": [41, 58],
    "note": "upstream mocap hands vs the image: per-frame placement error (median 41-58 px at "
    "512 px on 5 samples vs MediaPipe), not a lag, focal or fixed extrinsic; published as is",
}
COLUMNS = (
    *hand_pose.COLUMNS,
    "publisher.observation.camera_pose_valid",
    "publisher.observation.mocap_valid",
    "publisher.observation.hand_valid",
)


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of the Xperience-10M root."""
    rows = episode_rows(root, episode, COLUMNS)
    lens, lens_notes = hand_pose.lens(rows)
    t = len(rows)
    hands = hand_pose.hands(rows)
    publisher_valid = column(rows, "publisher.observation.hand_valid", 2) > 0
    return EgoEpisode(
        dataset="xperience-10m",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=np.full((t, 4, 4), np.nan),
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=False,
        metric=True,
        cameras=(Camera(key=KEY, lens=lens, source="upstream", head_from_camera=np.eye(4)),),
        hands=hands,
        hand_source="publisher:observation.hand_pose camera frame (upstream hand mocap, 21 joints)",
        hand_qa=HAND_QA,
        notes={
            "pose": "NaN: camera_pose is SLAM world→body, needs the per-device cam01/T_c0_b of an unknown upstream episode",
            "camera_pose_valid": float(
                column(rows, "publisher.observation.camera_pose_valid", 1).mean()
            ),
            "mocap_valid": float(column(rows, "publisher.observation.mocap_valid", 1).mean()),
            "hand_valid_matches_publisher": bool((publisher_valid == hands.valid).all()),
            **lens_notes,
        },
    )
