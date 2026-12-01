"""EgoVerse (WAM/Psi) aria and mecka roots: per-episode pinhole K, camera-frame wrist + fingertips (reports/g2.md).

- Intrinsics: `observation.hand_pose.camera` `[fx fy cx cy w h]` in delivered pixels, constant per
  episode; `camera_distortion` all zero. These columns were added by the finerobotics conversion
  (the upstream WAM/Psi LeRobot has only `action` [48]); their origin is not recorded. Three
  devices: Aria (213.46/212.26/254.46/191.64 at 512×384), the "scale" device
  (139.73/157.81/259.37/205.71 at 512×384, non-square, visibly barrel-distorted) and Mecka
  (201.29/199.04/255.70/145.80 at 512×288).
- Pose: none in the root or upstream. Camera pose NaN; the hands stay in the camera frame.
- Hands: `observation.hand_pose.*` camera frame (OpenCV, m); only the wrist and the five tips are
  valid (`joint_valid`), the other 15 joints are NaN.
"""

from __future__ import annotations

import numpy as np

from r4r.ego.adapters import hand_pose
from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.source import Root, episode_meta, episode_rows, info

KEY = "front"
DEVICES = {
    "aria": (213.46, 212.26),
    "scale": (139.73, 157.81),
    "mecka": (201.29, 199.04),
}


def device(fx: float, fy: float) -> str:
    """The capture device of a K (nearest of the known focal pairs)."""
    return min(DEVICES, key=lambda d: np.hypot(fx - DEVICES[d][0], fy - DEVICES[d][1]))


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of an egoverse root (aria or mecka)."""
    meta = episode_meta(root, episode)
    rows = episode_rows(root, episode, hand_pose.COLUMNS)
    lens, lens_notes = hand_pose.lens(rows)
    t = len(rows)
    return EgoEpisode(
        dataset=f"egoverse-{root.root.rsplit('/', 1)[-1]}",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=np.full((t, 4, 4), np.nan),
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=False,
        metric=True,
        cameras=(Camera(key=KEY, lens=lens, source="recorded", head_from_camera=np.eye(4)),),
        hands=hand_pose.hands(rows),
        hand_source="publisher:observation.hand_pose camera frame, wrist + 5 tips",
        notes={
            "device": device(lens.fx, lens.fy),
            "upstream_episode_uid": str(meta.get("source/episode_uid")),
            "pose": "none in root or upstream",
            **lens_notes,
        },
    )
