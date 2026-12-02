"""EgoVerse (WAM/Psi) aria and mecka roots: per-episode pinhole K, camera-frame wrist + fingertips (reports/g2.md).

- Intrinsics: `observation.hand_pose.camera` `[fx fy cx cy w h]` in delivered pixels, constant per
  episode; `camera_distortion` all zero. These columns were added by the finerobotics conversion
  (the upstream WAM/Psi LeRobot has only `action` [48]); their origin is not recorded. Three
  devices: Aria (213.46/212.26/254.46/191.64 at 512×384), the "scale" device
  (139.73/157.81/259.37/205.71 at 512×384, non-square, visibly barrel-distorted) and Mecka
  (201.29/199.04/255.70/145.80 at 512×288).
- Lens per device (lens audit 2026-12-02): Aria is replaced by EgoVerse's exact render K
  (`aria_utils.py`: projectaria `get_linear_camera_calibration`, f 266.51 at 640×480, centred,
  undistorted, rot90 -> 213.207/213.207/255.5/191.5 at 512×384, source `upstream`, verified).
  "scale" keeps the delivered K but is `suspect`: EgoVerse's code constant `SCALE_INTRINSICS`
  gives 171.3/205.6 at 512, while the published 3D hands against MediaPipe fit fx 140-143 (ours
  139.7) and fy 172-181 (ours 157.8), so neither value set is confirmed; per-episode K live in
  EgoVerse's zarr.json (not reachable without their bucket credentials). Mecka keeps the
  delivered K (EgoVerse `MECKA_INTRINSICS` within 1.8 px: verified).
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


ARIA_LENS = (213.207, 213.207, 255.5, 191.5)  # EgoVerse aria_utils.py, at 512×384
EGOVERSE_CODE = "https://github.com/GaTech-RL2/EgoVerse/blob/main/egomimic/rldb/embodiment/human.py"
AUDIT = "r4r lens audit 2026-12-02 (docs/ego-spec.md, Reliable values for every dataset)"
VERDICTS = {
    "aria": {
        "verification": "verified",
        "verification_methods": ["upstream_code", "plumb_line_scan"],
        "error_px": 1.5,
        "references": [
            "https://github.com/GaTech-RL2/EgoVerse/blob/main/egomimic/scripts/aria_process/aria_utils.py",
            EGOVERSE_CODE,
            "https://facebookresearch.github.io/projectaria_tools/docs/tech_insights/camera_intrinsic_models",
            AUDIT,
        ],
    },
    "scale": {
        "verification": "suspect",
        "verification_methods": ["upstream_code", "plumb_line_scan", "visual_inspection", "hand_self_calibration"],
        "error_px": 50.0,
        "references": [EGOVERSE_CODE, AUDIT],
        "note": "EgoVerse SCALE_INTRINSICS 171.3/205.6 at 512 vs delivered 139.7/157.8; hands vs "
        "MediaPipe fit fx 140-143, fy 172-181; weak barrel distortion visible, distortion 0",
    },
    "mecka": {
        "verification": "verified",
        "verification_methods": ["upstream_code", "plumb_line_scan", "hand_self_calibration"],
        "error_px": 2.0,
        "references": [EGOVERSE_CODE, AUDIT],
    },
}


def calibration_info(devices: set[str]) -> dict:
    """The root's `camera.calibration` verdict: the device's, or per device (worst on top)."""
    if len(devices) == 1:
        return VERDICTS[next(iter(devices))]
    order = ("verified", "plausible", "suspect", "unknown")
    worst = max(devices, key=lambda d: order.index(VERDICTS[d]["verification"]))
    return {**{k: VERDICTS[worst][k] for k in ("verification", "verification_methods", "error_px", "references")},
            "verification_scope": "worst device of the root", "devices": {d: VERDICTS[d] for d in sorted(devices)}}


ROOT_DEVICES = {"aria": {"aria", "scale"}, "mecka": {"mecka"}}


def device(fx: float, fy: float) -> str:
    """The capture device of a K (nearest of the known focal pairs)."""
    return min(DEVICES, key=lambda d: np.hypot(fx - DEVICES[d][0], fy - DEVICES[d][1]))


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of an egoverse root (aria or mecka)."""
    meta = episode_meta(root, episode)
    rows = episode_rows(root, episode, hand_pose.COLUMNS)
    lens, lens_notes = hand_pose.lens(rows)
    t = len(rows)
    found = device(lens.fx, lens.fy)
    source = "recorded"
    if found == "aria":
        lens_notes["delivered_k"] = [lens.fx, lens.fy, lens.cx, lens.cy]
        lens = lens.with_vector(np.array([*ARIA_LENS, 0.0, 0.0, 0.0]))
        source = "upstream"
    name = root.root.rsplit("/", 1)[-1]
    return EgoEpisode(
        dataset=f"egoverse-{name}",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=np.full((t, 4, 4), np.nan),
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=False,
        metric=True,
        cameras=(
            Camera(
                key=KEY,
                lens=lens,
                source=source,
                head_from_camera=np.eye(4),
                calibration_info=calibration_info(ROOT_DEVICES.get(name, {found})),
            ),
        ),
        hands=hand_pose.hands(rows),
        hand_source="publisher:observation.hand_pose camera frame, wrist + 5 tips",
        notes={
            "device": found,
            "upstream_episode_uid": str(meta.get("source/episode_uid")),
            "pose": "none in root or upstream",
            **lens_notes,
        },
    )
