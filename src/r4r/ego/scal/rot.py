"""Pose check of an SfM focal: relative rotation angles of the reconstruction against the recorded
camera pose's (frames `gap` apart turning more than `min_deg`). Image rotation angles scale about as
1/focal, so `f_pose = f_sfm · median(angle_sfm / angle_pose)`. Angles are frame independent: no
camera-from-pose alignment is needed. Needs a recorded per-frame camera pose (synchronised)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def angle_ratio(names: list[str], cam_from_world_rotvec: np.ndarray, pose: np.ndarray, gap: int = 5,
                min_deg: float = 2.0) -> tuple[float, int]:  # fmt: skip
    """Median SfM/pose rotation angle ratio over frame pairs and the pair count. `pose` rows are the
    clip's recorded `x y z qx qy qz qw` (camera to world), indexed by the image number."""
    idx = [int(n.split(".")[0]) for n in names]
    pos = {k: i for i, k in enumerate(idx)}
    sfm = Rotation.from_rotvec(cam_from_world_rotvec)
    rec = Rotation.from_quat(np.asarray(pose)[idx, 3:7]).inv()
    ratios = []
    for k in idx:
        if k + gap not in pos:
            continue
        i, j = pos[k], pos[k + gap]
        p = (rec[j] * rec[i].inv()).magnitude()
        if np.degrees(p) > min_deg and np.isfinite(p):
            ratios.append((sfm[j] * sfm[i].inv()).magnitude() / p)
    return (float(np.median(ratios)) if ratios else float("nan"), len(ratios))


def pose_focal(best_dir: str, pose: list) -> dict:
    import pycolmap

    from r4r.ego.scal import ba

    rec = pycolmap.Reconstruction(best_dir)
    clip = ba.from_reconstruction(rec)
    cam = next(iter(rec.cameras.values()))
    f = float(np.mean([cam.focal_length_x, cam.focal_length_y]))
    ratio, n = angle_ratio(clip.names, clip.rotvec, np.array(pose))
    return {"f_sfm": f, "ratio": ratio, "pairs": n, "f_pose": f * ratio}
