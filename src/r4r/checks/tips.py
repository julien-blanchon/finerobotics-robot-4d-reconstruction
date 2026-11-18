"""Per-frame end-effector check: does the drawn gripper sit on the real one, in a window around
it? The robot-wide mask scores of `r4r.checks.masks` dilute a fingertip error over the whole
arm; here the comparison is restricted to a disk around each drawn TCP.

Per frame, scene camera and arm whose TCP is drawn in view, at 512 px wide (`WIDTH`):

- `ee_m2r`: the `Q`-th percentile of the distance from the mask's pixels inside the window to
  the drawn robot (capped at `CAP`): real robot (a fingertip, the gripper) with nothing drawn
  on it, e.g. a gripper drawn short or beside the real one;
- `ee_d2m`: the same percentile of the distance from the drawn arm's distal bodies inside the
  window to the mask: a drawn gripper where the image has no robot;
- `ee_shift`: the 2D shift (px) of the drawn distal bodies that best matches the mask inside
  the window (overlap minus spill, ± `REACH`);
- `ee_score`: max(`ee_m2r`, `ee_d2m`), the per-frame verdict's input.

The mask is SAM 3's "robot arm" (or any robot mask) of the frame at any size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from r4r.checks.scene import Scene, View

WIDTH = 512  # working width (px), as the click bar
RADIUS = 96  # window radius around the drawn TCP (px at 512)
CAP = 64.0  # distances capped here (px at 512)
Q = 90  # percentile of the window's distances
REACH = 48  # shift search (px at 512)
DISTAL = 0.12  # m: bodies within this of an arm's TCP (median over the episode) are its gripper
MIN_PIXELS = 20  # window pixels needed for a percentile


def arm_bodies(scene: Scene, distance: float = DISTAL) -> list[set[int]]:
    """Per end effector (the order of `scene.effectors`): bodies whose origin lies within
    `distance` of its TCP (median over the episode)."""

    if scene.effectors is None:
        return []
    origins = scene.world_from_body[:, :, :3, 3]  # [T, L, 3]
    out = []
    for a in range(scene.effectors.shape[1]):
        gap = np.linalg.norm(origins - scene.effectors[:, a][:, None], axis=-1)  # [T, L]
        near = np.nanmedian(gap, axis=0)
        out.append({int(b) for b in np.flatnonzero(near < distance)})
    return out


def tcp_pixels(scene: Scene, view: View, t: int, scale: float) -> np.ndarray:
    """Pixels [A, 2] at `scale` of every TCP at timestep `t` (NaN behind the camera)."""

    from r4r.checks.render import project

    out = np.full((0 if scene.effectors is None else scene.effectors.shape[1], 2), np.nan)
    if scene.effectors is None or not view.calibrated(t):
        return out
    pose = view.camera_from_world[t]
    for a, p in enumerate(scene.effectors[t]):
        if not np.isfinite(p).all():
            continue
        local = pose[:3, :3] @ p + pose[:3, 3]
        if local[2] > 0.02:
            out[a] = project(view, t, local[None], scale)[0]
    return out


def _shift(field: np.ndarray, drawn: np.ndarray, reach: int) -> float:
    import cv2

    if drawn.sum() == 0:
        return float("nan")
    padded = cv2.copyMakeBorder(field, reach, reach, reach, reach, cv2.BORDER_CONSTANT, value=-1.0)
    score = cv2.matchTemplate(padded, drawn.astype(np.float32), cv2.TM_CCORR)
    row, col = np.unravel_index(int(np.argmax(score)), score.shape)
    return float(np.hypot(row - reach, col - reach))


def frame_scores(
    scene: Scene,
    view: View,
    t: int,
    mask: np.ndarray,
    bodies: list[set[int]] | None = None,
    radius: float = RADIUS,
) -> dict[str, list[float]] | None:
    """Per arm (the order of `scene.effectors`), the window scores of one frame (module doc);
    NaN for an arm whose TCP is not drawn inside the image. None when no arm is in view."""

    import cv2

    from r4r.checks.render import silhouette

    if scene.effectors is None or not view.calibrated(t):
        return None
    scale = WIDTH / view.size[0]
    h = round(view.size[1] * scale)
    tips = tcp_pixels(scene, view, t, scale)
    inside = np.isfinite(tips).all(1) & (tips[:, 0] >= 0) & (tips[:, 0] < WIDTH)
    inside &= (tips[:, 1] >= 0) & (tips[:, 1] < h)
    if not inside.any():
        return None
    small = cv2.resize(mask.astype(np.uint8), (WIDTH, h), interpolation=cv2.INTER_NEAREST) > 0
    robot = silhouette(scene, view, t, scale, (h, WIDTH)) > 0
    to_robot = np.minimum(cv2.distanceTransform((~robot).astype(np.uint8), cv2.DIST_L2, 5), CAP)
    to_mask = np.minimum(cv2.distanceTransform((~small).astype(np.uint8), cv2.DIST_L2, 5), CAP)
    field = np.where(small, 1.0, -1.0).astype(np.float32)
    bodies = bodies if bodies is not None else arm_bodies(scene)
    yy, xx = np.mgrid[0:h, 0:WIDTH]
    nan = float("nan")
    out: dict[str, list[float]] = {k: [] for k in ("ee_m2r", "ee_d2m", "ee_shift", "ee_score")}
    for a, (u, v) in enumerate(tips):
        if not inside[a]:
            for k in out:
                out[k].append(nan)
            continue
        window = (xx - u) ** 2 + (yy - v) ** 2 <= radius * radius
        part = silhouette(scene, view, t, scale, (h, WIDTH), bodies[a]) > 0 if bodies[a] else robot
        m = small & window
        d = part & window
        m2r = float(np.percentile(to_robot[m], Q)) if m.sum() >= MIN_PIXELS else 0.0
        d2m = float(np.percentile(to_mask[d], Q)) if d.sum() >= MIN_PIXELS else nan
        x0, x1 = int(max(u - radius, 0)), int(min(u + radius + 1, WIDTH))
        y0, y1 = int(max(v - radius, 0)), int(min(v + radius + 1, h))
        shift = _shift(field[y0:y1, x0:x1], d[y0:y1, x0:x1], REACH) if d.any() else nan
        out["ee_m2r"].append(m2r)
        out["ee_d2m"].append(d2m)
        out["ee_shift"].append(shift)
        out["ee_score"].append(float(np.nanmax([m2r, d2m])) if np.isfinite(d2m) else m2r)
    return out
