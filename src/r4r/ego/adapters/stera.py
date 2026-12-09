"""Stera-10M: head-mounted iPhone Pro, ARKit pose, WiLoR hands (reports/g3.md).

- Intrinsics: upstream per session `fpvlabs/stera-10m/<session>/calibrations/rgb_K.npy`, at 1280×720
  for most sessions but at 1920×1080 for some (5 sessions of 2026-05-06, e.g. session_data_20260506_131816:
  fx 1375.6, cx 960.0, cy 542.2; audit 2026-12-05): the source size is read per session from the
  principal point (`source_size`), for K and for WiLoR's `keypoints_rgb_px` alike; `rgb_D.npy` empty (plumb_bob without coefficients); the delivered video is 512×288.
- Pose: `camera_pose.rotation_matrix` (row-major) and `translation_m`: the ARKit camera link
  (OpenGL axes, `R_optical_to_link = diag(1, −1, −1)`) to the ARKit world (y up, metric). Row-major
  camera→world is the reading whose optical axis looks down at the hands (−0.7 to −0.95 vertical
  on samples; the transpose would look up), and the one that puts the hands' fingertips on the
  session's `mesh.ply` (median 3-4 cm from the surface on table-work samples, vs 0.5-1 m for the
  transpose). Tracking state ≠ 2 (ARKit `normal`) is lost.
- Hands: `joints_camera_m` [21 × 3], OpenCV camera frame, metres, OpenPose order (WiLoR);
  valid where `valid` and not all zero; `detector_confidence` as confidence. Projected with the
  session K they are ~15-20 % larger than WiLoR's own `keypoints_rgb_px` (the shape agrees to
  1-2 px after a per-hand scale): WiLoR's depth came from another focal. Each hand is moved
  rigidly to fit those 2D keypoints through K (`fit_translation`), which brings the error against
  an independent detector (MediaPipe) from 12-16 px to 5-8 px at 512 px. WiLoR's hand sizes
  are unreliable (wrist→middle tip 8.5–15.2 cm per episode, left and right differing by up to
  4 cm): each hand is then scaled about the camera centre so its median palm length (wrist →
  middle MCP, a rigid segment whatever the finger flexion) is 9.5 cm (`prior_scale`; projection
  unchanged). The first prior (2026-12-01) set the straight wrist→middle-tip distance to 18.5 cm,
  the extended-hand length: on flexed manipulating fingers it inflated the hands ~1.4× too far
  (orient-scale report 2026-12-04: hands world-static under the ARKit metric translation at scale
  1.39 pooled over 6 episodes; with the palm prior 1.00-1.11).
"""

from __future__ import annotations

import functools
import io
from typing import TYPE_CHECKING

import numpy as np

from r4r.ego.adapters.egoverse import frozen_head_track
from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import OPENGL_FROM_OPENCV, matrix_to_quat, transform
from r4r.ego.hands import fit_translation, hand_valid, to_openpose, unify
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, column, episode_meta, episode_rows, filesystem, info

if TYPE_CHECKING:
    import pandas as pd

UPSTREAM = "fpvlabs/stera-10m"
SOURCE_SIZE = (1280, 720)  # most sessions; see source_size
SOURCE_SIZES = ((1280, 720), (1920, 1080))
TRACKING_NORMAL = 2
COLUMNS = (
    "publisher.observation.camera_pose.rotation_matrix",
    "publisher.observation.camera_pose.translation_m",
    "publisher.observation.camera_pose.source_timestamp_s",
    "publisher.observation.camera_tracking.state",
    *(
        f"publisher.observation.hand.{side}.{name}"
        for side in ("left", "right")
        for name in ("joints_camera_m", "valid", "detector_confidence", "keypoints_rgb_px")
    ),
)
KEY = "ego"


@functools.cache
def session_calibration(session: str, revision: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upstream `rgb_K`, `rgb_D` and `R_optical_to_link` of a session."""
    arrays = []
    for name in ("rgb_K", "rgb_D", "R_optical_to_link"):
        with filesystem().open(
            f"datasets/{UPSTREAM}@{revision}/{session}/calibrations/{name}.npy"
        ) as handle:
            arrays.append(np.load(io.BytesIO(handle.read())))
    return arrays[0], arrays[1], arrays[2]


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of the Stera-10M root."""
    meta = episode_meta(root, episode)
    rows = episode_rows(root, episode, COLUMNS)
    features = info(root)["features"]
    height, width = features[f"observation.images.{KEY}"]["shape"][:2]

    k, distortion, optical_to_link = session_calibration(
        str(meta["source/session_id"]), str(meta["source/revision"])
    )
    assert distortion.size == 0 or not np.any(distortion), distortion
    assert np.allclose(optical_to_link, OPENGL_FROM_OPENCV), optical_to_link
    size = source_size(k)
    lens = Lens(
        model="pinhole",
        fx=k[0, 0],
        fy=k[1, 1],
        cx=k[0, 2],
        cy=k[1, 2],
        coeffs=(0.0, 0.0, 0.0),
        width=size[0],
        height=size[1],
    ).mapped(PixelMap.resize(*size, width, height), width, height)

    rotation = column(rows, "publisher.observation.camera_pose.rotation_matrix", 9).reshape(
        -1, 3, 3
    )
    translation = column(rows, "publisher.observation.camera_pose.translation_m", 3)
    world_from_head = transform(rotation, translation) @ transform(optical_to_link, np.zeros(3))
    state = rows["publisher.observation.camera_tracking.state"].to_numpy()
    world_from_head[state != TRACKING_NORMAL] = np.nan
    ok_head = np.isfinite(world_from_head).all((-1, -2))
    pose7 = np.full((len(world_from_head), 7), np.nan)
    if ok_head.any():
        pose7[ok_head, :3] = world_from_head[ok_head, :3, 3]
        pose7[ok_head, 3:] = matrix_to_quat(world_from_head[ok_head, :3, :3])
    frozen_reason = frozen_head_track(pose7, ok_head)
    if frozen_reason is not None:
        world_from_head[:] = np.nan

    prefix = "publisher.observation.hand"
    joints = np.stack(
        [
            column(rows, f"{prefix}.{s}.joints_camera_m", 63).reshape(-1, 21, 3)
            for s in ("left", "right")
        ],
        1,
    )
    joints, present = to_openpose(joints, "openpose")
    flags = np.stack([rows[f"{prefix}.{s}.valid"].to_numpy(bool) for s in ("left", "right")], 1)
    confidence = np.stack(
        [column(rows, f"{prefix}.{s}.detector_confidence", 1)[:, 0] for s in ("left", "right")], 1
    )
    valid = hand_valid(flags, joints, present)
    keypoints = _keypoints(rows, width, height, size)
    refit = fit_translation(lens, joints, keypoints, valid)
    depth_ratio = refit[..., 0, 2][valid] / joints[..., 0, 2][valid]
    refit, scale = prior_scale(refit, valid)
    stamps = rows["publisher.observation.camera_pose.source_timestamp_s"].to_numpy(float)
    return EgoEpisode(
        dataset="stera-10m",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_head,
        world_up=np.array([0.0, 1.0, 0.0]),
        gravity_aligned=True,
        metric=True,
        cameras=(Camera(key=KEY, lens=lens, source="upstream", head_from_camera=np.eye(4)),),
        hands=unify(refit, present, valid, confidence),
        hand_source="publisher:wilor-openpose21-camera, translation refit to keypoints_rgb_px, "
        "each hand scaled about the camera centre to the adult palm-length prior (9.5 cm)",
        hand_qa={"metric_scale": METRIC_SCALE},
        keypoints_2d=keypoints,
        notes={
            "source_frame": "ARKit world y-up; camera link OpenGL, R_optical_to_link diag(1,-1,-1); rotation_matrix row-major camera→world",
            "head": "ego camera",
            "session": str(meta["source/session_id"]),
            "source_size": list(size),
            "tracking_not_normal": float((state != TRACKING_NORMAL).mean()),
            "pose_dt_s": np.unique(np.round(np.diff(stamps), 3)).tolist()[:8],
            "hands_valid_flag_but_zero": float((flags & ~valid).mean()),
            "hand_scale_factor": scale.tolist(),
            "hand_depth_ratio_refit": np.percentile(depth_ratio, [10, 50, 90]).tolist()
            if len(depth_ratio)
            else None,
            **(
                {"pose": f"none: {frozen_reason}", "frozen_slam": True}
                if frozen_reason is not None
                else {}
            ),
        },
    )


PALM_LENGTH_PRIOR_M = 0.095  # wrist -> middle MCP: xperience glove mocap 9.4-9.5 cm (orient-scale report 2026-12-04)
PALM = (0, 9)  # OpenPose joints: wrist, middle-finger MCP
METRIC_SCALE = (
    "prior (WiLoR monocular depth unreliable: 8.5–15.2 cm observed): each hand scaled about the "
    "camera centre so its per-episode median palm length (wrist→middle MCP, flexion-invariant) is "
    "9.5 cm (2D unchanged); factors in meta/episodes r4r/hands/scale_factor. Check: hands static in "
    "the world under the ARKit metric translation at scale 1.00-1.11 (pooled, 6 episodes; the "
    "earlier 18.5 cm wrist→middle-tip prior gave 1.39: hands too far)"
)


def prior_scale(joints: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hands [T, 2, 21, 3] (camera frame) each scaled about the camera centre so that the median
    palm length (wrist→middle MCP) over its valid frames is `PALM_LENGTH_PRIOR_M`; the projection
    is unchanged. Returns the joints and the factors [2] (NaN for a hand never valid)."""
    out, factors = joints.copy(), np.full(2, np.nan)
    for side in (0, 1):
        hand = joints[valid[:, side], side]
        length = np.linalg.norm(hand[:, PALM[1]] - hand[:, PALM[0]], axis=-1)
        length = length[np.isfinite(length) & (length > 0)]
        if len(length):
            factors[side] = PALM_LENGTH_PRIOR_M / float(np.median(length))
            out[:, side] *= factors[side]
    return out, factors


def source_size(k: np.ndarray) -> tuple[int, int]:
    """The image size a session's `rgb_K` belongs to: the candidate whose centre is nearest the
    principal point; refused unless cx/W and cy/H are both within 0.4-0.6."""
    size = min(SOURCE_SIZES, key=lambda s: abs(k[0, 2] / s[0] - 0.5) + abs(k[1, 2] / s[1] - 0.5))
    rx, ry = k[0, 2] / size[0], k[1, 2] / size[1]
    assert 0.4 <= rx <= 0.6 and 0.4 <= ry <= 0.6, (k, size)
    return size


def _keypoints(
    rows: pd.DataFrame, width: int, height: int, size: tuple[int, int] = SOURCE_SIZE
) -> np.ndarray:
    """Publisher 2D keypoints [T, 2, 21, 2] in delivered pixels (WiLoR, at the session's source
    size: the same as its `rgb_K`)."""
    m = PixelMap.resize(*size, width, height)
    uv = np.stack(
        [
            column(rows, f"publisher.observation.hand.{s}.keypoints_rgb_px", 42).reshape(-1, 21, 2)
            for s in ("left", "right")
        ],
        1,
    )
    return np.stack([uv[..., 0] * m.ax + m.bx, uv[..., 1] * m.ay + m.by], -1)
