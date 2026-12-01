"""Unified hands: source joint sets to OpenPose 21, validity, MANO fit, wrist pose, end effectors.

The unified joints are OpenPose / FreiHAND / MediaPipe order (`OPENPOSE`), metres, OpenCV axes, in
the main camera's frame, hand axis `[left, right]` (docs/ego-spec.md). A source's joint set maps
by an index table (`MAPS`, -1: the source lacks the joint).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from r4r.ego.frames import apply, from_pose7, matrix_to_quat, to_pose7

if TYPE_CHECKING:
    from r4r.ego.lens import Lens
    from r4r.ego.mano import ManoModel

OPENPOSE = (
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)  # fmt: skip
EDGES = tuple((0 if j % 4 == 1 else j - 1, j) for j in range(1, 21))
TIPS = (4, 8, 12, 16, 20)
THUMB_TIP, INDEX_TIP = 4, 8
# Source index of each OpenPose joint (reports/vidihand2.md § 4)
MAPS: dict[str, tuple[int, ...]] = {
    "openpose": tuple(range(21)),
    # ViDiHand2 / MANO: 16 kinematic joints (wrist, index, middle, pinky, ring, thumb), then the tips
    "mano": (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20),
    # OpenXR XR_EXT_hand_tracking / HoloLens 2 (0 palm, 1 wrist, thumb metacarpal = CMC)
    "openxr26": (1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25),
    # visionOS ARKit HandSkeleton (27; EgoDex's 25 per hand share the first 25)
    "arkit27": (0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24),
    # Aria MPS (tips 0-4, wrist 5, then thumb, index, middle, ring, pinky; no thumb CMC)
    "aria21": (5, -1, 6, 7, 0, 8, 9, 10, 1, 11, 12, 13, 2, 14, 15, 16, 3, 17, 18, 19, 4),
}


@dataclass(frozen=True, slots=True, kw_only=True)
class Hands:
    """Unified hands over T frames: joints [T, 2, 21, 3] in the main camera frame (NaN unknown)."""

    joints: np.ndarray
    valid: np.ndarray  # [T, 2]
    joint_valid: np.ndarray  # [T, 2, 21]
    confidence: np.ndarray  # [T, 2], NaN where not valid


def none(length: int) -> Hands:
    """No hands over `length` frames (a source without hand tracking)."""
    return Hands(
        joints=np.full((length, 2, 21, 3), np.nan),
        valid=np.zeros((length, 2), bool),
        joint_valid=np.zeros((length, 2, 21), bool),
        confidence=np.full((length, 2), np.nan),
    )


def to_openpose(joints: np.ndarray, source: str) -> tuple[np.ndarray, np.ndarray]:
    """Joints [..., J, 3] of a source set in OpenPose order [..., 21, 3], and which the source has."""
    index = np.array(MAPS[source])
    present = index >= 0
    out = np.where(present[:, None], joints[..., np.maximum(index, 0), :], np.nan)
    return out, np.broadcast_to(present, out.shape[:-1]).copy()


def from_openpose(joints: np.ndarray, source: str) -> np.ndarray:
    """Inverse of `to_openpose` for a set with all 21 joints (e.g. back to MANO order)."""
    index = np.array(MAPS[source])
    assert (index >= 0).all() and len(index) == joints.shape[-2], source
    out = np.empty_like(joints)
    out[..., index, :] = joints
    return out


def hand_valid(flag: np.ndarray, joints: np.ndarray, joint_valid: np.ndarray) -> np.ndarray:
    """Spec validity [...]: publisher flag set, and the hand's joints not all zero and finite."""
    present = np.where(joint_valid[..., None], joints, np.nan)
    finite = np.isfinite(present).all(-1) | ~joint_valid
    nonzero = (np.abs(np.nan_to_num(present)) > 0).any((-1, -2))
    return flag.astype(bool) & finite.all(-1) & nonzero & joint_valid.any(-1)


def unify(
    joints: np.ndarray, joint_valid: np.ndarray, valid: np.ndarray, confidence: np.ndarray | None
) -> Hands:
    """`Hands` with NaN wherever a hand or joint is not valid (confidence 1.0 if the source has none)."""
    joint_valid = joint_valid & valid[..., None] & np.isfinite(joints).all(-1)
    conf = (
        np.ones(valid.shape)
        if confidence is None
        else np.where(np.isfinite(confidence), confidence, 1.0)
    )
    return Hands(
        joints=np.where(joint_valid[..., None], joints, np.nan),
        valid=valid,
        joint_valid=joint_valid,
        confidence=np.where(valid, conf, np.nan),
    )


MANO_NOT_FITTED = "not fitted (planned: batched fit / ViDiHand2 pass)"


def fit_mano(model: ManoModel | None, hands: Hands) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """ViDiHand2's MANO fit of the unified hands, and its per-hand joint error [T, 2] (mm, valid joints).

    Joints go to MANO order for the fit and the fitted joints come back to OpenPose order.
    `model` None: not fitted (user decision 2026-12-01, the fit is ~99 % of the export's compute):
    every parameter NaN, `valid` false.
    """
    if model is None:
        t = len(hands.joints)
        nan = lambda *shape: np.full((t, 2, *shape), np.nan)  # noqa: E731
        fitted = {"global_orient": nan(3), "hand_pose": nan(45), "betas": nan(10),
                  "transl": nan(3), "valid": np.zeros((t, 2), bool)}  # fmt: skip
        return fitted, np.full((t, 2), np.nan)
    mano_order = from_openpose(np.nan_to_num(hands.joints), "mano")
    mask = from_openpose(hands.joint_valid[..., None].astype(float), "mano")[..., 0] > 0
    fitted = model.joint2mano(np.where(mask[..., None], mano_order, np.nan), hands.valid, mask)
    back = to_openpose(model.mano2joint(fitted), "mano")[0]
    error = np.linalg.norm(back - hands.joints, axis=-1) * 1000
    count = hands.joint_valid.sum(-1)
    error = np.where(hands.joint_valid, error, 0).sum(-1) / np.maximum(count, 1)
    return fitted, np.where(fitted["valid"], error, np.nan)


# Palm frame joints (OpenPose order)
WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17
WRIST_FRAME = (
    "palm frame: origin the wrist joint; x toward the middle MCP; z the palm normal toward the "
    "back of the hand (right hand: (pinky MCP - wrist) x (index MCP - wrist); left hand mirrored: "
    "(index MCP - wrist) x (pinky MCP - wrist)), made orthogonal to x; y = z x x (right-handed, "
    "both hands); NaN unless wrist, index, middle and pinky MCP are valid"
)


def palm_rotation(joints: np.ndarray, side: int) -> np.ndarray:
    """Rotation matrices [..., 3, 3] (columns x y z) of the palm frame (`WRIST_FRAME`) of hand
    `side` (0 left, 1 right) from its joints [..., 21, 3]; NaN where degenerate."""
    wrist = joints[..., WRIST, :]
    x = joints[..., MIDDLE_MCP, :] - wrist
    index, pinky = joints[..., INDEX_MCP, :] - wrist, joints[..., PINKY_MCP, :] - wrist
    z = np.cross(pinky, index) if side == 1 else np.cross(index, pinky)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = x / np.linalg.norm(x, axis=-1, keepdims=True)
        z = z - (z * x).sum(-1, keepdims=True) * x
        z = z / np.linalg.norm(z, axis=-1, keepdims=True)
    y = np.cross(z, x)
    return np.stack([x, y, z], -1)


def wrist_pose(hands: Hands, mano: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """`[x y z qx qy qz qw]` [T, 2, 7] in the camera frame: the wrist joint and the palm frame's
    orientation (`WRIST_FRAME`, user decision 2026-12-01: not MANO's root orientation, so it
    does not need the MANO fit). `mano` is unused (kept for callers)."""
    del mano
    out = np.full((*hands.joints.shape[:2], 7), np.nan)
    need = list((WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP))
    for side in (0, 1):
        joints = hands.joints[:, side]
        ok = hands.valid[:, side] & hands.joint_valid[:, side][:, need].all(-1)
        rotation = palm_rotation(np.where(ok[:, None, None], joints, 0.0), side)
        ok &= np.isfinite(rotation).all((-1, -2))
        safe = np.where(ok[:, None, None], rotation, np.eye(3))
        pose = np.concatenate([joints[:, WRIST], matrix_to_quat(safe)], -1)
        out[:, side] = np.where(ok[:, None], pose, np.nan)
    return out


def end_effectors(
    hands: Hands, wrist: np.ndarray, episode_from_camera: np.ndarray
) -> dict[str, np.ndarray]:
    """Hands as end effectors in the episode frame: per side `pose` [T, 7], `fingertips` [T, 5, 3], `aperture` [T].

    `episode_from_camera` [T, 4, 4] is the main camera's pose (NaN where tracking is lost).
    """
    out = {}
    for side, name in enumerate(("left", "right")):
        camera_from_wrist = from_pose7(wrist[:, side])
        pose = to_pose7(episode_from_camera @ camera_from_wrist)
        tips = apply(episode_from_camera, hands.joints[:, side, list(TIPS)])
        aperture = np.linalg.norm(
            hands.joints[:, side, THUMB_TIP] - hands.joints[:, side, INDEX_TIP], axis=-1
        )
        out[f"{name}.pose"] = pose
        out[f"{name}.fingertips"] = tips
        out[f"{name}.aperture"] = aperture[:, None]
    return out


def fit_translation(
    lens: Lens, joints: np.ndarray, pixels: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Hands [..., 21, 3] moved rigidly so their pinhole projection best matches `pixels` [..., 21, 2].

    For a monocular estimate whose shape is right but whose depth came from another focal (WiLoR's
    translation): solve `t` in `u (z + tz) = fx (x + tx) + cx (z + tz)` (and v) by linear least
    squares per hand; shape and size stay metric. Hands without ≥ 4 finite pairs or not `valid`
    are returned unchanged.
    """
    assert lens.model == "pinhole" and not any(lens.coeffs), "an ideal pinhole is needed"
    out = joints.copy()
    flat_j, flat_p = joints.reshape(-1, 21, 3), pixels.reshape(-1, 21, 2)
    flat_out, flat_v = out.reshape(-1, 21, 3), valid.reshape(-1)
    for h in np.flatnonzero(flat_v):
        ok = np.isfinite(flat_j[h]).all(-1) & np.isfinite(flat_p[h]).all(-1)
        if ok.sum() < 4:
            continue
        x, y, z = flat_j[h, ok].T
        u, v = flat_p[h, ok].T
        a = np.zeros((2 * len(x), 3))
        b = np.zeros(2 * len(x))
        a[0::2, 0], a[0::2, 2], b[0::2] = lens.fx, lens.cx - u, (u - lens.cx) * z - lens.fx * x
        a[1::2, 1], a[1::2, 2], b[1::2] = lens.fy, lens.cy - v, (v - lens.cy) * z - lens.fy * y
        t, *_ = np.linalg.lstsq(a, b, rcond=None)
        flat_out[h] = flat_j[h] + t
    return out
