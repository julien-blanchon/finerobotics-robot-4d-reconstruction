"""The finerobotics `observation.hand_pose.*` block shared by several roots (egoverse, xperience, hrdexdb).

Per side `observation.hand_pose.{left,right}_<joint>` [3] for the 21 OpenPose joints, in the frame
of the camera described by `observation.hand_pose.camera` `[fx fy cx cy w h]` (delivered pixels),
OpenCV axes, metres; `_joint_valid` [21], `_valid` [1], `_source` [1] (0: none),
`_wrist_rotation` [6] (first two rotation columns). `camera_distortion` is `[k1 k2 p1 p2]`
(OpenCV radtan without k3).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from r4r.ego.hands import OPENPOSE, Hands, hand_valid, unify
from r4r.ego.lens import Lens
from r4r.ego.source import column

if TYPE_CHECKING:
    import pandas as pd

PREFIX = "observation.hand_pose"
SIDES = ("left", "right")
COLUMNS = (
    f"{PREFIX}.camera",
    f"{PREFIX}.camera_distortion",
    *(f"{PREFIX}.{s}_{n}" for s in SIDES for n in OPENPOSE),
    *(f"{PREFIX}.{s}_{n}" for s in SIDES for n in ("joint_valid", "valid", "source")),
)


def lens(rows: pd.DataFrame) -> tuple[Lens, dict]:
    """The camera of the block (constant over the episode) and notes on what the spec form drops.

    `k1 k2` go to the pinhole's radial terms (k3 = 0); `p1 p2` are dropped, their largest pixel
    shift over the image is reported (`tangential_px`).
    """
    camera = column(rows, f"{PREFIX}.camera", 6)
    distortion = column(rows, f"{PREFIX}.camera_distortion", 4)
    assert np.allclose(camera, camera[0]), "per-frame K changes inside the episode"
    assert np.allclose(distortion, distortion[0]), "per-frame distortion changes inside the episode"
    fx, fy, cx, cy, width, height = camera[0]
    k1, k2, p1, p2 = distortion[0]
    out = Lens(
        model="pinhole",
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        coeffs=(k1, k2, 0.0),
        width=int(width),
        height=int(height),
    )
    return out, {"tangential_px": tangential_px(out, p1, p2), "p1p2": [float(p1), float(p2)]}


def tangential_px(lens: Lens, p1: float, p2: float) -> float:
    """Largest pixel shift of OpenCV tangential terms `p1 p2` over the image (corners)."""
    corners = np.array(
        [[0, 0], [lens.width - 1, 0], [0, lens.height - 1], [lens.width - 1, lens.height - 1]]
    )
    x = (corners[:, 0] - lens.cx) / lens.fx
    y = (corners[:, 1] - lens.cy) / lens.fy
    r2 = x * x + y * y
    dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return float(np.max(np.hypot(dx * lens.fx, dy * lens.fy)))


def joints(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Joints [T, 2, 21, 3] (camera frame), per-joint flags [T, 2, 21] and hand flags [T, 2]."""
    out = np.stack(
        [np.stack([column(rows, f"{PREFIX}.{s}_{n}", 3) for n in OPENPOSE], 1) for s in SIDES], 1
    )
    joint_flags = np.stack(
        [np.stack([np.asarray(v, bool) for v in rows[f"{PREFIX}.{s}_joint_valid"]]) for s in SIDES],
        1,
    )
    flags = np.stack(
        [
            np.array([bool(np.asarray(v).reshape(-1)[0]) for v in rows[f"{PREFIX}.{s}_valid"]])
            for s in SIDES
        ],
        1,
    )
    return out, joint_flags, flags


def hands(rows: pd.DataFrame, confidence: np.ndarray | None = None) -> Hands:
    """Unified hands from the block: valid where the hand flag is set and its flagged joints are finite."""
    positions, joint_flags, flags = joints(rows)
    valid = hand_valid(flags, positions, joint_flags)
    return unify(positions, joint_flags, valid, confidence)
