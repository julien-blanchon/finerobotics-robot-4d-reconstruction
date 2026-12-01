"""Frames of egocentric sources: axis conventions, quaternion order, the gravity-aligned episode frame.

Transforms are 4×4 `a_from_b` (`x_a = a_from_b @ x_b`). Camera frames are OpenCV (x right, y down,
z forward). A source's camera frame differs from OpenCV by a fixed rotation `source_from_opencv`
(`OPENGL_FROM_OPENCV` for ARKit/OpenGL cameras, `FLU_FROM_OPENCV` for x-forward rigs), so
`world_from_camera = world_from_source_camera @ source_from_opencv`.

The episode frame (docs/ego-spec.md): origin at the head at the first frame with a valid head pose,
z against gravity, x the head's forward direction there projected on the horizontal plane.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

type QuatOrder = Literal["xyzw", "wxyz"]

# Camera axes of a source convention, as columns in that convention: x_source = M @ x_opencv
OPENGL_FROM_OPENCV = np.diag([1.0, -1.0, -1.0])
FLU_FROM_OPENCV = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
# World axes: a y-up world (ARKit, OpenGL, Unity after the handedness flip) seen in a z-up one
ZUP_FROM_YUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
# Forward is undefined when the head's horizontal heading is shorter than this
MIN_HEADING = 1e-3


def quat_to_matrix(quat: np.ndarray, order: QuatOrder = "xyzw") -> np.ndarray:
    """Rotation matrices [..., 3, 3] of quaternions [..., 4] (normalised first)."""
    q = np.asarray(quat, np.float64)
    if order == "wxyz":
        q = q[..., [1, 2, 3, 0]]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = (q[..., i] for i in range(4))
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return np.stack([np.stack(row, -1) for row in rows], -2)


def matrix_to_quat(rotation: np.ndarray) -> np.ndarray:
    """Quaternions `xyzw` [..., 4] with `qw ≥ 0` of rotation matrices [..., 3, 3] (Shepperd)."""
    m = np.asarray(rotation, np.float64)
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    candidates = np.stack(
        [
            np.stack(
                [
                    m[..., 2, 1] - m[..., 1, 2],
                    m[..., 0, 2] - m[..., 2, 0],
                    m[..., 1, 0] - m[..., 0, 1],
                    1 + trace,
                ],
                -1,
            ),
            np.stack(
                [
                    1 + 2 * m[..., 0, 0] - trace,
                    m[..., 0, 1] + m[..., 1, 0],
                    m[..., 0, 2] + m[..., 2, 0],
                    m[..., 2, 1] - m[..., 1, 2],
                ],
                -1,
            ),
            np.stack(
                [
                    m[..., 0, 1] + m[..., 1, 0],
                    1 + 2 * m[..., 1, 1] - trace,
                    m[..., 1, 2] + m[..., 2, 1],
                    m[..., 0, 2] - m[..., 2, 0],
                ],
                -1,
            ),
            np.stack(
                [
                    m[..., 0, 2] + m[..., 2, 0],
                    m[..., 1, 2] + m[..., 2, 1],
                    1 + 2 * m[..., 2, 2] - trace,
                    m[..., 1, 0] - m[..., 0, 1],
                ],
                -1,
            ),
        ],
        -2,
    )
    # The candidate with the largest diagonal term is the best conditioned
    pick = np.argmax(np.stack([trace, m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]], -1), -1)
    q = np.take_along_axis(candidates, pick[..., None, None], -2)[..., 0, :]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(q[..., 3:4] < 0, -q, q)


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Rotation matrices [..., 3, 3] of axis-angle vectors [..., 3] (Rodrigues)."""
    v = np.asarray(rotvec, np.float64)
    theta = np.linalg.norm(v, axis=-1)[..., None, None]
    x, y, z = (v[..., i] for i in range(3))
    zero = np.zeros_like(x)
    k = np.stack([np.stack(r, -1) for r in ([zero, -z, y], [z, zero, -x], [-y, x, zero])], -2)
    small = theta < 1e-8
    a = np.where(small, 1 - theta**2 / 6, np.sin(theta) / np.where(small, 1, theta))
    b = np.where(small, 0.5 - theta**2 / 24, (1 - np.cos(theta)) / np.where(small, 1, theta**2))
    return np.eye(3) + a * k + b * (k @ k)


def matrix_to_rotvec(rotation: np.ndarray) -> np.ndarray:
    """Axis-angle vectors [..., 3] (angle in [0, π]) of rotation matrices [..., 3, 3]."""
    q = matrix_to_quat(rotation)
    norm = np.linalg.norm(q[..., :3], axis=-1, keepdims=True)
    angle = 2 * np.arctan2(norm, q[..., 3:4])
    scale = np.where(norm > 1e-12, angle / np.maximum(norm, 1e-12), 2.0)
    return q[..., :3] * scale


def transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """4×4 transforms [..., 4, 4] from rotations [..., 3, 3] and translations [..., 3]."""
    out = np.zeros((*rotation.shape[:-2], 4, 4))
    out[..., :3, :3] = rotation
    out[..., :3, 3] = translation
    out[..., 3, 3] = 1.0
    return out


def from_pose7(pose: np.ndarray, order: QuatOrder = "xyzw") -> np.ndarray:
    """4×4 transforms of `[x y z q…]` poses [..., 7]; NaN rows give NaN matrices."""
    finite = np.isfinite(pose).all(-1)
    identity = [0, 0, 0, 0, 0, 0, 1] if order == "xyzw" else [0, 0, 0, 1, 0, 0, 0]
    safe = np.where(finite[..., None], pose, identity)
    matrix = transform(quat_to_matrix(safe[..., 3:], order), safe[..., :3])
    return np.where(finite[..., None, None], matrix, np.nan)


def to_pose7(matrix: np.ndarray) -> np.ndarray:
    """`[x y z qx qy qz qw]` [..., 7] (`qw ≥ 0`) of 4×4 transforms; NaN rows stay NaN."""
    finite = np.isfinite(matrix).all((-1, -2))
    safe = np.where(finite[..., None, None], matrix, np.eye(4))
    out = np.concatenate([safe[..., :3, 3], matrix_to_quat(safe[..., :3, :3])], -1)
    return np.where(finite[..., None], out, np.nan)


def invert(matrix: np.ndarray) -> np.ndarray:
    """Inverse of rigid 4×4 transforms."""
    rotation = np.swapaxes(matrix[..., :3, :3], -1, -2)
    return transform(rotation, -(rotation @ matrix[..., :3, 3:4])[..., 0])


def apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """`matrix` [..., 4, 4] applied to points [..., N, 3]."""
    return points @ np.swapaxes(matrix[..., :3, :3], -1, -2) + matrix[..., None, :3, 3]


def head_forward(world_from_head: np.ndarray) -> np.ndarray:
    """Forward direction [..., 3] of an OpenCV head (camera) frame: `z − y` (optical axis + image up).

    Equals the optical axis for a level camera and stays defined for a camera looking straight down
    (22310db8's chest/head fisheye), where the optical axis has no horizontal part.
    """
    rotation = world_from_head[..., :3, :3]
    return rotation[..., :, 2] - rotation[..., :, 1]


def episode_from_world(
    world_from_head: np.ndarray, valid: np.ndarray, world_up: np.ndarray
) -> np.ndarray:
    """The episode frame (4×4 `episode_from_world`) of head poses [T, 4, 4] valid on [T].

    Origin: the head at the first valid frame; z: `world_up`; x: that frame's head forward,
    horizontal part.
    """
    first = int(np.flatnonzero(valid)[0])
    up = world_up / np.linalg.norm(world_up)
    forward = head_forward(world_from_head[first])
    heading = forward - (forward @ up) * up
    assert np.linalg.norm(heading) > MIN_HEADING, "head forward is vertical"
    x = heading / np.linalg.norm(heading)
    world_from_episode = transform(
        np.stack([x, np.cross(up, x), up], 1), world_from_head[first, :3, 3]
    )
    return invert(world_from_episode)
