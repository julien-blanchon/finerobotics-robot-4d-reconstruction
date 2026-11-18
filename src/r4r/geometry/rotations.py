"""Rotations from recorded orientation columns, and their yaw-pitch-roll angles.

Datasets record an orientation as Euler angles, a quaternion, a rotation vector, a matrix or
a 6D rotation; `from_columns` turns any of them into rotation matrices, `zyx_angles` back into
the three hinge angles of a `Rz(yaw) Ry(pitch) Rx(roll)` chain.

Ref: Zhou et al., On the Continuity of Rotation Representations in Neural Networks,
arXiv:1812.07035 (the 6D rotation).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch

from r4r.geometry import se3

if TYPE_CHECKING:
    from torch import Tensor

# `euler_<seq>`: three angles about the axes of `seq`, SciPy's convention (lower case
# extrinsic: `euler_xyz` is `rpy`; upper case intrinsic: `euler_ZYX` is the same rotation)
type RotationKind = (
    Literal["rpy", "quat_xyzw", "quat_wxyz", "rotvec", "matrix", "rot6d", "rot6d_rows"] | str
)


def from_columns(values: Tensor[[int, int]], kind: RotationKind) -> Tensor[[int, 3, 3]]:
    """Rotation matrices of recorded orientation columns `values` `[T, k]`: `rpy` (roll,
    pitch, yaw; `R = Rz(yaw) Ry(pitch) Rx(roll)`), `euler_<seq>`, `quat_xyzw`, `quat_wxyz`,
    `rotvec` (axis-angle), `matrix` (nine columns, row by row), `rot6d` (the first two columns
    of the matrix, orthonormalised; `rot6d_rows`: its first two rows)."""

    if kind == "rpy":
        roll, pitch, yaw = values.unbind(1)
        return about("z", yaw) @ about("y", pitch) @ about("x", roll)
    if kind.startswith("euler_"):
        return euler_rotation(values, kind.removeprefix("euler_"))
    if kind == "matrix":
        return values.reshape(-1, 3, 3)
    if kind in ("rot6d", "rot6d_rows"):
        first = torch.nn.functional.normalize(values[:, :3], dim=1)
        second = values[:, 3:6] - (first * values[:, 3:6]).sum(1, keepdim=True) * first
        second = torch.nn.functional.normalize(second, dim=1)
        columns = torch.stack((first, second, torch.linalg.cross(first, second)), 2)
        return columns if kind == "rot6d" else columns.transpose(1, 2)
    if kind == "rotvec":
        return se3.so3_exp(values)
    if kind == "quat_xyzw":
        values = values[:, [3, 0, 1, 2]]
    assert kind in ("quat_xyzw", "quat_wxyz"), f"unknown rotation kind {kind!r}"
    return se3.quaternion_to_matrix(values / values.norm(dim=1, keepdim=True))


def euler_rotation(angles: Tensor[[int, 3]], sequence: str) -> Tensor[[int, 3, 3]]:
    """Rotations from Euler `angles` (rad, in `sequence` order), SciPy's convention: a lower
    case sequence turns about the fixed axes (`xyz`: `Rz(c) Ry(b) Rx(a)`), an upper case one
    about the moving axes (`XYZ`: `Rx(a) Ry(b) Rz(c)`)."""

    assert len(sequence) == 3 and (sequence.islower() or sequence.isupper()), sequence
    turns = [
        about(axis.lower(), angle) for axis, angle in zip(sequence, angles.unbind(1), strict=True)
    ]
    first, second, third = turns if sequence.isupper() else turns[::-1]
    return first @ second @ third


def about(axis: str, angle: Tensor[[int]]) -> Tensor[[int, 3, 3]]:
    """Rotations by `angle` (rad) about the coordinate axis `x`, `y` or `z`."""

    c, s, one, zero = angle.cos(), angle.sin(), torch.ones_like(angle), torch.zeros_like(angle)
    rows = {
        "x": ((one, zero, zero), (zero, c, -s), (zero, s, c)),
        "y": ((c, zero, s), (zero, one, zero), (-s, zero, c)),
        "z": ((c, -s, zero), (s, c, zero), (zero, zero, one)),
    }[axis]
    return torch.stack([torch.stack(r, -1) for r in rows], -2)


def zyx_angles(rotation: Tensor[[int, 3, 3]]) -> Tensor[[int, 3]]:
    """Yaw, pitch, roll of `R = Rz(yaw) Ry(pitch) Rx(roll)`, unwrapped along the first axis
    (time): consecutive angles differ by less than π, so a chain of hinges driven by them
    moves continuously. Pitch is in [−π/2, π/2]; at ±π/2 yaw and roll trade off (gimbal lock)
    and only their sum or difference is defined, which FK reproduces either way. Non-finite
    rows (a pose not recorded at that frame) stay NaN; the unwrapping runs over the others."""

    yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
    pitch = torch.asin((-rotation[:, 2, 0]).clamp(-1.0, 1.0))
    roll = torch.atan2(rotation[:, 2, 1], rotation[:, 2, 2])
    angles = torch.stack((yaw, pitch, roll), 1)
    finite = angles.isfinite().all(1)
    kept = angles[finite]
    step = torch.diff(kept, dim=0)
    wrapped = torch.remainder(step + torch.pi, 2 * torch.pi) - torch.pi
    kept[1:] = kept[:1] + torch.cumsum(wrapped, 0)
    angles[finite] = kept
    angles[~finite] = torch.nan
    return angles
