"""Cameras recorded in a world frame, expressed in the robot's base frame at load time.

Some simulators record every camera's pose per frame in their scene ("world") frame but not
the robot's base pose in it (molmobot's houses). One camera rigid on a known link (a wrist)
ties the two frames: between frames, that link's motion from forward kinematics and the
camera's recorded motion are related by hand-eye (`A X = X B`), which gives the mount `X`, then
`world_from_base = world_from_camera · X⁻¹ · base_from_link⁻¹` at every frame (constant for a
fixed base; its spread checks the record). Every camera of the episode is then placed in the
base frame (static) or on its link (moving), at the episode's middle frame. The recorded poses
are taken synchronous with the joint-state rows of the same frames (no `state_shift`).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, cast

import torch

from ..geometry import alignment, se3
from .episode import usable_steps

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor

    from r4r.data import episode as checked_episode
    from r4r.types import Mat4x4

    from .episode import JointMap
    from .priors import PoseColumn


def world_from_camera(values: Tensor[[int, int]], source: PoseColumn) -> Tensor[[int, *Mat4x4]]:
    """Per-frame `world_from_camera` (OpenCV axes) from a recorded column of flattened 3×4 or
    4×4 matrices, or of x, y, z, qw, qx, qy, qz rows (`world_to_camera` or `world_from_camera`
    layout; `base_from_camera` reads as `world_from_camera`), from column `source.start` on (12
    values when it is not 0, or in `rotation_translation` order); NaN where a row is not a
    finite rigid transform (some records end with zero or infinite rows)."""

    values = values.double()
    if source.start or source.order == "rotation_translation":
        values = values[:, source.start : source.start + 12]
    if source.order == "rotation_translation":
        rotation = values[:, :9].reshape(len(values), 3, 3)
        values = torch.cat((rotation, values[:, 9:, None]), 2).reshape(len(values), 12)
    if values.shape[1] == 7:
        q = values[:, 3:]
        rotation = se3.quaternion_to_matrix(q / q.norm(dim=1, keepdim=True))
        matrix = se3.from_rotation_translation(rotation, values[:, :3])
    else:
        rows = values.shape[1] // 4
        matrix = torch.zeros(len(values), 4, 4, dtype=torch.float64)
        matrix[:, :rows] = values.reshape(len(values), rows, 4)
        matrix[:, 3, 3] = 1.0
    rotation = matrix[:, :3, :3].nan_to_num(0.0, 0.0, 0.0)
    eye = torch.eye(3, dtype=torch.float64)
    valid = matrix.flatten(1).isfinite().all(1) & (
        (rotation @ rotation.transpose(1, 2) - eye).abs().flatten(1).amax(1) < 1e-3
    )
    pose = torch.full_like(matrix, float("nan"))
    if source.layout == "world_to_camera":
        pose[valid] = se3.inverse(matrix[valid])
    else:
        pose[valid] = matrix[valid]
    return pose


@functools.cache
def _robot(description: Path):  # noqa: ANN202 (r4r.rago is imported lazily)
    from r4r.rago.robot import load_robot

    return load_robot(description).to("cpu", torch.float64)


def median_pose(poses: Tensor[[int, *Mat4x4]]) -> Tensor[[*Mat4x4]]:
    """A robust centre of jittering poses: the medoid rotation (least summed angle to the
    others, `argmin_i Σ_j ∠(R_i, R_j)`) and the coordinate-wise median translation."""

    rotation = poses[:, :3, :3]
    cosine = (
        (rotation[:, None].transpose(-1, -2) @ rotation[None]).diagonal(0, -2, -1).sum(-1) - 1
    ) / 2
    angle = torch.arccos(cosine.clamp(-1.0, 1.0))
    best = int(angle.sum(1).argmin())
    return se3.from_rotation_translation(rotation[best], poses[:, :3, 3].median(0).values)


def base_mounts(
    poses: dict[str, Tensor[[int, *Mat4x4]]],
    links: dict[str, str | None],
    offset: dict[str, tuple[float, float, float]],
    state: Tensor[[int, int]],
    joints: tuple[JointMap, ...],
    description: Path,
    frames: int = 120,
) -> dict[str, Tensor[[*Mat4x4]]]:
    """Each camera's pose for the episode from per-frame `base_from_camera` records (the base
    frame shifted by the camera's `offset`, m): on its link `l` for a moving camera, robust
    median over frames of `FK_l(q_t)⁻¹ · (offset + P_t)`; in the base frame for a static one.
    `frames` valid frames, evenly spread, are used; the recorded poses are taken synchronous
    with the joint-state rows of the same frames (no `state_shift`)."""

    from r4r.rago.kinematics import forward_kinematics
    from r4r.rago.robot import qpos_from_state

    robot = _robot(description)
    mapping = cast("tuple[checked_episode.JointMap, ...]", joints)
    placed = {}
    for name, pose in poses.items():
        usable = usable_steps(len(pose))  # never the first or the last frame
        valid = pose[usable.start : usable.stop].flatten(1).isfinite().all(1)
        valid = valid.nonzero()[:, 0] + usable.start
        if not len(valid):
            raise ValueError(f"recorded camera {name}: no valid frame in this episode")
        sample = valid[torch.linspace(0, len(valid) - 1, min(frames, len(valid))).long()]
        shifted = pose[sample].clone()
        shifted[:, :3, 3] += torch.tensor(offset[name], dtype=shifted.dtype)
        link = links[name]
        if link is not None:
            world = forward_kinematics(
                robot, qpos_from_state(robot, state[sample].double(), mapping)
            )
            shifted = se3.inverse(world[:, robot.body(link)]) @ shifted
        placed[name] = median_pose(shifted)
    return placed


def base_frame_poses(
    poses: dict[str, Tensor[[int, *Mat4x4]]],
    links: dict[str, str | None],
    anchor: str,
    state: Tensor[[int, int]],
    joints: tuple[JointMap, ...],
    description: Path,
    frames: int = 12,
) -> dict[str, Tensor[[*Mat4x4]]]:
    """Each camera's pose at the episode's middle frame: in the base frame (`links[c]` None) or
    on its link, from per-frame `world_from_camera` `poses`, the anchor camera on its link and
    the joint states (one row per frame, unshifted). Uses frames where every camera's record is
    valid; `frames` of them, evenly spread, for the hand-eye."""

    from r4r.rago.kinematics import forward_kinematics
    from r4r.rago.robot import qpos_from_state

    robot = _robot(description)
    link = links[anchor]
    assert link is not None, f"recorded cameras: the anchor {anchor} needs a link"
    valid = torch.stack([p.flatten(1).isfinite().all(1) for p in poses.values()]).all(0)
    usable = usable_steps(len(valid))  # never the first or the last frame
    index = valid[usable.start : usable.stop].nonzero()[:, 0] + usable.start
    if len(index) < 3:
        raise ValueError(f"recorded cameras: {len(index)} frames with every camera recorded")
    middle = int(index[len(index) // 2])
    sample = index[torch.linspace(0, len(index) - 1, min(frames, len(index))).long()]
    # The same JointMap seen through r4r.rago's absolute import (one class at run time)
    mapping = cast("tuple[checked_episode.JointMap, ...]", joints)
    world = forward_kinematics(robot, qpos_from_state(robot, state[sample].double(), mapping))
    body = robot.body(link)
    base_from_link = world[:, body]
    camera = poses[anchor][sample]
    pairs = torch.arange(len(sample) - 1)
    mount, _ = alignment.hand_eye(
        se3.inverse(base_from_link[pairs]) @ base_from_link[pairs + 1],
        se3.inverse(camera[pairs]) @ camera[pairs + 1],
        torch.zeros(len(pairs), dtype=torch.long),
    )
    world_from_base = alignment.mean_transform(
        camera @ se3.inverse(mount) @ se3.inverse(base_from_link)
    )
    at_middle = forward_kinematics(robot, qpos_from_state(robot, state[[middle]].double(), mapping))
    base_from_world = se3.inverse(world_from_base)
    placed = {}
    for name, pose in poses.items():
        base_from_camera = base_from_world @ pose[middle]
        on = links[name]
        if on is not None:
            base_from_camera = se3.inverse(at_middle[0, robot.body(on)]) @ base_from_camera
        placed[name] = base_from_camera
    return placed
