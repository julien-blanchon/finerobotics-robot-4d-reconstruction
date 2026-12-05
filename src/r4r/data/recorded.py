"""Cameras recorded in a world frame, expressed in the robot's base frame at load time.

Some simulators record every camera's pose per frame in their scene ("world") frame but not
the robot's base pose in it (molmobot's houses). One camera rigid on a known link (a wrist)
ties the two frames: between frames, that link's motion from forward kinematics and the
camera's recorded motion are related by hand-eye (`A X = X B`), which gives the mount `X`, then
`world_from_base = world_from_camera · X⁻¹ · base_from_link⁻¹` at every frame (constant for a
fixed base; its spread checks the record). Every camera of the episode is then placed in the
base frame (static) or on its link (moving), at the episode's middle frame. The recorded poses
are taken synchronous with the joint-state rows of the same frames (no `state_shift`).

Recorded end-effector poses (`ee_record`) likewise fit, per episode, joints the state does not
record (`record_offsets`: a body lift a simulator parks per episode), added to the episode's
`kinematics.offsets`.
"""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch

from ..geometry import alignment, se3
from .episode import usable_steps

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from torch import Tensor

    from r4r.data import episode as checked_episode
    from r4r.types import Mat4x4

    from .episode import JointMap
    from .priors import DatasetPriors, PoseColumn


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


def world_from_base(values: Tensor[[int, int]], source: PoseColumn) -> Tensor[[int, *Mat4x4]]:
    """Per-frame `world_from_base` of the description's base from a recorded base pose column
    (x, y, z, qw, qx, qy, qz or a matrix, `world_from_camera` layout: `world_from_camera`'s
    reading) and its `offset` (the description's base origin in the recorded base frame)."""

    recorded = world_from_camera(values, replace(source, layout="world_from_camera"))
    offset = torch.eye(4, dtype=torch.float64)
    offset[:3, 3] = torch.tensor(source.offset, dtype=torch.float64)
    return recorded @ offset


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
    joint_offsets: Mapping[str, float] | None = None,
) -> dict[str, Tensor[[*Mat4x4]]]:
    """Each camera's pose for the episode from per-frame `base_from_camera` records (the base
    frame shifted by the camera's `offset`, m): on its link `l` for a moving camera, robust
    median over frames of `FK_l(q_t)⁻¹ · (offset + P_t)`; in the base frame for a static one.
    `frames` valid frames, evenly spread, are used; the recorded poses are taken synchronous
    with the joint-state rows of the same frames (no `state_shift`); `joint_offsets` (the
    episode's `kinematics.offsets`) are added to the joints."""

    from r4r.rago.kinematics import corrected_qpos, forward_kinematics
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
            q = qpos_from_state(robot, state[sample].double(), mapping)
            world = forward_kinematics(
                robot, corrected_qpos(robot, q, dict(joint_offsets or {}), 0.0)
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
    base: Tensor[[int, *Mat4x4]] | None = None,
) -> dict[str, Tensor[[*Mat4x4]]]:
    """Each camera's pose at the episode's middle frame: in the base frame (`links[c]` None) or
    on its link, from per-frame `world_from_camera` `poses`, the anchor camera on its link and
    the joint states (one row per frame, unshifted). Uses frames where every camera's record is
    valid; `frames` of them, evenly spread, for the hand-eye. `base`: the recorded per-frame
    `world_from_base` (the priors' `world_base`): its value at the middle frame places the base
    instead of the hand-eye, whose translation along the axis is unobservable when the hand
    turns about one axis only (rotations about one axis: `(R - I) t` loses that component)."""

    from r4r.rago.kinematics import forward_kinematics
    from r4r.rago.robot import qpos_from_state

    robot = _robot(description)
    link = links[anchor]
    assert link is not None, f"recorded cameras: the anchor {anchor} needs a link"
    records = [*poses.values(), *(() if base is None else (base,))]
    valid = torch.stack([p.flatten(1).isfinite().all(1) for p in records]).all(0)
    usable = usable_steps(len(valid))  # never the first or the last frame
    index = valid[usable.start : usable.stop].nonzero()[:, 0] + usable.start
    if len(index) < 3:
        raise ValueError(f"recorded cameras: {len(index)} frames with every camera recorded")
    middle = int(index[len(index) // 2])
    sample = index[torch.linspace(0, len(index) - 1, min(frames, len(index))).long()]
    # The same JointMap seen through r4r.rago's absolute import (one class at run time)
    mapping = cast("tuple[checked_episode.JointMap, ...]", joints)
    if base is not None:
        world_from_base = base[middle].double()
    else:
        world = forward_kinematics(robot, qpos_from_state(robot, state[sample].double(), mapping))
        base_from_link = world[:, robot.body(link)]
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


# Metres of position per radian of rotation in the joint fit (as `r4r.fkcheck`)
ROTATION_WEIGHT = 0.1


def record_offsets(
    rows: Mapping[str, Tensor],
    state: Tensor[[int, int]],
    joints: tuple[JointMap, ...],
    description: Path,
    priors: DatasetPriors,
) -> dict[str, float]:
    """An episode's offsets of the priors' `record_offsets` joints (unrecorded joints, e.g. a
    body lift the simulator parks per episode) from its recorded end-effector poses
    (`ee_record`, every arm): least squares (Levenberg–Marquardt) of
    `record_t = F⁻¹ · W_frame(q_t + δ)⁻¹ · W_body(q_t + δ) · T` over `frames` inner frames,
    on top of the priors' `kinematics` offsets. The records are synchronous with the joint
    state's own rows (`rows`, `state`: unshifted, every frame). Raises when the fitted chain
    misses the records by more than `max_mm` / `max_deg` (median)."""

    from r4r.fkcheck import ee_records
    from r4r.ik import frame_from_record
    from r4r.rago.kinematics import corrected_qpos, forward_kinematics
    from r4r.rago.robot import qpos_from_state

    spec = priors.record_offsets
    assert spec is not None
    robot = _robot(description)
    unknown = [j for j in spec.joints if j not in robot.joint_names]
    if unknown:
        raise ValueError(f"record_offsets: joints {unknown} are not in {description.name}")
    usable = usable_steps(len(state))  # never the first or the last frame
    sample = torch.linspace(usable.start, usable.stop - 1, min(spec.frames, len(usable))).long()
    mapping = cast("tuple[checked_episode.JointMap, ...]", joints)
    q = qpos_from_state(robot, state[sample].double(), mapping)
    if priors.kinematics is not None:
        q = corrected_qpos(robot, q, priors.kinematics.offsets, 0.0)
    columns = [robot.joint_qpos[robot.joint_names.index(j)] for j in spec.joints]
    arms = []
    for arm in ee_records(priors.ee_record).values():
        names = [arm.feature] if isinstance(arm.feature, str) else list(arm.feature)
        values = torch.cat([rows[n][sample].double().reshape(len(sample), -1) for n in names], 1)
        valid = values.isfinite().all(1) & (values.abs().sum(1) > 0)
        record = frame_from_record(values[valid], arm)
        frame_inv = se3.inverse(_pose_of(arm.frame))
        arms.append((arm, valid, record, frame_inv, _pose_of(arm.tool)))
    if not any(int(v.sum()) for _, v, *_ in arms):
        raise ValueError("record_offsets: no valid recorded end-effector pose in this episode")

    def residuals(delta: Tensor[[int]]) -> tuple[Tensor[[int]], Tensor[[int]], Tensor[[int]]]:
        moved = q.clone()
        moved[:, columns] += delta
        world = forward_kinematics(robot, moved)
        out, mm, deg = [], [], []
        for arm, valid, record, frame_inv, tool in arms:
            body = world[valid][:, robot.body(arm.body)]
            if arm.frame_body is not None:
                body = se3.inverse(world[valid][:, robot.body(arm.frame_body)]) @ body
            error = se3.inverse(record) @ frame_inv @ body @ tool
            rotation = error[:, :3, :3]
            skew = 0.5 * (rotation - rotation.transpose(1, 2))
            axis = torch.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], 1)
            out += [error[:, :3, 3].flatten(), ROTATION_WEIGHT * axis.flatten()]
            mm.append(error[:, :3, 3].norm(dim=1) * 1000)
            cosine = ((rotation.diagonal(0, 1, 2).sum(1) - 1) / 2).clamp(-1.0, 1.0)
            deg.append(torch.rad2deg(torch.arccos(cosine)))
        return torch.cat(out), torch.cat(mm), torch.cat(deg)

    delta = torch.zeros(len(columns), dtype=torch.float64)
    damping, step = 1e-6, 1e-7
    for _ in range(20):
        r, _, _ = residuals(delta)
        jacobian = torch.stack(
            [(residuals(delta + step * e)[0] - r) / step for e in torch.eye(len(columns))], 1
        )
        normal = jacobian.T @ jacobian
        update = torch.linalg.solve(
            normal + damping * torch.diag(normal.diagonal().clamp(min=1e-12)), -jacobian.T @ r
        )
        if float(residuals(delta + update)[0].square().sum()) < float(r.square().sum()):
            delta, damping = delta + update, damping * 0.3
        else:
            damping *= 10.0
        if float(update.abs().max()) < 1e-10:
            break
    _, mm, deg = residuals(delta)
    median_mm, median_deg = float(mm.median()), float(deg.median())
    if median_mm > spec.max_mm or median_deg > spec.max_deg:
        raise ValueError(
            f"record_offsets: the records miss the fitted chain by {median_mm:.2f} mm / "
            f"{median_deg:.3f} deg median (gate {spec.max_mm} mm / {spec.max_deg} deg)"
        )
    return {j: float(v) for j, v in zip(spec.joints, delta, strict=True)}


def _pose_of(fields: tuple[tuple[float, ...], tuple[float, ...]]) -> Tensor[[*Mat4x4]]:
    """A (position, wxyz) pair as a 4×4 pose."""

    position, quaternion = (torch.tensor(v, dtype=torch.float64) for v in fields)
    return se3.from_rotation_translation(se3.quaternion_to_matrix(quaternion), position)
