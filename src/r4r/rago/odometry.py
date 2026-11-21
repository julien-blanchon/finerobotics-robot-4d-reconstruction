"""A mobile base's motion over an episode, from what the dataset records, as a starting
trajectory for its per-frame pose (`bundle_adjust(..., bodies_at=...)`).

Three kinds of record, declared per dataset in the priors (`base_odometry`):

- `pose`: planar x, y, θ of the base in some world frame (odometry or a simulator's state),
  or a full pose (x, y, z with a quaternion or roll, pitch, yaw);
- `velocity`: the body-frame planar velocity vx, vy, ω (commanded or measured);
- `caster`: wheel encoder angles of a differential-drive pair, optionally on a steered unit
  whose axis is `offset` ahead of the wheels (an active caster, e.g. Toyota HSR; a plain
  differential drive is offset 0 and no steering).

All give `base_motion [T, 4, 4]`: the base's pose at each timestep relative to the first, in
the base's own frame (planar, z up), the correction a frame-scope free base starts from.

Active caster: with wheel rates ω_l, ω_r, radius r, half track d, the unit moves forward
v = r (ω_l + ω_r) / 2 and turns ω_u = r (ω_r − ω_l) / (2d). The steering axis, `offset` ahead
of the wheels, then moves (v, offset · ω_u) in the unit's frame, i.e. R(φ) (v, offset · ω_u) in
the body's (φ: steering angle), and the body turns ω_u − φ̇.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from r4r.data.priors import OdometryGain
from r4r.geometry import se3

if TYPE_CHECKING:
    from shape_extensions import IntVar
    from torch import Tensor

    from r4r.types import WXYZ, XY, XYZ, Mat4x4, VxVyVzWxWyWz, XYTheta


@dataclass(frozen=True, slots=True)
class CasterGeometry:
    radius: float  # wheel radius (m)
    half_track: float  # half the distance between the wheels (m)
    offset: float = 0.0  # steering axis ahead of the wheel axle (m); 0: plain differential drive
    # Sign of each recorded angle: left wheel, right wheel, steering (encoder conventions)
    signs: tuple[float, float, float] = (1.0, 1.0, 1.0)


def from_poses[T: IntVar](
    x: Tensor[[T]], y: Tensor[[T]], theta: Tensor[[T]]
) -> Tensor[[T, *Mat4x4]]:
    """Base motion from planar poses in any fixed world frame: `M_t = P_0⁻¹ P_t`,
    `P_t = [R_z(θ_t), (x_t, y_t, 0); 0, 1]` (metres, radians)."""

    pose = torch.eye(4, dtype=x.dtype, device=x.device).repeat(len(x), 1, 1)
    c, s = theta.cos(), theta.sin()
    pose[:, 0, 0], pose[:, 0, 1], pose[:, 1, 0], pose[:, 1, 1] = c, -s, s, c
    pose[:, 0, 3], pose[:, 1, 3] = x, y
    return se3.inverse(pose[:1]) @ pose


def from_poses_3d[T: IntVar](
    position: Tensor[[T, *XYZ]], quaternion: Tensor[[T, *WXYZ]]
) -> Tensor[[T, *Mat4x4]]:
    """Base motion from full poses (position, quaternion w x y z) in any fixed world frame: a
    recorded root pose (simulator free joint, a legged robot's state estimator).
    `M_t = P_0⁻¹ P_t` as in `from_poses`."""

    rotation = se3.quaternion_to_matrix(quaternion / quaternion.norm(dim=-1, keepdim=True))
    pose = se3.from_rotation_translation(rotation, position)
    return se3.inverse(pose[:1]) @ pose


def from_poses_rpy[T: IntVar](
    position: Tensor[[T, *XYZ]], rpy: Tensor[[T, *XYZ]]
) -> Tensor[[T, *Mat4x4]]:
    """Base motion from full poses given as position and roll, pitch, yaw (radians,
    `R = R_z(yaw) R_y(pitch) R_x(roll)`, e.g. a simulator's root body), as `from_poses_3d`."""

    zero = torch.zeros_like(rpy[:, 0])
    rotation = torch.eye(3, dtype=rpy.dtype, device=rpy.device)
    for axis in (2, 1, 0):  # R_z · R_y · R_x
        omega = [zero, zero, zero]
        omega[axis] = rpy[:, axis]
        rotation = rotation @ se3.so3_exp(torch.stack(omega, -1))
    pose = se3.from_rotation_translation(rotation, position)
    return se3.inverse(pose[:1]) @ pose


def from_steps[T: IntVar](step: Tensor[[T, *XYTheta]]) -> Tensor[[T, *Mat4x4]]:
    """Base motion from per-step body-frame displacements (dx, dy, dθ) between consecutive
    timesteps (row t: from t − 1 to t; row 0 ignored), each a constant-twist arc:
    `M_t = M_{t−1} · exp(dx, dy, 0, 0, 0, dθ)`."""

    zero = torch.zeros_like(step[:, 0])
    twist = torch.stack((step[:, 0], step[:, 1], zero, zero, zero, step[:, 2]), -1)
    increments = se3.se3_exp(twist)
    increments[0] = torch.eye(4, dtype=step.dtype, device=step.device)
    poses = [increments[0]]
    for t in range(1, len(step)):
        poses.append(poses[-1] @ increments[t])
    return torch.stack(poses)


def from_velocity[T: IntVar](
    velocity: Tensor[[T, *XYTheta]], time: Tensor[[T]]
) -> Tensor[[T, *Mat4x4]]:
    """Base motion from body-frame planar velocities (vx, vy, ω) at timestamps `time` (s):
    trapezoidal steps `Δ_t = ½ (u_{t−1} + u_t) (t_t − t_{t−1})`, integrated by `from_steps`."""

    dt = torch.diff(time, prepend=time[:1])
    mean = torch.cat((velocity[:1], 0.5 * (velocity[1:] + velocity[:-1])))
    return from_steps(mean * dt[:, None])


def swerve_twist[T: IntVar, NWheel: IntVar](
    steering: Tensor[[T, NWheel]],
    speed: Tensor[[T, NWheel]],
    wheels: Tensor[[NWheel, *XY]],
    tolerance: float | None = None,
) -> Tensor[[T, *XYTheta]]:
    """Body-frame twist (vx, vy, ω) of a swerve drive per timestep, by least squares over its
    wheels: wheel i at (x_i, y_i), steered to θ_i and rolling at s_i (m/s) moves at
    s_i (cos θ_i, sin θ_i) = (vx − ω y_i, vy + ω x_i).

    With `tolerance` (m/s) and at least three wheels, a timestep whose wheels do not agree on
    one rigid twist (RMS residual over the wheels above `tolerance`) is refitted without the
    wheel the full fit misses most, and that refit is kept when it agrees within `tolerance`:
    one wheel reporting a speed the others do not see (a glitching encoder; Galaxea R1 Lite) is
    dropped instead of driving a parked base."""

    x, y = wheels[:, 0], wheels[:, 1]
    one, zero = torch.ones_like(x), torch.zeros_like(x)
    design = torch.stack(
        (torch.stack((one, zero, -y), -1), torch.stack((zero, one, x), -1)), 1
    ).reshape(-1, 3)  # [2W, 3]: rows (vx, vy, ω) per wheel, x then y
    target = torch.stack((speed * torch.cos(steering), speed * torch.sin(steering)), -1)
    target = target.reshape(len(target), -1)
    twist = target @ torch.linalg.pinv(design).T
    if tolerance is None or len(wheels) < 3:
        return twist
    count = len(wheels)
    per_wheel = (target - twist @ design.T).reshape(len(target), count, 2).norm(dim=-1)
    bad = per_wheel.square().mean(-1).sqrt() > tolerance
    if not bool(bad.any()):
        return twist
    worst = per_wheel.argmax(-1)
    out = twist.clone()
    for left_out in range(count):
        rows = torch.tensor([r for r in range(2 * count) if r // 2 != left_out])
        fit = target[:, rows] @ torch.linalg.pinv(design[rows]).T
        error = (target[:, rows] - fit @ design[rows].T).reshape(len(target), -1, 2)
        agrees = error.norm(dim=-1).square().mean(-1).sqrt() <= tolerance
        use = bad & (worst == left_out) & agrees
        out[use] = fit[use]
    return out


def caster_steps[T: IntVar](
    wheels: Tensor[[T, 2]], steering: Tensor[[T]] | None, geometry: CasterGeometry
) -> Tensor[[T, *XYTheta]]:
    """Per-step body-frame displacements (dx, dy, dθ) from wheel angles (left, right) and the
    steering angle (None: no steering, a plain differential drive)."""

    left, right, steer = geometry.signs
    angle = wheels * torch.tensor([left, right], dtype=wheels.dtype, device=wheels.device)
    turn = torch.diff(angle, dim=0, prepend=angle[:1])
    forward = geometry.radius * turn.mean(-1)
    unit_turn = geometry.radius * (turn[:, 1] - turn[:, 0]) / (2 * geometry.half_track)
    phi = torch.zeros_like(forward) if steering is None else steer * steering
    # Steering angle at mid-step; the body turns by the unit's turn minus the steering change
    mid = torch.cat((phi[:1], 0.5 * (phi[1:] + phi[:-1])))
    sideways = geometry.offset * unit_turn
    dx = mid.cos() * forward - mid.sin() * sideways
    dy = mid.sin() * forward + mid.cos() * sideways
    dtheta = unit_turn - torch.diff(phi, prepend=phi[:1])
    return torch.stack((dx, dy, dtheta), -1)


def corrected[T: IntVar](
    motion: Tensor[[T, *Mat4x4]], gain: OdometryGain, step_time: float
) -> Tensor[[T, *Mat4x4]]:
    """`motion` (relative to its first timestep) with each step corrected by `gain` (class doc);
    `step_time`: seconds between timesteps."""

    parameters = torch.tensor(
        [math.log(gain.scale), math.log(gain.heading_gain), gain.yaw_rate],
        dtype=motion.dtype,
        device=motion.device,
    )
    return _corrected(_twists(motion), parameters, step_time)


def fit_gain(
    motions: list[Tensor[[int, *Mat4x4]]],
    solved: list[Tensor[[int, *Mat4x4]]],
    step_time: float,
    lever: float = 1.0,
) -> OdometryGain:
    """The `OdometryGain` that brings recorded `motions` closest to `solved` base poses (e.g. the
    bundle's free base, each relative to its episode's first timestep):

        min_θ Σ_e Σ_t ‖(Δp_et, lever · Δφ_et)‖²,   (Δp, Δφ) = log(S_et⁻¹ M̂_et(θ))

    over `θ = (log s, log g, b)`; `lever` (m) weighs rotation against translation."""

    twists = [_twists(m) for m in motions]
    parameters = torch.zeros(3, dtype=motions[0].dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([parameters], max_iter=100, line_search_fn="strong_wolfe")

    def objective() -> Tensor:
        optimizer.zero_grad()
        cost = parameters.new_zeros(())
        for twist, target in zip(twists, solved, strict=True):
            error = se3.se3_log(se3.inverse(target) @ _corrected(twist, parameters, step_time))
            cost = cost + (error[:, :3] ** 2).sum() + lever**2 * (error[:, 3:] ** 2).sum()
        cost.backward()
        return cost

    optimizer.step(objective)
    log_scale, log_gain, bias = parameters.detach().tolist()
    return OdometryGain(math.exp(log_scale), math.exp(log_gain), bias)


def _twists[T: IntVar](motion: Tensor[[T, *Mat4x4]]) -> Tensor[[T, *VxVyVzWxWyWz]]:
    """Each step's twist `log(M_{t−1}⁻¹ M_t)` (row 0: zero)."""

    step = se3.se3_log(se3.inverse(motion[:-1]) @ motion[1:])
    return torch.cat((step.new_zeros(1, 6), step))


def _corrected[T: IntVar](
    twist: Tensor[[T, *VxVyVzWxWyWz]], parameters: Tensor[[3]], step_time: float
) -> Tensor[[T, *Mat4x4]]:
    """Steps `twist` corrected by `(log s, log g, b)` and chained from the identity."""

    scale = torch.cat((parameters[:1].exp().expand(3), parameters[1:2].exp().expand(3)))
    bias = torch.zeros_like(twist[0])
    bias[5] = 1.0
    step = twist * scale + bias * parameters[2] * step_time
    step = torch.cat((torch.zeros_like(step[:1]), step[1:]))
    increments = se3.se3_exp(step)
    poses = [increments[0]]
    for t in range(1, len(increments)):
        poses.append(poses[-1] @ increments[t])
    return torch.stack(poses)
