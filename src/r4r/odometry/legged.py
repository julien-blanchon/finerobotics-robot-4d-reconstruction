"""Leg-inertial base odometry for a walking robot, from proprioception only (no camera).

Contact-aided kinematic odometry (Bloesch et al., RSS 2012; Hartley et al., RSS 2018, without
the filter): the base's attitude comes from the IMU's orientation estimate, its translation
from the stance feet, each held fixed in the world while it is on the ground.

    p_i(t) = R_t · s_i(t)                     sole point of foot i, world axes, from the base
    Δx_t   = −Σ_i w_i(t) (p_i(t) − p_i(t−1))  the base moves opposite to its stance feet
    x_t    = x_{t−1} + Δx_t

with `R_t` the base's attitude (IMU), `s_i(t)` the sole point in the base frame (forward
kinematics of the legs) and `w_i` the contact weights (summing to one):

    w_i ∝ load_i / Σ_j load_j · σ((h_swing / 2 − h_i) / softness)

`load_i ≥ 0` is a joint-effort proxy for the weight a foot carries (Kuavo: the knee torque),
`h_i` the foot's height above the lowest foot (world z of `p_i`): a loaded foot that is down
is in stance. On flat ground (`flat_ground`) the height is not integrated: the base stands at
`−Σ w_i p_i,z` above the floor, so it does not drift vertically.

The result is the base's motion since the first timestep, in the base's own frame
(`M_t = P_0⁻¹ P_t`, `r4r.rago.odometry`), what a frame-scope base is held on.

**Flags** (computed on the usable timesteps, `r4r.data.episode.usable_steps`): cheap
indicators that the odometry should not be trusted, any of which fails the episode:

- `imu`: a non-finite orientation, an attitude jump (> `max_attitude_step` rad in a step), a
  quaternion whose rotation rate disagrees with the gyro (median over the episode above
  `max_gyro_mismatch` rad/s), or whose heading departs from the gyro's integrated vertical rate
  by more than `max_gyro_yaw_drift` degrees in a way a steady drift does not explain (below);
- `contact`: the loaded foot is the raised one on more than `max_conflict` of the timesteps,
  or no foot is both loaded and down on more than `max_unsupported` of them;
- `speed`: the base moves faster than `max_speed` (m/s, over `speed_window` s);
- `values`: non-finite joint, effort or sole values.

**Heading against the gyro.** The quaternion's heading `q` and the gyro's integrated vertical
rate `g` (both from the first usable timestep) are fitted as `q − g = c₀ + c₁ t + c₂ g`: `c₁` a
steady drift of one against the other, `c₂` a gyro scale error, the rest a residual. When they
part by more than `max_gyro_yaw_drift` degrees:

- `heading="keep"` (default): a steady drift (the gyro's scale within `max_gyro_scale`, a
  residual under `max_heading_residual` degrees) no faster than the gyro's own bias while
  walking (`|c₁| ≤ min_drift_rate` deg/s) keeps the quaternion as recorded: the gyro,
  integrated at the recording rate, is then the likelier to be off;
- `heading="correct"`: also a faster steady drift (`≤ max_drift_rate` deg/s) is taken as the
  quaternion's, and its heading corrected by `−c₁ t` (the stats' `heading_corrected_deg`: the
  largest correction). Validated less well than `keep` (Kuavo lane01: 11 of 13 corrected
  episodes within 20 px), so not the default;
- anything else (a gyro scale off, quaternion jumps, a faster drift) flags the episode;
  `heading="flag"` flags every departure (the first rule, 2026-11-18).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch

from r4r.geometry import se3

if TYPE_CHECKING:
    from shape_extensions import IntVar
    from torch import Tensor

    from r4r.rago.robot import Robot
    from r4r.types import XYZ, Mat3x3, Mat4x4, XYZW


@dataclass(frozen=True, slots=True)
class LeggedConfig:
    """Contact model and flag thresholds (module doc)."""

    swing_height: float = 0.02  # m: a foot this far above the lowest one is in the air
    softness: float = 0.004  # m: width of the height gate's sigmoid
    flat_ground: bool = True
    max_speed: float = 1.0  # m/s
    speed_window: float = 0.5  # s
    max_conflict: float = 0.1
    max_unsupported: float = 0.05
    max_attitude_step: float = 0.3  # rad per timestep
    max_gyro_mismatch: float = 0.15  # rad/s, median
    max_gyro_yaw_drift: float = 8.0  # deg, heading against the integrated gyro
    heading: Literal["flag", "keep", "correct"] = "keep"  # module doc
    min_drift_rate: float = 0.25  # deg/s: slower, the gyro's own bias: the quaternion is kept
    max_drift_rate: float = 1.5  # deg/s (`correct`): faster drifts are flagged
    max_gyro_scale: float = 0.03  # |c₂|
    max_heading_residual: float = 6.0  # deg, after the drift
    path_window: float = 1.0  # s: the distance walked is measured on this moving average


@dataclass(frozen=True, slots=True)
class LeggedOdometry[T: IntVar, NFoot: IntVar]:
    """The base's motion since the first timestep `[T, 4, 4]`, the contact weights, the flags
    (empty: trusted) and per-episode statistics (`path_m`: horizontal distance walked,
    `displacement_m`: start to end, `duration_s`, the flag measures)."""

    motion: Tensor[[T, *Mat4x4]]
    contact: Tensor[[T, NFoot]]
    flags: tuple[str, ...]
    stats: dict[str, float] = field(default_factory=dict)


def attitude_from_quaternion[T: IntVar](quaternion: Tensor[[T, *XYZW]]) -> Tensor[[T, *Mat3x3]]:
    """`world_from_imu` rotations from quaternions stored x, y, z, w (ROS order)."""

    wxyz = quaternion[:, [3, 0, 1, 2]]
    return se3.quaternion_to_matrix(wxyz / wxyz.norm(dim=-1, keepdim=True))


def contact_weights[T: IntVar, NFoot: IntVar](
    heights: Tensor[[T, NFoot]], load: Tensor[[T, NFoot]], config: LeggedConfig
) -> tuple[Tensor[[T, NFoot]], Tensor[[T]]]:
    """Each foot's stance weight (rows sum to one) and the support of each timestep: the
    unnormalised total, near 1 when one foot is clearly loaded and down, near 0 when the
    loaded foot is the raised one (module doc)."""

    load = load.clamp(min=0)
    share = load / load.sum(-1, keepdim=True).clamp(min=1e-9)
    down = torch.sigmoid((config.swing_height / 2 - heights) / config.softness)
    raw = share * down
    support = raw.sum(-1)
    # No foot both loaded and down: fall back on the lowest feet (the gate alone)
    fallback = down / down.sum(-1, keepdim=True).clamp(min=1e-9)
    weights = torch.where(
        support[:, None] > 1e-6, raw / support[:, None].clamp(min=1e-9), fallback
    )
    return weights, support


def legged_motion[T: IntVar, NFoot: IntVar](
    soles: Tensor[[T, NFoot, *XYZ]],
    attitude: Tensor[[T, *Mat3x3]],
    load: Tensor[[T, NFoot]],
    time: Tensor[[T]],
    gyro: Tensor[[T, *XYZ]] | None = None,
    config: LeggedConfig | None = None,
) -> LeggedOdometry[T, NFoot]:
    """The base's motion from its sole points in the base frame (`soles`, forward kinematics),
    its attitude (`world_from_base` rotations), each foot's load proxy and the timestamps (s);
    `gyro` (base-frame rates, rad/s) checks the IMU and its heading (module doc)."""

    config = config or LeggedConfig()
    flags: list[str] = []
    stats: dict[str, float] = {}
    count = len(time)
    usable = slice(1, max(count - 1, 1))
    finite = soles.isfinite().all() and load.isfinite().all()
    if not finite:
        flags.append("values: non-finite joints or efforts")
        soles, load = soles.nan_to_num(0.0), load.nan_to_num(0.0)
    if not attitude.isfinite().all():
        flags.append("imu: non-finite orientation")
        attitude = torch.where(attitude.isfinite(), attitude, torch.eye(3).to(attitude))

    steps = torch.diff(time)
    dt = float(steps.median()) if len(steps) else 0.0
    measured = attitude
    if gyro is not None and gyro.isfinite().all() and count > 3 and dt > 0:
        attitude, heading_flags = _heading(attitude, gyro, time, usable, config, stats)
        flags += heading_flags
    world = (attitude[:, None] @ soles[..., None])[..., 0]  # [T, F, 3]: world axes, from base
    heights = world[..., 2] - world[..., 2].min(-1, keepdim=True).values
    weights, support = contact_weights(heights, load, config)
    mean = torch.cat((weights[:1], 0.5 * (weights[1:] + weights[:-1])))
    step = torch.diff(world, dim=0, prepend=world[:1])
    position = (-(mean[..., None] * step).sum(1)).cumsum(0)
    if config.flat_ground:
        height = -(weights * world[..., 2]).sum(-1)
        position[:, 2] = height - height[0]
    pose = se3.from_rotation_translation(attitude, position)
    motion = se3.inverse(pose[:1]) @ pose

    # Flags on the usable timesteps
    planar = position[usable, :2]
    stats["duration_s"] = float(time[usable][-1] - time[usable][0]) if count > 2 else 0.0
    stats["path_m"] = _walked(planar, max(1, round(config.path_window / dt)) if dt > 0 else 1)
    stats["displacement_m"] = float((planar[-1] - planar[0]).norm()) if count > 2 else 0.0
    loaded = load[usable].argmax(-1)
    raised = heights[usable].gather(1, loaded[:, None])[:, 0] > config.swing_height
    conflict = float(raised.double().mean()) if count > 2 else 0.0
    unsupported = float((support[usable] < 0.5).double().mean()) if count > 2 else 0.0
    stats["contact_conflict"], stats["unsupported"] = conflict, unsupported
    if conflict > config.max_conflict or unsupported > config.max_unsupported:
        flags.append(f"contact: loaded foot raised {conflict:.0%}, unsupported {unsupported:.0%}")
    if dt > 0 and count > 3:
        window = max(1, round(config.speed_window / dt))
        if len(planar) > window:
            speed = (planar[window:] - planar[:-window]).norm(dim=-1) / (window * dt)
            stats["max_speed"] = float(speed.max())
            if stats["max_speed"] > config.max_speed:
                flags.append(f"speed: {stats['max_speed']:.2f} m/s")
    flags += _imu_flags(measured, gyro, dt, usable, config, stats)
    return LeggedOdometry(motion, weights, tuple(flags), stats)


def _walked(planar: Tensor[[int, 2]], window: int) -> float:
    """Distance walked (m): the path length of the planar position's moving average over
    `window` timesteps (the body's sway within a step is not walking)."""

    if len(planar) <= window:
        return float((planar[-1] - planar[0]).norm()) if len(planar) else 0.0
    smooth = planar.unfold(0, window, 1).mean(-1)
    return float(torch.diff(smooth, dim=0).norm(dim=-1).sum())


def _imu_flags(
    attitude: Tensor[[int, *Mat3x3]],
    gyro: Tensor[[int, *XYZ]] | None,
    dt: float,
    usable: slice,
    config: LeggedConfig,
    stats: dict[str, float],
) -> list[str]:
    """Attitude jumps and the quaternion's rate against the gyro (module doc)."""

    if len(attitude) < 4 or dt <= 0:
        return []
    relative = attitude[:-1].transpose(-1, -2) @ attitude[1:]  # body-frame steps
    rate = se3.so3_log(relative)  # [T − 1, 3] rad per step
    inner = rate[usable.start : usable.stop - 1]
    jump = float(inner.norm(dim=-1).max())
    stats["attitude_step"] = jump
    flags = []
    if jump > config.max_attitude_step:
        flags.append(f"imu: attitude jump {math.degrees(jump):.0f} deg in one step")
    if gyro is not None and gyro.isfinite().all():
        measured = 0.5 * (gyro[:-1] + gyro[1:])[usable.start : usable.stop - 1]
        mismatch = float((inner / dt - measured).norm(dim=-1).median())
        stats["gyro_mismatch"] = mismatch
        if mismatch > config.max_gyro_mismatch:
            flags.append(f"imu: orientation rate off the gyro by {mismatch:.2f} rad/s")
    return flags


def _heading(
    attitude: Tensor[[int, *Mat3x3]],
    gyro: Tensor[[int, *XYZ]],
    time: Tensor[[int]],
    usable: slice,
    config: LeggedConfig,
    stats: dict[str, float],
) -> tuple[Tensor[[int, *Mat3x3]], list[str]]:
    """The quaternion's heading against the integrated gyro (module doc, "Heading against the
    gyro"): the attitude, its steady heading drift corrected when that explains the departure,
    and the flags."""

    vertical = (attitude @ gyro[..., None])[:, 2, 0][usable]
    elapsed = time[usable] - time[usable][0]
    integrated = torch.cat(
        (vertical[:1] * 0, torch.cumsum(0.5 * (vertical[1:] + vertical[:-1]) * elapsed.diff(), 0))
    )
    heading = torch.atan2(attitude[usable, 1, 0], attitude[usable, 0, 0])
    turned = torch.cat((heading[:1] * 0, torch.cumsum(_wrapped(torch.diff(heading)), 0)))
    apart = turned - integrated
    drift = math.degrees(float(apart.abs().max()))
    stats["gyro_yaw_drift_deg"] = drift
    if drift <= config.max_gyro_yaw_drift:
        return attitude, []
    design = torch.stack((torch.ones_like(elapsed), elapsed, integrated), -1)
    fit = torch.linalg.lstsq(design, apart[:, None]).solution[:, 0]
    rate, scale = math.degrees(float(fit[1])), float(fit[2])
    residual = math.degrees(float((apart - design @ fit).abs().max()))
    stats["heading_drift_rate"], stats["gyro_scale"] = rate, scale
    stats["heading_residual_deg"] = residual
    steady = abs(scale) <= config.max_gyro_scale and residual <= config.max_heading_residual
    if config.heading != "flag" and steady and abs(rate) <= config.min_drift_rate:
        return attitude, []
    if config.heading == "correct" and steady and abs(rate) <= config.max_drift_rate:
        angle = -fit[1] * (time - time[usable][0])
        stats["heading_corrected_deg"] = math.degrees(float(angle.abs().max()))
        turn = se3.so3_exp(torch.stack((0 * angle, 0 * angle, angle), -1)).to(attitude)
        return turn @ attitude, []
    return attitude, [
        f"imu: heading off the integrated gyro by {drift:.0f} deg (drift {rate:.2f} deg/s, "
        f"gyro scale {scale:+.1%}, residual {residual:.0f} deg)"
    ]


def _wrapped[T: IntVar](angle: Tensor[[T]]) -> Tensor[[T]]:
    """Angles wrapped to (−π, π]."""

    return torch.remainder(angle + math.pi, 2 * math.pi) - math.pi


def episode_odometry[T: IntVar, NQ: IntVar](
    robot: Robot[int, int, int],
    qpos: Tensor[[T, NQ]],
    base: str,
    feet: tuple[tuple[str, tuple[float, float, float]], ...],
    quaternion: Tensor[[T, *XYZW]],
    load: Tensor[[T, int]],
    time: Tensor[[T]],
    gyro: Tensor[[T, *XYZ]] | None = None,
    config: LeggedConfig | None = None,
) -> LeggedOdometry[T, int]:
    """`legged_motion` of one episode: the sole points of `feet` (body, point in its frame) in
    the `base` body's frame by forward kinematics of `qpos`, the IMU quaternion (x, y, z, w, the
    IMU taken as aligned with the base) and each foot's load."""

    from r4r.rago.kinematics import forward_kinematics

    world = forward_kinematics(robot, qpos)
    base_from_world = se3.inverse(world[:, robot.body(base)])
    soles = []
    for body, point in feet:
        local = torch.tensor([*point, 1.0], dtype=qpos.dtype, device=qpos.device)
        soles.append((base_from_world @ world[:, robot.body(body)] @ local)[:, :3])
    attitude = attitude_from_quaternion(quaternion)
    return legged_motion(torch.stack(soles, 1), attitude, load, time, gyro, config)
