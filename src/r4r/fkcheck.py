"""Recorded end-effector poses against forward kinematics (`r4r fkcheck`): is the description
exact, off by a constant, or wrong?

A dataset that records each arm's end-effector pose next to its joint states names it in the
priors' `ee_record` block, per arm, in the fields of `ik` (`r4r.ik`) without the chain:

```json
"ee_record": {"left": {"feature": "observation.state", "position": [14, 15, 16],
                       "orientation": [17, 18, 19, 20], "rotation": "quat_xyzw",
                       "frame": {"body": "left_base_link"}, "body": "left_link6",
                       "tool": {"position": [0, 0, 0.1]}, "joints": ["left_joint2"]}}
```

`feature` may be a list (columns concatenated, e.g. position and quaternion recorded apart).
`frame_scope: "episode"` gives each episode its own record frame (a base re-placed per
episode, a world frame per episode). `joints` (optional) names the joints whose zero is
fitted; default every joint between the frame's body and `body`. With `F` the record's frame
(`frame`) and `T` the tool (`tool`), the record at frame t is modelled as

    record_t = F⁻¹ · W_frame(q_t)⁻¹ · W_body(q_t + δ) · T

with `q_t` the priors' joint state (and their `kinematics` offsets). Stages, per arm:

1. **Model test**, independent of `F` and `T`: the rotation angle between two frames of an
   episode, recorded against forward kinematics (`|∠(R_tᵀ R_s)|` is unchanged by a fixed
   rotation on either side). A wrong chain shows here whatever the frames.
2. **As configured:** residuals with the block's `F` and `T`.
3. **Frame and tool fitted** (12 numbers, or 6 per episode plus 6; rotations started from
   the 24 axis-aligned turns of the tool, translations by linear least squares, then
   Levenberg–Marquardt under a Cauchy loss of width `ROBUST`).
4. **Joint offsets** `δ` added, each with a Gaussian prior (`JOINT_PRIOR_DEG`): the posterior
   std from the Gauss–Newton Hessian (residuals scaled by their robust spread), and *identifiable*
   when it is under half the prior's (a base yaw trades with `F`, a last wrist roll with `T`).
5. **Groups:** stage 4 again on disjoint groups of episodes: the spread of `δ` and of the tool
   between groups says whether an offset is consistent across episodes. Per episode, the
   median residual of stages 2-4: an episode on another joint zero (Piper firmware) or another
   record stands out.

Residuals are position (mm) and rotation (deg); rotation is weighed `ROTATION_WEIGHT` metres
per radian in the fits. A frame whose stage-3 residual exceeds `OUTLIER` times the median is
dropped once (record glitches) and counted. `--lags` refits with the record shifted against
the joints.
"""

from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import torch

from r4r.geometry import se3
from r4r.ik import frame_from_record, ik_arms
from r4r.rago.ik import branch
from r4r.rago.kinematics import apply_couplings, corrected_qpos, forward_kinematics
from r4r.rago.robot import HINGE, body_mounts, load_robot, qpos_from_state

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from torch import Tensor

    from r4r.data.priors import JsonObject
    from r4r.ik import IkArm
    from r4r.rago.robot import BodyMount, Robot
    from r4r.types import Mat3x3, Mat4x4

# Metres of position per radian of rotation in the fits (1 deg weighs as 1.7 mm)
ROTATION_WEIGHT = 0.1
# Cauchy loss width in scaled residuals (scale: 1 mm and 0.1 deg, then the robust spread of
# the frame and tool fit): a few episodes on another convention do not drag the fit
ROBUST = 3.0
# Prior std of a joint-zero offset (deg; mm for a slide)
JOINT_PRIOR_DEG = 5.0
JOINT_PRIOR_MM = 5.0
# A frame this many times the median stage-3 residual (and > 5 mm or 1 deg) is a glitch
OUTLIER = 8.0
# Frames apart in the model test (sampled frames)
MODEL_TEST_GAP = 5
# Verdict thresholds: exact under these medians after the frame and tool fit
EXACT_MM, EXACT_DEG = 1.0, 0.1
# The joint-offset fit counts as an improvement past this relative drop of the median
IMPROVEMENT = 0.3


def ee_records(raw: JsonObject) -> dict[str, IkArm]:
    """The priors' `ee_record` block, one `IkArm` per arm (`joints`: the offsets to fit,
    possibly empty; `rest` unused)."""

    filled = {}
    for name, block in raw.items():
        joints = list(block.get("joints", []))
        kept = {k: v for k, v in block.items() if k != "frame_scope"}
        filled[name] = {**kept, "joints": joints, "rest": [0.0] * len(joints)}
    return ik_arms(filled)


def frame_scopes(raw: JsonObject) -> dict[str, str]:
    """Per arm of an `ee_record` block, how often its record's frame may change: `dataset`
    (default) or `episode` (a base re-placed per episode, a world frame per episode)."""

    return {name: block.get("frame_scope", "dataset") for name, block in raw.items()}


@dataclass(frozen=True, slots=True)
class Arm:
    """One arm's samples: per episode, the corrected joint state `[T, nq]` and the record
    `[T, 4, 4]`, with the branch of the description that reaches `body` (index into
    `robots`) and the frame body's index in it."""

    name: str
    record: IkArm
    robots: list[Robot[int, int, int]]
    episodes: list[int]
    robot_of: list[int]  # per episode, its robot
    qpos: list[Tensor[[int, int]]]
    target: list[Tensor[[int, *Mat4x4]]]
    rotation: bool
    joints: tuple[str, ...]
    joint_slide: tuple[bool, ...]
    # One record frame per episode (else one for all)
    frame_per_episode: bool = False


def sample_arm(
    root: Path,
    name: str,
    record: IkArm,
    episodes: list[int],
    stride: int,
    lag: int = 0,
    kinematics: bool = True,
    frame_per_episode: bool = False,
) -> Arm:
    """Every `stride`-th frame of `episodes`: the joint state (the priors' mapping and, with
    `kinematics`, their joint offsets) and the record `lag` frames later (native rate),
    invalid rows (non-finite, zero quaternion) dropped."""

    from r4r.data.lerobot import _root, load_episode

    robots: dict[tuple[Path, tuple[BodyMount, ...]], int] = {}
    loaded: list[Robot[int, int, int]] = []
    robot_of, qpos, target, kept = [], [], [], []
    for episode in episodes:
        try:
            ep = load_episode(root, episode, stride=1, decode=())
        except FileNotFoundError:  # a partial delivery: its data file is missing
            continue
        mounts = body_mounts(ep.priors)
        key = (ep.robot, mounts)
        if key not in robots:
            robots[key] = len(loaded)
            loaded.append(_robot(ep.robot, mounts))
        full = loaded[robots[key]]
        q = qpos_from_state(full, ep.state.double(), ep.joints)
        if kinematics and ep.priors.kinematics is not None:
            q = corrected_qpos(full, q, ep.priors.kinematics.offsets, 0.0)
        q = apply_couplings(full, q)
        # Several features (a list): their columns concatenated
        features = [record.feature] if isinstance(record.feature, str) else list(record.feature)
        rows = _root(root).tables.rows(episode, features)
        values = torch.cat(
            [torch.as_tensor(rows[f]).double().reshape(len(q), -1) for f in features], 1
        )
        count = len(q)
        index = torch.arange(0, count, stride)
        shifted = index + ep.priors.state_shift  # the state's own rows
        source = (shifted + lag).clamp(0, count - 1)
        valid = (shifted + lag >= 0) & (shifted + lag < count)
        rec = values[source]
        state = q[index]  # load_episode already applied `state_shift`
        used = [c for c in (*record.position, *record.orientation) if isinstance(c, int)]
        valid &= rec[:, used].isfinite().all(1)
        if record.orientation and record.rotation.startswith("quat"):
            valid &= rec[:, list(record.orientation)].norm(dim=1) > 0.5
        # A record of zeros: not recorded (ActionNet's pose before tracking starts)
        valid &= rec[:, used].abs().sum(1) > 0
        if not valid.any():
            continue
        # Position only: an identity rotation (never compared)
        read = record if record.orientation else replace(record, rotation="fixed")
        pose = frame_from_record(rec[valid].nan_to_num(), read)
        robot_of.append(robots[key])
        qpos.append(state[valid])
        target.append(pose)
        kept.append(episode)
    if not kept:
        raise ValueError(f"{name}: no valid recorded pose in episodes {episodes}")
    return make_arm(name, record, loaded, kept, robot_of, qpos, target, frame_per_episode)


def make_arm(
    name: str,
    record: IkArm,
    robots: list[Robot[int, int, int]],
    episodes: list[int],
    robot_of: list[int],
    qpos: list[Tensor[[int, int]]],
    target: list[Tensor[[int, *Mat4x4]]],
    frame_per_episode: bool = False,
) -> Arm:
    """An arm's samples: per episode its joint state (couplings applied), its robot (index into
    `robots`, full descriptions) and its recorded poses."""

    cut = [_branch(r, record.body, record.frame_body) for r in robots]
    joints = record.joints or _chain_joints(cut[0], record)
    slide = tuple(cut[0].joint_kind[cut[0].joint_names.index(j)] != HINGE for j in joints)
    rotation = bool(record.orientation) and record.rotation != "fixed"
    return Arm(
        name, record, cut, episodes, robot_of, qpos, target, rotation, joints, slide,
        frame_per_episode,
    )  # fmt: skip


@functools.cache
def _robot(path: Path, mounts: tuple[BodyMount, ...]) -> Robot[int, int, int]:
    return load_robot(path, bodies=mounts)


def _branch(robot: Robot[int, int, int], body: str, frame: str | None) -> Robot[int, int, int]:
    """The description cut to `body`'s branch (couplings already applied to the state); whole
    when the record's frame body is not on it (a shoulder base beside the arm's chain)."""

    uncoupled = replace(robot, coupling=())
    cut = branch(uncoupled, body)
    return cut if frame is None or frame in cut.body_names else uncoupled


def _chain_joints(robot: Robot[int, int, int], record: IkArm) -> tuple[str, ...]:
    """The joints that move `body` relative to the record's frame body (default the root)."""

    def ancestors(body: int) -> set[int]:
        out = {body}
        while body:
            body = robot.body_parent[body]
            out.add(body)
        return out

    moving = ancestors(robot.body(record.body))
    if record.frame_body is not None:
        moving -= ancestors(robot.body(record.frame_body))
    return tuple(
        name
        for name, body in zip(robot.joint_names, robot.joint_body, strict=True)
        if body in moving
    )


@dataclass(frozen=True, slots=True)
class Fit:
    """A solved stage: the frame corrections `ΔF` (left; one, or one per episode), tool
    correction `ΔT` (right), joint offsets, residuals per sample (mm, deg) and the posterior
    std of the joint offsets."""

    delta_frame: Tensor[[int, *Mat4x4]]
    delta_tool: Tensor[[*Mat4x4]]
    offsets: Tensor[[int]]
    position_mm: Tensor[[int]]
    rotation_deg: Tensor[[int]]
    offsets_std: Tensor[[int]] = field(default_factory=lambda: torch.zeros(0))


class Model:
    """`record_t ≈ ΔF · A_t(δ) · ΔT`, `A_t = F₀⁻¹ W_frame⁻¹ W_body(q_t + δ) T₀` over an arm's
    samples (frames `keep` of them)."""

    def __init__(self, arm: Arm, keep: Tensor[[int]] | None = None) -> None:
        self.arm = arm
        record = arm.record
        self.frame0_inv = se3.inverse(_pose(record.frame))
        self.tool0 = _pose(record.tool)
        self.target = torch.cat(arm.target)
        self.episode = torch.cat([torch.full((len(t),), i) for i, t in enumerate(arm.target)])
        self.keep = torch.ones(len(self.target), dtype=torch.bool) if keep is None else keep
        # Which record frame each sample uses
        self.frames = len(arm.target) if arm.frame_per_episode else 1
        self.frame_index = self.episode if arm.frame_per_episode else torch.zeros_like(self.episode)
        cut = arm.robots[0]
        self.qpos_index = [cut.joint_qpos[cut.joint_names.index(j)] for j in arm.joints]

    def chain(self, offsets: Tensor[[int]]) -> Tensor[[int, *Mat4x4]]:
        """`A_t(δ)` for every sample."""

        out = []
        for robot_index, q in zip(self.arm.robot_of, self.arm.qpos, strict=True):
            robot = self.arm.robots[robot_index]
            if len(offsets):
                q = q.clone()
                q[:, self.qpos_index] += offsets
            world = forward_kinematics(robot, q)
            body = world[:, robot.body(self.arm.record.body)]
            if self.arm.record.frame_body is not None:
                body = se3.inverse(world[:, robot.body(self.arm.record.frame_body)]) @ body
            out.append(self.frame0_inv @ body @ self.tool0)
        return torch.cat(out)

    def residual(
        self,
        delta_frame: Tensor[[int, *Mat4x4]],
        chain: Tensor[[int, *Mat4x4]],
        delta_tool: Tensor[[*Mat4x4]],
        keep: Tensor[[int]] | None = None,
    ) -> tuple[Tensor[[int, 3]], Tensor[[int, 3]]]:
        """Position (m) and rotation (rad, `log(R_recᵀ R)`) residuals of every sample (of the
        samples `keep`, with `chain` already cut to them)."""

        target = self.target if keep is None else self.target[keep]
        index = self.frame_index if keep is None else self.frame_index[keep]
        predicted = delta_frame[index] @ chain @ delta_tool
        position = predicted[:, :3, 3] - target[:, :3, 3]
        rotation = se3.so3_log(target[:, :3, :3].transpose(1, 2) @ predicted[:, :3, :3])
        return position, rotation


def model_test(
    arm: Arm, chain: Tensor[[int, *Mat4x4]], target: Tensor[[int, *Mat4x4]]
) -> Tensor[[int]]:
    """|recorded − FK| rotation angle (deg) between samples `MODEL_TEST_GAP` apart in each
    episode: independent of the record's frame and tool."""

    out, start = [], 0
    for t in arm.target:
        n = len(t)
        a, b = (
            torch.arange(start, start + n - MODEL_TEST_GAP),
            torch.arange(start + MODEL_TEST_GAP, start + n),
        )
        start += n
        if not len(a):
            continue
        fk = _angle(chain[a, :3, :3].transpose(1, 2) @ chain[b, :3, :3])
        rec = _angle(target[a, :3, :3].transpose(1, 2) @ target[b, :3, :3])
        out.append((fk - rec).abs())
    return torch.rad2deg(torch.cat(out)) if out else torch.zeros(0)


def _angle(rotation: Tensor[[int, *Mat3x3]]) -> Tensor[[int]]:
    trace = rotation.diagonal(dim1=1, dim2=2).sum(1)
    return torch.acos(((trace - 1) / 2).clamp(-1, 1))


def configured(model: Model) -> Fit:
    """Stage 2: the block's frame and tool as they are."""

    eye = torch.eye(4, dtype=torch.float64)
    frames = eye.expand(model.frames, 4, 4)
    chain = model.chain(torch.zeros(0, dtype=torch.float64))
    position, rotation = model.residual(frames, chain, eye)
    return _fit(frames, eye, torch.zeros(0, dtype=torch.float64), position, rotation)


def _fit(
    delta_frame: Tensor[[int, *Mat4x4]],
    delta_tool: Tensor[[*Mat4x4]],
    offsets: Tensor[[int]],
    position: Tensor[[int, 3]],
    rotation: Tensor[[int, 3]],
    std: Tensor[[int]] | None = None,
) -> Fit:
    return Fit(
        delta_frame,
        delta_tool,
        offsets,
        1000 * position.norm(dim=1),
        torch.rad2deg(rotation.norm(dim=1)),
        torch.zeros(len(offsets)) if std is None else std,
    )


def start(
    model: Model, chain: Tensor[[int, *Mat4x4]]
) -> tuple[Tensor[[int, *Mat4x4]], Tensor[[*Mat4x4]]]:
    """`ΔF` (per record frame) and `ΔT` from closed forms: with rotations, the best of the 24
    axis-aligned tool turns (each with its frames' rotations, projected means), then the
    translations by linear least squares; position only, Kabsch per frame alternated with the
    tool translation."""

    keep = model.keep
    a, target, index = chain[keep], model.target[keep], model.frame_index[keep]
    eye = torch.eye(3, dtype=torch.float64)
    frames = torch.eye(3, dtype=torch.float64).repeat(model.frames, 1, 1)
    if model.arm.rotation:
        best = None
        for turn in axis_rotations():
            m = target[:, :3, :3] @ (a[:, :3, :3] @ turn).transpose(1, 2)
            rotations = torch.stack(
                [_project(m[index == f].sum(0)) if (index == f).any() else eye
                 for f in range(model.frames)]
            )  # fmt: skip
            residual = target[:, :3, :3].transpose(1, 2) @ rotations[index] @ a[:, :3, :3] @ turn
            cost = _angle(residual).mean()
            if best is None or cost < best[0]:
                best = (cost, rotations, turn)
        assert best is not None
        _, frames, tool_rotation = best
        tool_t, frame_t = _translations(a, target, frames, tool_rotation, index)
    else:
        tool_rotation, tool_t = eye, torch.zeros(3, dtype=torch.float64)
        frame_t = torch.zeros(model.frames, 3, dtype=torch.float64)
        for _ in range(20):
            points = a[:, :3, :3] @ tool_t + a[:, :3, 3]
            for f in range(model.frames):
                if (index == f).any():
                    frames[f], frame_t[f] = _kabsch(points[index == f], target[index == f, :3, 3])
            tool_t, frame_t = _translations(a, target, frames, tool_rotation, index)
    return (
        se3.from_rotation_translation(frames, frame_t),
        se3.from_rotation_translation(tool_rotation, tool_t),
    )


def _translations(
    a: Tensor[[int, *Mat4x4]],
    target: Tensor[[int, *Mat4x4]],
    frames: Tensor[[int, *Mat3x3]],
    tool: Tensor[[*Mat3x3]],
    index: Tensor[[int]],
) -> tuple[Tensor[[3]], Tensor[[int, 3]]]:
    """The tool's translation and each frame's given the rotations (`index`: each sample's
    frame): `p_rec − R_F p_A = R_F R_A t_T + t_F`, linear."""

    count = len(frames)
    rotation = frames[index]
    design = torch.zeros(len(a), 3, 3 + 3 * count, dtype=a.dtype)
    design[:, :, :3] = rotation @ a[:, :3, :3]
    for f in range(count):
        design[index == f, :, 3 + 3 * f : 6 + 3 * f] = torch.eye(3, dtype=a.dtype)
    rhs = target[:, :3, 3] - (rotation @ a[:, :3, 3:])[..., 0]
    used = torch.zeros(3 + 3 * count, dtype=torch.bool)
    used[:3] = True
    for f in range(count):
        used[3 + 3 * f : 6 + 3 * f] = bool((index == f).any())
    flat = design.reshape(-1, 3 + 3 * count)[:, used]
    solution = torch.zeros(3 + 3 * count, dtype=a.dtype)
    solution[used] = torch.linalg.lstsq(flat, rhs.reshape(-1, 1)).solution[:, 0]
    return solution[:3], solution[3:].reshape(count, 3)


def _project(m: Tensor[[*Mat3x3]]) -> Tensor[[*Mat3x3]]:
    u, _, vh = torch.linalg.svd(m)
    d = torch.sign(torch.det(u @ vh))
    return u @ torch.diag(torch.tensor([1.0, 1.0, float(d)], dtype=m.dtype)) @ vh


def _kabsch(
    source: Tensor[[int, 3]], target: Tensor[[int, 3]]
) -> tuple[Tensor[[*Mat3x3]], Tensor[[3]]]:
    cs, ct = source.mean(0), target.mean(0)
    rotation = _project((target - ct).T @ (source - cs))
    return rotation, ct - rotation @ cs


@functools.cache
def axis_rotations() -> tuple[Tensor[[*Mat3x3]], ...]:
    """The 24 rotations mapping coordinate axes to signed coordinate axes."""

    out = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for signs in (
            (1, 1, 1),
            (1, 1, -1),
            (1, -1, 1),
            (1, -1, -1),
            (-1, 1, 1),
            (-1, 1, -1),
            (-1, -1, 1),
            (-1, -1, -1),
        ):
            m = torch.zeros(3, 3, dtype=torch.float64)
            for row, (col, sign) in enumerate(zip(perm, signs, strict=True)):
                m[row, col] = sign
            if torch.det(m) > 0:
                out.append(m)
    return tuple(out)


def solve(
    model: Model,
    start_frame: Tensor[[int, *Mat4x4]],
    start_tool: Tensor[[*Mat4x4]],
    fit_offsets: bool,
    scale: tuple[float, float] = (1e-3, math.radians(0.1)),
    iterations: int = 40,
) -> Fit:
    """Levenberg–Marquardt on `ΔF` (per record frame), `ΔT` (and the joint offsets with their
    priors) from a start; residuals divided by `scale` (position m, rotation rad);
    finite-difference Jacobian (the chain is re-evaluated only for the joint offsets)."""

    arm = model.arm
    rotation_free = arm.rotation
    n_offsets = len(arm.joints) if fit_offsets else 0
    prior = torch.tensor(
        [JOINT_PRIOR_MM / 1000 if s else math.radians(JOINT_PRIOR_DEG) for s in arm.joint_slide][
            :n_offsets
        ],
        dtype=torch.float64,
    )
    # Parameters: each ΔF (v, ω), ΔT (v, ω), the offsets. Held: ΔT's rotation without
    # recorded rotations, the frame of an episode with no sample kept
    tool_at = 6 * model.frames
    offsets_at = tool_at + 6
    free = torch.ones(offsets_at + n_offsets, dtype=torch.bool)
    if not rotation_free:
        free[tool_at + 3 : offsets_at] = False
    keep = model.keep
    for f in range(model.frames):
        free[6 * f : 6 * f + 6] = bool((model.frame_index[keep] == f).any())
    theta = torch.zeros(offsets_at + n_offsets, dtype=torch.float64)
    base_chain = model.chain(torch.zeros(0, dtype=torch.float64))

    def poses(theta: Tensor[[int]]) -> tuple[Tensor[[int, *Mat4x4]], Tensor[[*Mat4x4]]]:
        frames = se3.se3_exp(theta[:tool_at].reshape(-1, 6)) @ start_frame
        return frames, start_tool @ se3.se3_exp(theta[tool_at:offsets_at])

    def residuals(
        theta: Tensor[[int]], chain: Tensor[[int, *Mat4x4]] | None = None
    ) -> Tensor[[int]]:
        frames, tool = poses(theta)
        if chain is None:
            chain = model.chain(theta[offsets_at:]) if n_offsets else base_chain
        position, rotation = model.residual(frames, chain[keep], tool, keep)
        sample = position / scale[0]
        if rotation_free:
            sample = torch.cat((sample, rotation / scale[1]), 1)
        # Cauchy loss per sample, `ρ(n²) = δ² log(1 + n²/δ²)`, as a rescaled residual
        norm2 = (sample**2).sum(1).clamp_min(1e-24)
        factor = (ROBUST**2 * torch.log1p(norm2 / ROBUST**2) / norm2).sqrt()
        parts = [(sample * factor[:, None]).reshape(-1)]
        if n_offsets:
            parts.append(theta[offsets_at:] / prior)
        return torch.cat(parts)

    def jacobian(theta: Tensor[[int]]) -> Tensor[[int, int]]:
        columns = []
        chain = model.chain(theta[offsets_at:]) if n_offsets else base_chain
        for p in range(len(theta)):
            if not free[p]:
                columns.append(None)
                continue
            step = 1e-6
            up, down = theta.clone(), theta.clone()
            up[p] += step
            down[p] -= step
            reuse = chain if p < offsets_at else None
            columns.append((residuals(up, reuse) - residuals(down, reuse)) / (2 * step))
        size = len(next(c for c in columns if c is not None))
        return torch.stack(
            [torch.zeros(size, dtype=torch.float64) if c is None else c for c in columns], 1
        )

    theta, r = _levenberg_marquardt(residuals, jacobian, theta, free, iterations)
    # Posterior std of the offsets: residuals scaled by their own RMS (σ² from the data)
    std = torch.zeros(n_offsets, dtype=torch.float64)
    if n_offsets:
        jac = jacobian(theta)
        data = len(r) - n_offsets
        # Scaled residuals have unit RMS unless `scale` hit its floor (an exact record): the
        # floor is then the noise level
        sigma2 = max(float((r[:data] ** 2).mean()), 1.0)
        h = jac[:data].T @ jac[:data] / sigma2
        h = h + torch.diag(torch.cat((torch.zeros(offsets_at), 1 / prior**2)).double())
        h = h + torch.diag((~free).double())
        std = torch.linalg.pinv(h, hermitian=True).diagonal()[offsets_at:].clamp_min(0).sqrt()
    frames, tool = poses(theta)
    chain = model.chain(theta[offsets_at:]) if n_offsets else base_chain
    position, rotation = model.residual(frames, chain, tool)
    return _fit(frames, tool, theta[offsets_at:], position, rotation, std)


def _levenberg_marquardt(
    residuals: Callable[[Tensor[[int]]], Tensor[[int]]],
    jacobian: Callable[[Tensor[[int]]], Tensor[[int, int]]],
    theta: Tensor[[int]],
    free: Tensor[[int]],
    iterations: int,
) -> tuple[Tensor[[int]], Tensor[[int]]]:
    """Minimise `‖residuals(θ)‖²` over the `free` parameters; returns θ and its residuals."""

    r = residuals(theta)
    cost = float(r @ r)
    damping = 1e-3
    jac = jacobian(theta)
    for _ in range(iterations):
        # Held parameters: a unit diagonal and no gradient
        h = jac.T @ jac + torch.diag((~free).double())
        g = torch.where(free, jac.T @ r, 0.0)
        step = torch.zeros_like(theta)
        for _ in range(10):
            step = torch.linalg.solve(h + damping * torch.diag(h.diagonal()), -g)
            r_trial = residuals(theta + step)
            if float(r_trial @ r_trial) < cost:
                theta, r, cost = theta + step, r_trial, float(r_trial @ r_trial)
                damping = max(damping / 3, 1e-9)
                break
            damping *= 4
            step = torch.zeros_like(theta)
        if float(step.abs().max()) < 1e-10:
            break
        jac = jacobian(theta)
    return theta, r


@dataclass(frozen=True, slots=True)
class JointOffset:
    """A fitted joint-zero offset (deg, or mm for a slide): its posterior std, its values on
    the groups of episodes, and the three tests: identifiable (std under half the prior's),
    consistent (groups within 4 std or 0.2), significant (over 3 × the larger of std and half
    the groups' spread, and 0.05)."""

    unit: str
    value: float
    std: float
    groups: list[float]
    identifiable: bool
    consistent: bool
    significant: bool


@dataclass(frozen=True, slots=True)
class ArmReport:
    """Everything `check_arm` measured on one arm (numbers as plain floats, JSON-ready)."""

    name: str
    episodes: int
    frames: int
    dropped: int
    rotation: bool
    model_test_deg: tuple[float, float]  # median, p90
    configured: dict[str, float]
    frame_tool: dict[str, float]
    frame: dict[str, list[float]]
    tool: dict[str, list[float]]
    frame_moved: tuple[float, float]  # mm, deg from the block's (the first episode's)
    tool_moved: tuple[float, float]
    frame_spread: tuple[float, float]  # per-episode frames: largest distance from the first
    offsets: dict[str, JointOffset]
    with_offsets: dict[str, float]
    groups_tool_spread: tuple[float, float]  # mm, deg
    # Per episode: the median position residual (mm) after the frame and tool fit, as
    # configured, and with the joint offsets (an episode on another joint zero stands out)
    per_episode_mm: dict[int, tuple[float, float, float]]
    lags: dict[int, float]
    verdict: str


def check_arm(arm: Arm, groups: int = 2, lagged: dict[int, Arm] | None = None) -> ArmReport:
    """Stages 1-5 (module doc) on one arm's samples."""

    model = Model(arm)
    chain = model.chain(torch.zeros(0, dtype=torch.float64))
    test = model_test(arm, chain, model.target) if arm.rotation else torch.zeros(0)
    as_is = configured(model)
    frame0, tool0 = start(model, chain)
    first = solve(model, frame0, tool0, fit_offsets=False)
    # Drop glitches once, then refit from the first solution
    error = first.position_mm / 1000 + (
        ROTATION_WEIGHT * torch.deg2rad(first.rotation_deg) if arm.rotation else 0
    )
    median = float(error.median())
    keep = ~((error > OUTLIER * median) & ((first.position_mm > 5) | (first.rotation_deg > 1)))
    model = Model(arm, keep)
    fitted = solve(model, first.delta_frame, first.delta_tool, fit_offsets=False)
    scale = (
        max(1.4826 * float(fitted.position_mm[keep].median()) / 1000, 1e-5),
        max(math.radians(1.4826 * float(fitted.rotation_deg[keep].median())), 1e-5),
    )
    joint = solve(model, fitted.delta_frame, fitted.delta_tool, fit_offsets=True, scale=scale)
    # Groups of episodes (round robin): the same joint fit on each
    per_group = []
    count = len(arm.episodes)
    for g in range(min(groups, count) if count > 1 else 0):
        mask = torch.tensor([e % min(groups, count) == g for e in range(count)])
        member = mask[model.episode] & keep
        sub = Model(arm, member)
        per_group.append(
            solve(sub, joint.delta_frame, joint.delta_tool, fit_offsets=True, scale=scale)
        )
    offsets = {}
    for i, name in enumerate(arm.joints):
        unit = 1000.0 if arm.joint_slide[i] else 180 / math.pi
        prior = JOINT_PRIOR_MM if arm.joint_slide[i] else JOINT_PRIOR_DEG
        value, std = float(joint.offsets[i]) * unit, float(joint.offsets_std[i]) * unit
        values = [float(f.offsets[i]) * unit for f in per_group]
        spread = max(values) - min(values) if values else math.nan
        identifiable = std < 0.5 * prior
        offsets[name] = JointOffset(
            unit="mm" if arm.joint_slide[i] else "deg",
            value=round(value, 3),
            std=round(std, 3),
            groups=[round(v, 3) for v in values],
            identifiable=identifiable,
            consistent=identifiable and bool(values) and spread < max(4 * std, 0.2),
            significant=identifiable
            and abs(value) > 3 * max(std, spread / 2 if values else 0, 0.05),
        )
    tool_spread = (0.0, 0.0)
    if len(per_group) > 1:
        tools = [f.delta_tool for f in per_group]
        tool_spread = max(
            (_moved(a, b) for i, a in enumerate(tools) for b in tools[i + 1 :]), key=lambda m: m[0]
        )
    lags = {}
    for lag, other in (lagged or {}).items():
        lag_model = Model(other)
        lag_fit = solve(
            lag_model, fitted.delta_frame, fitted.delta_tool, fit_offsets=False, iterations=15
        )
        lags[lag] = round(float(lag_fit.position_mm.median()), 3)
    record = arm.record
    frame_pose = _pose(record.frame) @ se3.inverse(fitted.delta_frame[0])
    frame_spread = max(
        (_moved(f, fitted.delta_frame[0]) for f in fitted.delta_frame), key=lambda m: m[0]
    )
    tool_pose = _pose(record.tool) @ fitted.delta_tool
    stats = _stats(fitted, keep, arm.rotation)
    as_configured = _stats(as_is, torch.ones_like(keep), arm.rotation)
    with_offsets = _stats(joint, keep, arm.rotation)
    return ArmReport(
        name=arm.name,
        episodes=count,
        frames=len(model.target),
        dropped=int((~keep).sum()),
        rotation=arm.rotation,
        model_test_deg=_median_p90(test),
        configured=as_configured,
        frame_tool=stats,
        frame=_pose_fields(frame_pose),
        tool=_pose_fields(tool_pose),
        frame_moved=_moved(fitted.delta_frame[0], torch.eye(4, dtype=torch.float64)),
        tool_moved=_moved(fitted.delta_tool, torch.eye(4, dtype=torch.float64)),
        frame_spread=frame_spread,
        per_episode_mm={
            e: (_median(as_is, model, i), _median(fitted, model, i), _median(joint, model, i))
            for i, e in enumerate(arm.episodes)
        },
        offsets=offsets,
        with_offsets=with_offsets,
        groups_tool_spread=tool_spread,
        lags=lags,
        verdict=_verdict(stats, with_offsets, offsets, arm.rotation, as_configured)
        + _lag_note(stats, lags),
    )


def _verdict(
    stats: dict[str, float],
    with_offsets: dict[str, float],
    offsets: dict[str, JointOffset],
    rotation: bool,
    *also: dict[str, float],
) -> str:
    """The verdict; `also`: other fits (the block as configured) that count for exactness."""

    exact = any(
        s["position_median_mm"] < EXACT_MM
        and (not rotation or s["rotation_median_deg"] < EXACT_DEG)
        for s in (stats, *also)
    )
    found = [n for n, o in offsets.items() if o.significant and o.consistent]
    better = with_offsets["position_median_mm"] < (1 - IMPROVEMENT) * stats["position_median_mm"]
    if exact and not found:
        return "exact"
    if found and better:
        return "joint offsets: " + ", ".join(found)
    if exact:
        return "exact (offsets within noise)"
    return "model mismatch" if not better else "joint offsets (inconsistent)"


def _lag_note(stats: dict[str, float], lags: dict[int, float]) -> str:
    """A note when the record matches the joints far better shifted by some frames."""

    if not lags:
        return ""
    lag, value = min(lags.items(), key=lambda item: item[1])
    if value < 0.5 * stats["position_median_mm"]:
        return f"; the record matches at lag {lag:+d} ({value:.2f} mm)"
    return ""


def _stats(fit: Fit, keep: Tensor[[int]], rotation: bool) -> dict[str, float]:
    p50, p90 = _median_p90(fit.position_mm[keep])
    out = {"position_median_mm": p50, "position_p90_mm": p90}
    if rotation:
        r50, r90 = _median_p90(fit.rotation_deg[keep])
        out |= {"rotation_median_deg": r50, "rotation_p90_deg": r90}
    return out


def _median_p90(values: Tensor[[int]]) -> tuple[float, float]:
    if not len(values):
        return (math.nan, math.nan)
    return (
        round(float(values.median()), 4),
        round(float(torch.quantile(values.double(), 0.9)), 4),
    )


def _median(fit: Fit, model: Model, episode: int) -> float:
    """The median position residual (mm) of one episode's samples."""

    return round(float(fit.position_mm[model.episode == episode].median()), 3)


def _moved(a: Tensor[[*Mat4x4]], b: Tensor[[*Mat4x4]]) -> tuple[float, float]:
    """Translation (mm) and rotation (deg) between two poses."""

    relative = se3.inverse(b) @ a
    angle = _angle(relative[None, :3, :3])[0]
    return (round(1000 * float(relative[:3, 3].norm()), 3), round(math.degrees(float(angle)), 4))


def _pose(fields: tuple[tuple[float, ...], tuple[float, ...]]) -> Tensor[[*Mat4x4]]:
    position, orientation = fields
    rotation = se3.quaternion_to_matrix(torch.tensor(orientation, dtype=torch.float64))
    return se3.from_rotation_translation(rotation, torch.tensor(position, dtype=torch.float64))


def _pose_fields(pose: Tensor[[*Mat4x4]]) -> dict[str, list[float]]:
    quaternion = se3.matrix_to_quaternion(pose[:3, :3])
    quaternion = quaternion * (1 if quaternion[0] >= 0 else -1)
    return {
        "position": [round(float(v), 5) for v in pose[:3, 3]],
        "orientation": [round(float(v), 5) for v in quaternion],
    }


def sample_episodes(total: int, count: int, seed: int = 0) -> list[int]:
    """`count` episodes spread over `0 … total − 1` (evenly, offset by `seed`)."""

    if count >= total:
        return list(range(total))
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, total, count + 1)
    return sorted(
        {int(rng.integers(int(a), max(int(a) + 1, int(b)))) for a, b in itertools.pairwise(edges)}
    )


def format_report(report: ArmReport, record: IkArm) -> str:
    """The report of one arm as text."""

    where = f"{record.body} in {record.frame_body or 'the root'}"
    lines = [
        f"{report.name} ({where}, {record.rotation if report.rotation else 'position only'}): "
        f"{report.episodes} episodes, {report.frames} frames, {report.dropped} dropped"
    ]

    def stats(s: dict[str, float]) -> str:
        text = f"position {s['position_median_mm']:.2f} mm (p90 {s['position_p90_mm']:.2f})"
        if "rotation_median_deg" in s:
            text += (
                f", rotation {s['rotation_median_deg']:.3f} deg (p90 {s['rotation_p90_deg']:.3f})"
            )
        return text

    if report.rotation:
        m50, m90 = report.model_test_deg
        lines.append(f"  model test (rotation between frames): median {m50:.3f} deg, p90 {m90:.3f}")
    lines.append(f"  as configured: {stats(report.configured)}")
    lines.append(f"  frame + tool fitted: {stats(report.frame_tool)}")
    (fm, fd), (tm, td), (gm, gd) = report.frame_moved, report.tool_moved, report.groups_tool_spread
    lines.append(f"    frame moved {fm:.1f} mm {fd:.2f} deg -> {report.frame}")
    if report.frame_spread[0] > 0:
        sm, sd = report.frame_spread
        lines.append(f"    per-episode frames differ up to {sm:.1f} mm {sd:.2f} deg")
    lines.append(
        f"    tool moved {tm:.1f} mm {td:.2f} deg -> {report.tool}"
        f" (groups differ {gm:.1f} mm {gd:.2f} deg)"
    )
    lines.append(f"  + joint offsets: {stats(report.with_offsets)}")
    overall = report.frame_tool["position_median_mm"]
    off = {e: v for e, v in report.per_episode_mm.items() if v[1] > max(3 * overall, 1.0)}
    if off:
        lines.append(
            "    episodes off (configured / frame+tool / +offsets, mm): "
            + ", ".join(f"{e}: {a:.1f}/{b:.1f}/{c:.1f}" for e, (a, b, c) in off.items())
        )
    for name, o in report.offsets.items():
        if not o.identifiable:
            lines.append(f"    {name}: not identifiable (trades with the frame or the tool)")
            continue
        flags = [k for k in ("consistent", "significant") if getattr(o, k)]
        lines.append(
            f"    {name}: {o.value:+.3f} ± {o.std:.3f} {o.unit}, groups {o.groups}"
            f" {' '.join(flags)}"
        )
    if report.lags:
        lines.append(
            "  record lag (frames: position median mm): "
            + ", ".join(f"{k:+d}: {v:.2f}" for k, v in sorted(report.lags.items()))
        )
    lines.append(f"  verdict: {report.verdict}")
    return "\n".join(lines)


def check_dataset(
    root: Path,
    episodes: list[int],
    frames: int = 150,
    groups: int = 2,
    lags: int = 0,
    arms: tuple[str, ...] = (),
    blocks: dict[str, JsonObject] | None = None,
    kinematics: bool = True,
) -> dict[str, tuple[IkArm, ArmReport]]:
    """Every arm of the priors' `ee_record` (or `blocks`) checked on `episodes`, about
    `frames` samples each; `lags`: also the frame and tool fit with the record shifted by
    −lags … +lags frames. `kinematics=False` leaves out the priors' joint offsets (the
    description alone)."""

    from r4r.data.lerobot import _root, load_episode

    raw = _root(root).priors.ee_record if blocks is None else blocks
    if not raw:
        raise ValueError(f"{root}: no `ee_record` in the priors")
    length = 0
    for episode in episodes:  # the first episode whose data file is delivered
        try:
            length = len(load_episode(root, episode, stride=1, decode=()).state)
            break
        except FileNotFoundError:
            continue
    stride = max(1, length // frames)
    out = {}
    scopes = frame_scopes(raw)
    for name, record in ee_records(raw).items():
        if arms and name not in arms:
            continue
        each = scopes[name] == "episode"
        arm = sample_arm(root, name, record, episodes, stride, 0, kinematics, each)
        lagged = {
            lag: sample_arm(root, name, record, arm.episodes, stride, lag, kinematics, each)
            for lag in range(-lags, lags + 1)
            if lag
        }
        out[name] = (record, check_arm(arm, groups, lagged))
    return out
