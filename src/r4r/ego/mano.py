"""ViDiHand2's MANO joints and joint-to-MANO fit, vendored with a per-joint mask.

Adapted from https://github.com/NTUYWANG103/ViDiHand `utils/mano.py` at 23cf80c292f2 (2026-11-24;
the repository has no LICENSE file). Kept: the 21-joint forward kinematics (`ManoModel.joints`) and
the batched Levenberg–Marquardt fit (`joint2mano`) with its priors, step size, damping schedule and
stopping rule, so results compare element by element with a ViDiHand2 run. Changed:

- the MANO arrays are read straight from `MANO_RIGHT.pkl` (no smplx, scipy or chumpy needed);
- `joint_valid` [T, 2, 21] masks joints the source lacks: they get zero residual weight, and
  centring, the starting palm rotation and the translation use the valid joints only;
- no CUDA-graph replay and no progress bar.

Conventions (unchanged): MANO joint order (wrist, index, middle, pinky, ring, thumb, then the five
tips), the left hand is the right model mirrored in x (`MIRROR`), `hand_pose` includes the MANO
mean pose, `cam_trans` is smplx's translation (not the wrist).

The MANO model files are licensed (https://mano.is.tue.mpg.de): never commit or upload them.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import numpy as np
import torch

from r4r.ego.frames import matrix_to_rotvec, rotvec_to_matrix

PALM = (0, 1, 4, 7, 10, 13)
FIT_CHUNK = 4096
MIRROR = np.array((-1.0, 1.0, 1.0), np.float32)
STALL_EVERY, STALL_GAIN = 10, 0.001
# A hand is fitted when it has this many valid joints, three of them on the palm
MIN_JOINTS, MIN_PALM = 10, 3


def _rodrigues(aa: torch.Tensor) -> torch.Tensor:
    """Rotation matrices of axis-angle vectors (Taylor-expanded near zero, differentiable)."""
    theta = aa.norm(dim=-1, keepdim=True)
    small = theta < 0.0001
    safe = theta.clamp_min(1e-12)
    a = torch.where(small, 1 - theta.square() / 6, torch.sin(theta) / safe)
    b = torch.where(small, 0.5 - theta.square() / 24, (1 - torch.cos(theta)) / safe.square())
    x, y, z = aa.unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*aa.shape[:-1], 3, 3)
    eye = torch.eye(3, device=aa.device, dtype=aa.dtype).expand_as(k)
    return eye + a[..., None] * k + b[..., None] * (k @ k)


def _kabsch(source: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Rotations mapping weighted-centred `source` [n, k, 3] onto `target` (batched SVD)."""
    h = torch.einsum("nki,nk,nkj->nij", source, weight, target)
    u, _, vt = torch.linalg.svd(h)
    sign = torch.det(vt.transpose(-1, -2) @ u.transpose(-1, -2))
    one = torch.ones_like(sign)
    return (
        vt.transpose(-1, -2)
        @ torch.diag_embed(torch.stack((one, one, sign), -1))
        @ u.transpose(-1, -2)
    )


def _bounded_pose(coordinates: torch.Tensor) -> torch.Tensor:
    """15 axis-angle vectors whose angles stay below π (a smooth tanh squash of the coordinates)."""
    aa = coordinates.reshape(-1, 15, 3)
    radius = math.pi - 1e-06
    radius -= 8 * torch.finfo(aa.dtype).eps * radius
    norm = aa.norm(dim=-1, keepdim=True)
    factor = radius * torch.tanh(norm / radius) / norm.clamp_min(1e-08)
    return aa * torch.where(norm < 1e-08, torch.ones_like(factor), factor)


def _gauss_jordan(a: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Batched `a x = rhs` by Gauss–Jordan without pivoting (`a` damped, positive definite)."""
    n = a.shape[-1]
    augmented = torch.cat((a, rhs), -1)
    for k in range(n):
        row = augmented[:, k] / augmented[:, k, k, None]
        augmented = augmented - augmented[:, :, k, None] * row[:, None, :]
        augmented[:, k] = row
    return augmented[:, :, n:]


def _centred(points: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Points [n, k, 3] minus their weighted centroid."""
    mean = (points * weight[..., None]).sum(1, keepdim=True) / weight.sum(1)[:, None, None]
    return points - mean


def _load(path: Path) -> dict[str, np.ndarray]:
    """The arrays of a MANO pickle; its sparse `J_regressor` (scipy csc) is densified by hand."""

    class _Sparse:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        def __setstate__(self, state: dict) -> None:
            self.__dict__.update(state)

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> type:
            if module.startswith("scipy.sparse"):
                return _Sparse
            return super().find_class(module, name)

    with path.open("rb") as handle:
        data = _Unpickler(handle, encoding="latin1").load()
    sparse = data["J_regressor"]
    regressor = np.zeros(sparse._shape)
    for column in range(sparse._shape[1]):
        start, stop = sparse.indptr[column], sparse.indptr[column + 1]
        regressor[sparse.indices[start:stop], column] = sparse.data[start:stop]
    return {
        "regressor": regressor,
        "v_template": np.asarray(data["v_template"]),
        "shapedirs": np.asarray(data["shapedirs"]),
        "posedirs": np.asarray(data["posedirs"]),
        "weights": np.asarray(data["weights"]),
        "hands_mean": np.asarray(data["hands_mean"]),
    }


class ManoModel:
    """The right MANO hand without PCA: 16 kinematic joints posed along the chain, then five tips."""

    tip_vertices = (744, 320, 443, 554, 671)
    parents = (-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14, 15, 3, 6, 12, 9)
    openpose = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)

    def __init__(self, path: Path, device: str = "cpu") -> None:
        self.device = torch.device(device)
        arrays = {
            k: torch.as_tensor(v, dtype=torch.float32, device=self.device)
            for k, v in _load(path).items()
        }
        tips = list(self.tip_vertices)
        self.hand_mean = arrays["hands_mean"].reshape(15, 3)
        self.joint_template = arrays["regressor"] @ arrays["v_template"]
        self.joint_dirs = torch.einsum("ji,ikb->jkb", arrays["regressor"], arrays["shapedirs"])
        self.tip_template = arrays["v_template"][tips]
        self.tip_dirs = arrays["shapedirs"][tips]
        # smplx keeps posedirs as [135, 778·3]; the pickle as [778, 3, 135]
        self.tip_posedirs = arrays["posedirs"][tips].permute(2, 0, 1)
        self.tip_weights = arrays["weights"][tips]
        self.chain = torch.as_tensor(self.parents[1:16], device=self.device)
        self.identity = torch.eye(3, device=self.device)
        self.homogeneous = torch.tensor((0.0, 0.0, 0.0, 1.0), device=self.device)

    def joints(self, rotations: torch.Tensor, betas: torch.Tensor) -> torch.Tensor:
        """21 joints [n, 21, 3] of right hands from rotations [n, 16, 3, 3] (mean included) and betas [n, 10]."""
        n = len(rotations)
        rest = self.joint_template + torch.einsum("jkb,nb->njk", self.joint_dirs, betas)
        offsets = torch.cat((rest[:, :1], rest[:, 1:] - rest[:, self.chain]), 1)
        local = torch.cat(
            (torch.cat((rotations, offsets[..., None]), -1), self.homogeneous.expand(n, 16, 1, 4)),
            -2,
        )
        world = [local[:, 0]]
        for joint in range(1, 16):
            world.append(world[self.parents[joint]] @ local[:, joint])
        world = torch.stack(world, 1)
        rotation, posed = world[:, :, :3, :3], world[:, :, :3, 3]
        skin = posed - (rotation @ rest[..., None])[..., 0]
        feature = (rotations[:, 1:] - self.identity).reshape(n, 135)
        tips = (
            self.tip_template
            + torch.einsum("jkb,nb->njk", self.tip_dirs, betas)
            + torch.einsum("np,pjk->njk", feature, self.tip_posedirs)
        )
        tips = (torch.einsum("vj,njab->nvab", self.tip_weights, rotation) @ tips[..., None])[..., 0]
        tips = tips + torch.einsum("vj,nja->nva", self.tip_weights, skin)
        return torch.cat((posed, tips), 1)

    @torch.no_grad()
    def mano2joint(self, parameters: dict[str, np.ndarray]) -> np.ndarray:
        """Camera-space joints [T, 2, 21, 3] (MANO order) of axis-angle MANO parameters (NaN where not valid)."""
        result = np.full((len(parameters["transl"]), 2, 21, 3), np.nan, np.float32)
        for side in (0, 1):
            rows = np.flatnonzero(parameters["valid"][:, side])
            if len(rows) == 0:
                continue
            rotvecs = np.concatenate(
                [
                    parameters["global_orient"][rows, side, None],
                    parameters["hand_pose"][rows, side].reshape(-1, 15, 3),
                ],
                1,
            )
            rotations = torch.as_tensor(
                rotvec_to_matrix(rotvecs), dtype=torch.float32, device=self.device
            )
            betas = torch.as_tensor(
                parameters["betas"][rows, side], dtype=torch.float32, device=self.device
            )
            sign = MIRROR if side == 0 else np.ones(3, np.float32)
            joints = self.joints(rotations, betas).cpu().numpy() * sign
            result[rows, side] = joints + parameters["transl"][rows, side, None]
        return result

    def joint2mano(
        self,
        joints3d: np.ndarray,
        valid: np.ndarray,
        joint_valid: np.ndarray,
        iterations: int = 60,
        pose_prior: float = 0.03,
        joint_noise_mm: float = 1.0,
    ) -> dict[str, np.ndarray]:
        """MANO (axis-angle, betas, `transl`) fitted to camera-space joints [T, 2, 21, 3] (MANO order).

        Each hand on its own: LM on the centred valid joints with ViDiHand2's pose and shape
        priors. NaN and `valid` false where a hand was not fitted.
        """
        joints3d = np.asarray(joints3d, np.float32)
        joint_valid = np.asarray(joint_valid, bool) & np.isfinite(joints3d).all(-1)
        palm = joint_valid[..., list(PALM)].sum(-1)
        valid = np.asarray(valid, bool) & (joint_valid.sum(-1) >= MIN_JOINTS) & (palm >= MIN_PALM)
        n = len(joints3d)
        result = {
            "global_orient": np.full((n, 2, 3), np.nan, np.float32),
            "hand_pose": np.full((n, 2, 45), np.nan, np.float32),
            "betas": np.full((n, 2, 10), np.nan, np.float32),
            "transl": np.full((n, 2, 3), np.nan, np.float32),
            "valid": valid,
        }
        frames, sides = np.nonzero(valid)
        if len(frames) == 0:
            return result
        mirror = np.where(sides[:, None] == 0, MIRROR, 1.0).astype(np.float32)
        target = np.nan_to_num(joints3d[frames, sides] * mirror[:, None])
        fitted = self._fit(
            target, joint_valid[frames, sides], iterations, pose_prior, joint_noise_mm
        )
        fitted["transl"] = fitted["transl"] * mirror
        for key, value in fitted.items():
            result[key][frames, sides] = value
        return result

    def _palm_start(self, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Starting global orientations (axis-angle): the mean-shape rest palm turned onto each target palm."""
        rest = self.joints(
            self.identity.expand(1, 16, 3, 3), torch.zeros(1, 10, device=self.device)
        )[:, list(PALM)]
        w = weight[:, list(PALM)]
        source = _centred(rest.expand(len(target), -1, -1), w)
        rotation = _kabsch(source, _centred(target[:, list(PALM)], w), w)
        return torch.as_tensor(
            matrix_to_rotvec(rotation.cpu().numpy()), dtype=torch.float32, device=self.device
        )

    @torch.no_grad()
    def _fit(
        self,
        joints: np.ndarray,
        joint_valid: np.ndarray,
        iterations: int,
        pose_prior: float,
        joint_noise_mm: float,
    ) -> dict[str, np.ndarray]:
        """MANO parameters of right hands [n, 21, 3]; the translation matches the valid joints' centroid."""
        target = torch.as_tensor(joints, device=self.device)
        weight = torch.as_tensor(joint_valid, dtype=torch.float32, device=self.device)
        x = torch.cat(
            (self._palm_start(target, weight), torch.zeros(len(target), 55, device=self.device)), 1
        )
        self._solve(target, weight, x, iterations, pose_prior, joint_noise_mm)
        betas = x[:, 48:]
        rotvecs = (
            torch.cat((x[:, None, :3], _bounded_pose(x[:, 3:48]) + self.hand_mean), 1).cpu().numpy()
        )
        rotations = torch.as_tensor(
            rotvec_to_matrix(rotvecs), dtype=torch.float32, device=self.device
        )
        model = self.joints(rotations, betas)
        weights = weight[..., None]
        translation = ((target - model) * weights).sum(1) / weights.sum(1)
        rotvecs = matrix_to_rotvec(rotations.cpu().numpy().astype(np.float64)).astype(np.float32)
        return {
            "global_orient": rotvecs[:, 0],
            "hand_pose": rotvecs[:, 1:].reshape(-1, 45),
            "betas": betas.cpu().numpy(),
            "transl": translation.cpu().numpy(),
        }

    def _solve(
        self,
        target: torch.Tensor,
        weight: torch.Tensor,
        x: torch.Tensor,
        iterations: int,
        pose_prior: float,
        joint_noise_mm: float,
    ) -> None:
        """Refine x = [global orient 3, pose coordinates 45, betas 10] in place (batched LM, mm units).

        Forward-difference Jacobians on the centred joints; stops once no hand's energy falls by
        more than 0.1 % over 10 steps.
        """
        device, mean, n, step_size = self.device, self.hand_mean, x.shape[1], 0.001
        scale, pose_weight, shape_weight = (
            1000.0 / math.sqrt(21),
            math.sqrt(pose_prior),
            joint_noise_mm / math.sqrt(21),
        )
        basis, identity = torch.eye(n, device=device) * step_size, torch.eye(n, device=device)

        def solver(
            target: torch.Tensor, weight: torch.Tensor, x: torch.Tensor
        ) -> tuple[object, torch.Tensor]:
            m = len(x)
            goal = _centred(target, weight) * scale

            def residuals(x: torch.Tensor) -> torch.Tensor:
                copies = len(x) // m
                offsets, betas = _bounded_pose(x[:, 3:48]), x[:, 48:]
                joints = self.joints(
                    _rodrigues(torch.cat((x[:, None, :3], offsets + mean), 1)), betas
                )
                w = weight.repeat(copies, 1)
                data = (
                    (_centred(joints, w) * scale - goal.repeat(copies, 1, 1)) * w[..., None]
                ).reshape(len(x), -1)
                return torch.cat(
                    (data, pose_weight * offsets.reshape(len(x), -1), shape_weight * betas), 1
                )

            damping = torch.full((m,), 10.0, device=device)
            r = residuals(x)
            energy = r.square().sum(1)

            def step() -> None:
                shifted = (x[None] + basis[:, None]).reshape(n * m, n)
                jacobian = ((residuals(shifted).reshape(n, m, -1) - r[None]) / step_size).permute(
                    1, 2, 0
                )
                normal = jacobian.transpose(1, 2) @ jacobian
                damped = (
                    normal
                    + (damping[:, None, None] * normal.diagonal(dim1=1, dim2=2)[..., None] + 1e-09)
                    * identity
                )
                x_new = x - _gauss_jordan(damped, jacobian.transpose(1, 2) @ r[..., None])[..., 0]
                r_new = residuals(x_new)
                e_new = r_new.square().sum(1)
                accept = torch.isfinite(e_new) & (e_new < energy)
                x.copy_(torch.where(accept[:, None], x_new, x))
                r.copy_(torch.where(accept[:, None], r_new, r))
                energy.copy_(torch.where(accept, e_new, energy))
                damping.copy_(torch.where(accept, damping * 0.1, damping * 10.0).clamp(1e-09, 1e09))

            return step, energy

        chunks = [
            solver(target[a : a + FIT_CHUNK], weight[a : a + FIT_CHUNK], x[a : a + FIT_CHUNK])
            for a in range(0, len(x), FIT_CHUNK)
        ]
        steps = [s for s, _ in chunks]
        energy = lambda: torch.cat([e for _, e in chunks])  # noqa: E731
        settled = energy().clone()
        for step_index in range(iterations):
            for step in steps:
                step()  # type: ignore[operator]
            if step_index % STALL_EVERY == STALL_EVERY - 1:
                current = energy()
                if bool((settled - current <= STALL_GAIN * settled).all()):
                    break
                settled = current.clone()
