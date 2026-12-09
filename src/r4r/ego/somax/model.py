"""SOMA-X hand skeleton as plain torch: rest joints linear in the 20 identity coefficients and a
scale, forward kinematics, pose prior, and conversion to SOMA-X's own `SOMAHandLayer.pose`
parameters. Constants: `somax_hand.npz` (built by `r4r.ego.somax.build` from SOMA-X's native,
Apache-2.0 hand assets; nothing from MANO).

Internal rotations are *G-space* locals `L_j = O0ᵀ R_j O0` (R_j: SOMA's T-pose-relative pose,
`O0`: the wrist T-pose orient), so the world rotation relative to the zero pose is the plain chain
`G_j = G_parent L_j` and `P_j = P_parent + G_parent (Z_j − Z_parent)` (Z: zero-pose joints).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SIDES = ("left", "right")  # hand axis of the unified layout
# SOMA joint of each OpenPose/MediaPipe keypoint (wrist; thumb CMC MCP IP tip; index MCP PIP DIP tip; ...)
KP = (0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24)
# joints with rotation parameters (the *End joints have none)
ACTIVE = (0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22, 23)
LEVELS = ((1, 5, 10, 15, 20), (2, 6, 11, 16, 21), (3, 7, 12, 17, 22), (4, 8, 13, 18, 23), (9, 14, 19, 24))
# per finger: rotating joints (slot 3 of the thumb is padding), and keypoints (indices into 21)
CHAIN = ((1, 2, 3, 3), (5, 6, 7, 8), (10, 11, 12, 13), (15, 16, 17, 18), (20, 21, 22, 23))
CHAIN_REAL = ((True, True, True, False),) + ((True, True, True, True),) * 4
FINGER_KP = tuple(tuple(range(1 + 4 * f, 5 + 4 * f)) for f in range(5))


def hat(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(*v.shape[:-1], 3, 3)


def expm(w: torch.Tensor) -> torch.Tensor:
    th = w.norm(dim=-1, keepdim=True)[..., None]
    k = hat(w)
    small = th < 1e-4
    t = th.clamp_min(1e-12)
    a = torch.where(small, 1 - th**2 / 6, torch.sin(t) / t)
    b = torch.where(small, 0.5 - th**2 / 24, (1 - torch.cos(t)) / t**2)
    return torch.eye(3, dtype=w.dtype, device=w.device) + a * k + b * (k @ k)


def logm(r: torch.Tensor) -> torch.Tensor:
    """Axis-angle of rotation matrices (θ = atan2(sin, cos); near π the axis from the symmetric part)."""
    tr = r.diagonal(dim1=-2, dim2=-1).sum(-1)
    c = ((tr - 1) / 2).clamp(-1.0, 1.0)
    v = torch.stack((r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]), -1)
    s = v.norm(dim=-1) / 2
    th = torch.atan2(s, c)
    out = v * torch.where(s > 1e-6, th / (2 * s).clamp_min(1e-12), 0.5 + th**2 / 12)[..., None]
    near = c < -0.5  # θ > 120°: (R + Rᵀ)/2 − c I = (1 − c) a aᵀ
    if bool(near.any()):
        eye = torch.eye(3, dtype=r.dtype, device=r.device)
        b = (r + r.transpose(-1, -2)) / 2 - c[..., None, None] * eye
        i = b.diagonal(dim1=-2, dim2=-1).argmax(-1, keepdim=True)
        col = torch.gather(b, -1, i[..., None, :].expand(*b.shape[:-1], 1))[..., 0]
        axis = col / col.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        axis = axis * torch.where((axis * v).sum(-1, keepdim=True) < 0, -1.0, 1.0)
        out = torch.where(near[..., None], axis * th[..., None], out)
    return out


def jr_inv(w: torch.Tensor) -> torch.Tensor:
    """Inverse right Jacobian of SO(3): d log(R exp(δ)) / dδ at δ = 0."""
    th = w.norm(dim=-1, keepdim=True)[..., None]
    k = hat(w)
    t = th.clamp_min(1e-6)
    c = torch.where(th < 1e-4, torch.full_like(th, 1 / 12), 1 / t**2 - (1 + torch.cos(t)) / (2 * t * torch.sin(t)))
    return torch.eye(3, dtype=w.dtype, device=w.device) + 0.5 * k + c * (k @ k)


@lru_cache(maxsize=1)
def _constants() -> dict:
    d = np.load(HERE / "somax_hand.npz")
    return {k: d[k] for k in d.files}


def meta() -> dict:
    return json.loads(str(_constants()["meta"]))


class HandModel:
    """One side's skeleton, prior and SOMA-parameter conversion (float32 torch)."""

    def __init__(self, side: str, dtype: torch.dtype = torch.float32) -> None:
        assert side in SIDES, side
        c = _constants()
        t = lambda k: torch.tensor(c[f"{side}_{k}"], dtype=dtype)  # noqa: E731
        self.side = side
        self.dtype = dtype
        self.parents = [int(p) for p in c[f"{side}_parents"]]
        self.O0 = t("O0")
        self.Z0 = t("Z0")  # [25, 3] zero-pose joints, beta = 0, scale 1
        self.Zd = t("Zd")  # [25, 3, 20]
        self.mu = t("prior_mu")  # [25, 3] G-space log mean (0 for the wrist and End joints)
        self.sqrt_prec = t("prior_sqrt_prec")  # [25, 3, 3]
        self.par = torch.tensor(self.parents)

    def zero_joints(self, shape: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Zero-pose joints [..., 25, 3] of identity coefficients [..., 20] and scale [...]."""
        z = self.Z0 + torch.einsum("jkb,...b->...jk", self.Zd, shape.to(self.dtype))
        return z * scale.to(self.dtype)[..., None, None]

    def fk(self, local: torch.Tensor, root: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """World rotations G [N, 25, 3, 3] and positions P [N, 25, 3] from G-space locals
        [N, 25, 3, 3], the wrist position `root` [N, 3] and zero-pose joints z [N or 1, 25, 3]."""
        n = local.shape[0]
        z = z.expand(n, 25, 3)
        g = torch.empty_like(local)
        p = torch.empty(n, 25, 3, dtype=local.dtype, device=local.device)
        g[:, 0] = local[:, 0]
        p[:, 0] = root
        for level in LEVELS:
            lv = list(level)
            pa = [self.parents[j] for j in lv]
            gp = g[:, pa]
            g[:, lv] = gp @ local[:, lv]
            p[:, lv] = p[:, pa] + (gp @ (z[:, lv] - z[:, pa])[..., None])[..., 0]
        return g, p

    def to_soma(self, local: torch.Tensor, root: torch.Tensor, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """SOMA-X `SOMAHandLayer.pose` inputs: `global_orient` [N, 3] (poses[:, 0]), `hand_pose`
        [N, 24, 3] (poses[:, 1:], T-pose relative), `transl` [N, 3] (global_translation)."""
        r = self.O0 @ local @ self.O0.T
        aa = logm(r)
        return {"global_orient": aa[:, 0], "hand_pose": aa[:, 1:], "transl": root - z[..., 0, :].expand_as(root)}

    def from_soma(self, global_orient: torch.Tensor, hand_pose: torch.Tensor, transl: torch.Tensor,
                  z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """Inverse of `to_soma`: G-space locals and the wrist position."""
        aa = torch.cat([global_orient[:, None], hand_pose], 1).to(self.dtype)
        local = self.O0.T @ expm(aa) @ self.O0
        return local, transl.to(self.dtype) + z[..., 0, :].expand_as(transl)

    def joints(self, global_orient, hand_pose, shape, scale, transl) -> torch.Tensor:  # noqa: ANN001
        """SOMA joints [N, 25, 3] of SOMA parameters (equal to SOMAHandLayer.pose(...).joints)."""
        z = self.zero_joints(torch.as_tensor(shape), torch.as_tensor(scale))
        local, root = self.from_soma(torch.as_tensor(global_orient), torch.as_tensor(hand_pose),
                                     torch.as_tensor(transl), z)  # fmt: skip
        return self.fk(local, root, z.reshape(-1, 25, 3))[1]


@lru_cache(maxsize=2)
def hand(side: str) -> HandModel:
    return HandModel(side)
