"""Batched SOMA-X hand fit to 3D keypoints (OpenPose/MediaPipe 21 order, partial sets allowed).

1. Shape per sequence and side (`fit_shape`): 20 identity coefficients + log scale from the median
   segment lengths over the frames (Gauss-Newton with a unit Gaussian prior on β).
2. Pose per frame (`fit_pose`): palm Kabsch for the wrist, a level-by-level swing pass down the
   fingers from the prior's mean pose, then Levenberg-Marquardt steps with the exact lever-arm
   Jacobian, a per-joint Gaussian pose prior (SOMA-X's own pose PCA) and per-frame
   accept/reject; the normal equations are solved by their block-arrow structure (5 finger
   blocks of 12 unknowns, Schur complement on the wrist's 6).
3. Joint-definition offsets per source (`Definition`): a constant marker offset per keypoint in
   its joint's frame (MediaPipe wrist vs SOMA's radiocarpal joint, ...), and per-keypoint σ.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from .model import CHAIN, CHAIN_REAL, FINGER_KP, KP, LEVELS, HandModel, expm, hat, jr_inv, logm

PALM = (0, 1, 5, 9, 13, 17)  # wrist, thumb CMC, 4 MCPs (indices into 21)
TIPS = (4, 8, 12, 16, 20)
# 21-keypoint segments for the shape: the 20 tree bones and 3 MCP-MCP palm widths
SEGMENTS = tuple((0 if k % 4 == 1 else k - 1, k) for k in range(1, 21)) + ((5, 9), (9, 13), (13, 17))

FLAGS = {
    "sparse_input": 1,  # fewer than 15 valid keypoints (e.g. wrist + 5 tips sources)
    "high_residual": 2,  # fit_max_mm > 30 or fit_rms_mm > 15
    "implausible_pose": 4,  # a joint more than 4 σ from the pose prior's mean
    "bone_outlier": 8,  # an observed segment > 25 % off the sequence's shape
    "temporal_jump": 16,  # wrist turns > 90° between consecutive valid frames
    "not_converged": 32,  # the last LM step was rejected and the residual is high
    "default_shape": 64,  # too few frames for a shape fit: mean shape (β = 0), scale from size
    "chirality": 128,  # the observed palm is mirrored against the hand's side
}


@dataclass
class Definition:
    """A source's joint definition against SOMA: marker offsets (zero-pose frame of the keypoint's
    joint, metres at scale 1) and per-keypoint σ (m)."""

    name: str = "soma"
    offsets: np.ndarray = field(default_factory=lambda: np.zeros((2, 21, 3)))  # [left, right]
    sigma: np.ndarray = field(default_factory=lambda: np.full(21, 0.006))

    def tensors(self, side: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.tensor(self.offsets[side], dtype=dtype), torch.tensor(self.sigma, dtype=dtype))


# --- shape -------------------------------------------------------------------------------------


def segment_lengths(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Per-frame lengths [T, S] of SEGMENTS (NaN where an end is not valid)."""
    a, b = np.array(SEGMENTS).T
    d = np.linalg.norm(x[:, a] - x[:, b], axis=-1)
    return np.where(v[:, a] & v[:, b], d, np.nan)


def fit_shape(model: HandModel, x: np.ndarray, v: np.ndarray, offsets: np.ndarray,
              min_frames: int = 10, prior: float = 1.0, sigma: float = 0.003) -> dict:  # fmt: skip
    """β [20], scale, and a status for one sequence's keypoints x [T, 21, 3] (valid v [T, 21])."""
    lengths = segment_lengths(x, v)
    count = np.isfinite(lengths).sum(0)
    med = np.nanmedian(np.where(count >= min_frames, lengths, np.nan), 0) if len(x) else np.full(len(SEGMENTS), np.nan)
    # a second pass without frames far from the median (swapped fingers, depth collapse)
    if np.isfinite(med).any():
        rel = np.abs(lengths / med - 1)
        bad = np.nanmax(np.where(np.isfinite(rel), rel, 0), 1) > 0.25
        if (~bad).sum() >= min_frames:
            lengths2 = lengths[~bad]
            count = np.isfinite(lengths2).sum(0)
            med = np.nanmedian(np.where(count >= min_frames, lengths2, np.nan), 0)
    ok = np.isfinite(med)
    z0 = model.Z0.double().numpy()
    zd = model.Zd.double().numpy()
    kpj = np.array(KP)
    a, b = np.array(SEGMENTS).T
    if ok.sum() < 8 or not ok[[4, 8, 12]].any():  # too little: scale from what there is, mean shape
        scale = 1.0
        tips = np.linalg.norm(x[:, TIPS] - x[:, :1], axis=-1)
        tips = np.where(v[:, TIPS] & v[:, :1], tips, np.nan)
        if np.isfinite(tips).sum() >= min_frames:  # extended-finger reach (p95) vs the model's straight reach
            rest = np.linalg.norm(z0[kpj[list(TIPS)]] + offsets[list(TIPS)] - z0[0] - offsets[0], axis=-1)
            reach = np.nanpercentile(tips, 95, axis=0)
            r = reach / rest
            if np.isfinite(r).any():
                scale = float(np.clip(np.nanmedian(r), 0.75, 1.3))
        elif ok.sum():
            m0 = z0[kpj] + offsets
            rest = np.linalg.norm(m0[a] - m0[b], axis=-1)
            scale = float(np.clip(np.nanmedian(med[ok] / rest[ok]), 0.75, 1.3))
        return {"shape": np.zeros(20), "scale": scale, "default": True, "segments": int(ok.sum()),
                "residual_mm": float("nan")}  # fmt: skip
    beta, logs = np.zeros(20), 0.0
    for _ in range(12):
        s = math.exp(logs)
        m = (z0 + np.einsum("jkb,b->jk", zd, beta))[kpj] + offsets  # markers at scale 1
        dm = (zd[kpj][a] - zd[kpj][b])  # [S, 3, 20]
        diff = m[a] - m[b]
        length = np.linalg.norm(diff, axis=-1)
        u = diff / length[:, None]
        r = (s * length - med)[ok] / sigma
        jb = s * np.einsum("sk,skb->sb", u, dm)[ok] / sigma
        js = (s * length)[ok, None] / sigma
        jac = np.concatenate([np.concatenate([jb, js], 1), np.concatenate([np.eye(20) * prior, np.zeros((20, 1))], 1)])
        res = np.concatenate([r, beta * prior])
        step = np.linalg.solve(jac.T @ jac + 1e-6 * np.eye(21), -jac.T @ res)
        beta = np.clip(beta + step[:20], -3, 3)
        logs = float(np.clip(logs + step[20], math.log(0.6), math.log(1.6)))
        if np.abs(step).max() < 1e-5:
            break
    s = math.exp(logs)
    m = (z0 + np.einsum("jkb,b->jk", zd, beta))[kpj] + offsets
    resid = (s * np.linalg.norm(m[a] - m[b], axis=-1) - med)[ok]
    return {"shape": beta, "scale": s, "default": False, "segments": int(ok.sum()),
            "residual_mm": float(np.sqrt(np.mean(resid**2)) * 1000)}  # fmt: skip


# --- pose --------------------------------------------------------------------------------------


def _kabsch(a: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Rotation [N, 3, 3] taking points a [N or 1, K, 3] to b [N, K, 3] (weights w [N, K])."""
    w = w[..., None]
    ws = w.sum(1, keepdim=True).clamp_min(1e-9)
    ca, cb = (a * w).sum(1, keepdim=True) / ws, (b * w).sum(1, keepdim=True) / ws
    h = torch.einsum("nki,nkj->nij", ((a - ca) * w).expand_as(b), b - cb)
    u, _, vt = torch.linalg.svd(h)
    d = torch.sign(torch.det(vt.transpose(1, 2) @ u.transpose(1, 2)))
    d = torch.where(d == 0, torch.ones_like(d), d)
    e = torch.diag_embed(torch.stack((torch.ones_like(d), torch.ones_like(d), d), -1))
    return vt.transpose(1, 2) @ e @ u.transpose(1, 2)


def _rmin(u: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Smallest rotation taking direction u onto d."""
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    ax = torch.cross(u, d, dim=-1)
    s = ax.norm(dim=-1, keepdim=True)
    c = (u * d).sum(-1, keepdim=True)
    return expm(ax / s.clamp_min(1e-12) * torch.atan2(s, c))


class Fitter:
    """Batched pose fit for one side and one source definition. Frames of several sequences can
    be mixed: zero-pose joints z and scales s are per frame."""

    def __init__(self, model: HandModel, definition: Definition | None = None, side: int | None = None,
                 w_prior: float = 0.5, lam: float = 1e-3) -> None:  # fmt: skip
        self.m = model
        self.dt = model.dtype
        side = side if side is not None else (0 if model.side == "left" else 1)
        definition = definition or Definition()
        self.offsets, self.sigma = definition.tensors(side, self.dt)
        self.w_prior = w_prior
        self.lam0 = lam
        ch = torch.tensor(CHAIN)  # [5, 4]
        self.ch = ch
        kpj = torch.tensor(KP)
        self.kpj = kpj
        fk = torch.tensor(FINGER_KP)  # [5, 4] indices into 21
        self.fk_idx = fk
        # mask[f, m, s]: joint ch[f, s] is an ancestor of (or is) the joint of keypoint fk[f, m]
        mask = torch.zeros(5, 4, 4, dtype=self.dt)
        for f in range(5):
            for m_ in range(4):
                j = KP[FINGER_KP[f][m_]]
                anc = set()
                while True:
                    anc.add(j)
                    if model.parents[j] == j:
                        break
                    j = model.parents[j]
                for s_ in range(4):
                    if CHAIN_REAL[f][s_] and CHAIN[f][s_] in anc:
                        mask[f, m_, s_] = 1
        self.mask = mask
        # the keypoint each chain joint aims its bone at (thumb: the next one; fingers: own MCP...)
        self.swing_kp = torch.tensor([[FINGER_KP[0][min(k + 1, 3)] for k in range(4)]]
                                     + [list(FINGER_KP[f]) for f in range(1, 5)])  # fmt: skip
        self.real = torch.tensor(CHAIN_REAL, dtype=self.dt)  # [5, 4]
        mu = model.mu[ch]  # [5, 4, 3]
        self.mu = mu
        self.sp = model.sqrt_prec[ch] * self.real[..., None, None]  # [5, 4, 3, 3]

    # markers: keypoint k = P_j(k) + G_j(k) (s o_k)
    def markers(self, g: torch.Tensor, p: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return p[:, self.kpj] + (g[:, self.kpj] @ (self.offsets * s[:, None, None])[..., None])[..., 0]

    def init(self, x: torch.Tensor, w: torch.Tensor, z: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Analytic start: palm Kabsch, then a swing pass from the prior's mean pose."""
        n = x.shape[0]
        local = torch.eye(3, dtype=self.dt).repeat(n, 25, 1, 1)
        act = [j for j in range(1, 25) if j not in (4, 9, 14, 19, 24)]
        local[:, act] = expm(self.m.mu[act]).expand(n, -1, 3, 3)
        valid = w > 0
        # markers of the mean pose with the wrist at the identity
        g, p = self.m.fk(local, z[:, 0], z)
        rest = self.markers(g, p, s)
        pw = torch.full((21,), 0.05, dtype=self.dt)
        pw[list(PALM)] = 1.0
        kw = valid.to(self.dt) * pw
        g0 = _kabsch(rest, torch.where(valid[..., None], x, torch.zeros_like(x)), kw + 1e-9)
        ws = kw.sum(1, keepdim=True).clamp_min(1e-9)
        cx = (torch.where(valid[..., None], x, torch.zeros_like(x)) * kw[..., None]).sum(1) / ws
        cr = (rest * kw[..., None]).sum(1) / ws
        root = cx - (g0 @ (cr - z[:, 0])[..., None])[..., 0]
        local[:, 0] = g0
        # swing: each level of the five fingers at once, the bone toward its child's keypoint
        for s_ in range(4):
            g, p = self.m.fk(local, root, z)
            real = self.real[:, s_] > 0
            jl = self.ch[:, s_][real]
            kchild = self.swing_kp[:, s_][real]
            child = self.kpj[kchild]
            # target joint position: keypoint minus its offset (current orientation)
            tgt = x[:, kchild] - (g[:, child] @ (self.offsets[kchild] * s[:, None, None])[..., None])[..., 0]
            u = (g[:, jl] @ (z[:, child] - z[:, jl])[..., None])[..., 0]
            d = tgt - p[:, jl]
            ok = valid[:, kchild][..., None, None] & (d.norm(dim=-1) > 1e-4)[..., None, None]
            gn = torch.where(ok, _rmin(u, d) @ g[:, jl], g[:, jl])
            pa = [self.m.parents[int(j)] for j in jl]
            local[:, jl] = g[:, pa].transpose(-1, -2) @ gn
        return local, root

    def _residual(self, local, root, x, wt, z, s):  # noqa: ANN001, ANN202
        g, p = self.m.fk(local, root, z)
        mk = self.markers(g, p, s)
        r = (mk - x) * wt[..., None]
        theta = logm(local[:, self.ch])  # [N, 5, 4, 3]
        e = torch.einsum("fsab,nfsb->nfsa", self.sp, theta - self.mu) * self.w_prior
        cost = (r**2).sum((1, 2)) + (e**2).sum((1, 2, 3))
        return g, p, mk, r, theta, e, cost

    def lm(self, x: torch.Tensor, w: torch.Tensor, z: torch.Tensor, s: torch.Tensor, local: torch.Tensor,
           root: torch.Tensor, iters: int = 2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
        """`iters` damped Gauss-Newton steps; returns locals, root and whether the last step was taken.

        Unknowns per frame: a world-frame rotation increment ω_j of each rotating joint (the subtree
        turns about P_j: d marker / d ω_j = −[marker − P_j]×) and the wrist translation. Rows of
        finger f depend on its 4 joints and the wrist only: per finger an 18-column block (12 own,
        6 wrist), solved by the Schur complement on the wrist."""
        n = x.shape[0]
        dt = self.dt
        wt = w / (self.sigma * s[:, None])  # sigma scales with the hand
        x = torch.where(w[..., None] > 0, x, torch.zeros_like(x))
        lam = torch.full((n,), self.lam0, dtype=dt)
        state = self._residual(local, root, x, wt, z, s)
        took = torch.ones(n, dtype=torch.bool)
        eye3 = torch.eye(3, dtype=dt)
        pad = (1 - self.real).repeat_interleave(3, -1)  # [5, 12] the thumb's padded slot
        mask = self.mask[None, :, :, :, None]  # [1, 5, 4m, 4s, 1]
        for _ in range(iters):
            g, p, mk, r, theta, e, cost = state
            wf = wt[:, self.fk_idx]  # [N, 5, 4m]
            mf = mk[:, self.fk_idx]  # [N, 5, 4m, 3]
            # levers to the finger joints (masked) and to the wrist, each row block [3, 18]
            lever = (mf[:, :, :, None] - p[:, self.ch][:, :, None]) * mask  # [N, 5, 4m, 4s, 3]
            lever0 = mf - p[:, None, None, 0]  # [N, 5, 4m, 3]
            cols = torch.cat([-hat(lever), -hat(lever0)[:, :, :, None], eye3.expand(n, 5, 4, 1, 3, 3)], 3)
            jac = (cols * wf[..., None, None, None]).permute(0, 1, 2, 4, 3, 5).reshape(n * 5, 12, 18)
            rf = r[:, self.fk_idx].reshape(n * 5, 12, 1)
            jt = jac.transpose(1, 2)
            hblk = _mm(jt, jac).reshape(n, 5, 18, 18)
            gblk = _mm(jt, rf).reshape(n, 5, 18)
            hff, hfw, hww = hblk[..., :12, :12], hblk[..., :12, 12:], hblk[..., 12:, 12:].sum(1)
            gf, gw = gblk[..., :12], gblk[..., 12:].sum(1)
            # the wrist keypoint: J = w [-[m0 - P0]x, I]
            l0 = mk[:, 0] - p[:, 0]
            j0 = torch.cat([-hat(l0), eye3.expand(n, 3, 3)], -1) * wt[:, :1, None]  # [N, 3, 6]
            hww = hww + j0.transpose(1, 2) @ j0
            gw = gw + (j0.transpose(1, 2) @ r[:, 0, :, None])[..., 0]
            # prior e = w P (θ - μ): de/dω = w P Jr⁻¹(θ) G_jᵀ
            je = (self.w_prior * self.sp).expand(n, 5, 4, 3, 3) @ jr_inv(theta) @ g[:, self.ch].transpose(-1, -2)
            hp = je.transpose(-1, -2) @ je  # [N, 5, 4, 3, 3]
            gp = (je.transpose(-1, -2) @ e[..., None])[..., 0].reshape(n, 5, 12)
            hff = hff + torch.diag_embed(hp.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 5, 3).reshape(n, 5, 12, 12)
            gf = gf + gp
            hff = hff + lam[:, None, None, None] * torch.diag_embed(hff.diagonal(dim1=-2, dim2=-1)) + torch.diag_embed(pad + 1e-9)
            hww = hww + lam[:, None, None] * torch.diag_embed(hww.diagonal(dim1=-2, dim2=-1)) + torch.eye(6, dtype=dt) * 1e-9
            lf, info_f = torch.linalg.cholesky_ex(hff)
            sol = _chol_solve(lf, torch.cat([hfw, gf[..., None]], -1))  # [N, 5, 12, 7]
            schur = hww - _mm(hfw.transpose(-1, -2), sol[..., :6]).sum(1)
            rhs = gw[..., None] - (hfw.transpose(-1, -2) @ sol[..., 6:]).sum(1)
            ls, info_s = torch.linalg.cholesky_ex(schur)
            dw = -_chol_solve(ls, rhs)  # [N, 6, 1]
            df = -(sol[..., 6:] + sol[..., :6] @ dw[:, None])  # [N, 5, 12, 1]
            good = (info_s == 0) & (info_f == 0).all(1) & torch.isfinite(dw).all(1)[:, 0]
            dw = torch.where(good[:, None], dw[..., 0], torch.zeros_like(dw[..., 0]))
            df = torch.where(good[:, None, None, None], df.reshape(n, 5, 4, 3), torch.zeros_like(df.reshape(n, 5, 4, 3)))
            new_local = local.clone()
            new_local[:, 0] = expm(dw[:, :3]) @ local[:, 0]
            real = self.real > 0
            flat_j = self.ch[real]
            delta = (g[:, flat_j].transpose(-1, -2) @ df[:, real][..., None])[..., 0]  # world -> local
            new_local[:, flat_j] = local[:, flat_j] @ expm(delta)
            new_root = root + dw[:, 3:]
            cand = self._residual(new_local, new_root, x, wt, z, s)
            better = cand[-1] <= cost
            took = better
            local = torch.where(better[:, None, None, None], new_local, local)
            root = torch.where(better[:, None], new_root, root)
            state = tuple(torch.where(better.reshape(-1, *([1] * (a_.dim() - 1))), b_, a_) for a_, b_ in zip(state, cand, strict=True))
            lam = torch.where(better, lam / 3, lam * 10).clamp(1e-6, 1e4)
        return local, root, took


def _mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched a @ b for small matrices, split along the contraction so that each product stays
    under m·n·k < 400 (torch's CPU bmm then vectorises over the batch instead of looping)."""
    m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
    if m * n * k < 400:
        return a @ b
    step = max(1, 399 // (m * n))
    out = a[..., :, :step] @ b[..., :step, :]
    for i in range(step, k, step):
        out = out + a[..., :, i : i + step] @ b[..., i : i + step, :]
    return out


def _chol_solve(lower: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve (L Lᵀ) x = b for batches of small systems by substitution (vectorised over the batch;
    torch's batched triangular solves loop per matrix on CPU)."""
    k = lower.shape[-1]
    diag = lower.diagonal(dim1=-2, dim2=-1)[..., None]  # [..., k, 1]
    y = []
    for i in range(k):
        acc = b[..., i, :]
        if i:
            acc = acc - (lower[..., i, :i, None] * torch.stack(y, -2)).sum(-2)
        y.append(acc / diag[..., i, :])
    xs: list = [None] * k
    for i in reversed(range(k)):
        acc = y[i]
        if i < k - 1:
            acc = acc - (lower[..., i + 1 :, i, None] * torch.stack(xs[i + 1 :], -2)).sum(-2)
        xs[i] = acc / diag[..., i, :]
    return torch.stack(xs, -2)


def fit_pose(fitter: Fitter, x: torch.Tensor, w: torch.Tensor, z: torch.Tensor, s: torch.Tensor,
             iters: int = 2) -> dict[str, torch.Tensor]:  # fmt: skip
    """Pose of N frames (keypoints x [N, 21, 3], weights w [N, 21] in [0, 1], zero-pose joints z
    [N, 25, 3], scales s [N]): G-space locals, wrist position, fitted markers, LM status."""
    local, root = fitter.init(x, w, z, s)
    took = torch.ones(x.shape[0], dtype=torch.bool)
    if iters:
        local, root, took = fitter.lm(x, w, z, s, local, root, iters)
    g, p = fitter.m.fk(local, root, z)
    return {"local": local, "root": root, "markers": fitter.markers(g, p, s), "took": took}
