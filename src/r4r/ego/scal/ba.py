"""Bundle adjustment with one lens shared over several clips, seeded from pycolmap reconstructions.

Each clip keeps its own poses and points (its own gauge); the lens (`r4r.ego.lens` model: pinhole radial,
kb4, double sphere) is shared. Robust (Cauchy, 1 px) least squares with a sparse finite-difference Jacobian.
`lens_covariance` eliminates the points (3×3 blocks) and the poses (Schur complement) to get the covariance
of the free lens parameters, so a clip whose geometry does not constrain the focal shows a wide one and a
clip that disagrees with the others is caught by its Mahalanobis distance (`consistent`)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from r4r.ego.lens import Lens


@dataclass
class Clip:
    rotvec: np.ndarray  # [I, 3] cam_from_world
    trans: np.ndarray  # [I, 3]
    points: np.ndarray  # [P, 3]
    obs_image: np.ndarray  # [M]
    obs_point: np.ndarray  # [M]
    obs_uv: np.ndarray  # [M, 2] (integer pixel centres)
    names: list | None = None  # image names, in pose order
    # Recorded cam_from_world rotations [I, 3, 3] (pose-aided mode): the per-image rotations are held at
    # these, up to one alignment rotation of the clip (`align`, cam_from_sfm = fixed · align)
    fixed_rot: np.ndarray | None = None
    align: np.ndarray | None = None  # [3] rotvec


def from_reconstruction(rec: object, min_track: int = 3) -> Clip:
    """Poses, points and observations of a pycolmap reconstruction (COLMAP +0.5 pixel origin removed)."""
    images = {iid: k for k, iid in enumerate(sorted(i for i, im in rec.images.items() if im.has_pose))}
    rot, trans = np.zeros((len(images), 3)), np.zeros((len(images), 3))
    for iid, k in images.items():
        pose = rec.images[iid].cam_from_world()
        rot[k] = Rotation.from_quat(pose.rotation.quat).as_rotvec()  # xyzw
        trans[k] = pose.translation
    pts, oi, op, uv = [], [], [], []
    for p in rec.points3D.values():
        els = [e for e in p.track.elements if e.image_id in images]
        if len(els) < min_track:
            continue
        j = len(pts)
        pts.append(p.xyz)
        for e in els:
            oi.append(images[e.image_id])
            op.append(j)
            uv.append(rec.images[e.image_id].points2D[e.point2D_idx].xy - 0.5)
    names = [rec.images[iid].name for iid in images]
    return Clip(rot, trans, np.array(pts), np.array(oi), np.array(op), np.array(uv), names)


def with_pose(clip: Clip, cam_from_world: np.ndarray) -> Clip:
    """Pose-aided clip: rotations held at the recorded `cam_from_world` [I, 3, 3] (in `clip.names` order),
    the SfM world aligned to the recorded one by one rotation (chordal mean start)."""
    sfm_rot = Rotation.from_rotvec(clip.rotvec).as_matrix()
    # cam_from_sfm_i = fixed_i @ align  =>  align ≈ fixed_iᵀ @ sfm_i
    m = sum(f.T @ s for f, s in zip(cam_from_world, sfm_rot, strict=True))
    u, _, vt = np.linalg.svd(m)
    align = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    return replace(clip, fixed_rot=np.asarray(cam_from_world), align=Rotation.from_matrix(align).as_rotvec())


def _block(c: Clip) -> np.ndarray:
    """A clip's start parameters: [align, translations, points] (pose-aided) or [poses, points]."""
    if c.fixed_rot is not None:
        return np.concatenate([c.align, c.trans.ravel(), c.points.ravel()])
    return np.concatenate([np.hstack([c.rotvec, c.trans]).ravel(), c.points.ravel()])


def _npose(c: Clip) -> int:
    return 3 + 3 * len(c.trans) if c.fixed_rot is not None else 6 * len(c.trans)


@dataclass(frozen=True)
class Free:
    """Which lens parameters move: one focal or fx, fy; the centre; the first `coeffs` model coefficients."""

    square: bool = True
    centre: bool = False
    coeffs: int = 2
    focal: bool = True  # False: the focal is held (a profile)

    def size(self) -> int:
        return (0 if not self.focal else 1 if self.square else 2) + (2 if self.centre else 0) + self.coeffs

    def get(self, lens: Lens) -> np.ndarray:
        v = [] if not self.focal else [(lens.fx + lens.fy) / 2] if self.square else [lens.fx, lens.fy]
        if self.centre:
            v += [lens.cx, lens.cy]
        return np.array(v + list(lens.coeffs[: self.coeffs]), float)

    def put(self, lens: Lens, v: np.ndarray) -> Lens:
        k = 0
        if not self.focal:
            fx, fy = lens.fx, lens.fy
        elif self.square:
            fx = fy = v[0]
            k = 1
        else:
            fx, fy = v[0], v[1]
            k = 2
        cx, cy = lens.cx, lens.cy
        if self.centre:
            cx, cy = v[k], v[k + 1]
            k += 2
        coeffs = list(lens.coeffs)
        coeffs[: self.coeffs] = v[k : k + self.coeffs]
        return replace(lens, fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy), coeffs=tuple(float(c) for c in coeffs))


def _unpack(x: np.ndarray, clips: list[Clip], nl: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per clip: cam_from_world rotations [I, 3, 3], translations [I, 3], points [P, 3]."""
    out, k = [], nl
    for c in clips:
        ni, npt = len(c.trans), len(c.points)
        if c.fixed_rot is not None:
            align = Rotation.from_rotvec(x[k : k + 3]).as_matrix()
            rot = c.fixed_rot @ align
            tr = x[k + 3 : k + 3 + 3 * ni].reshape(ni, 3)
        else:
            poses = x[k : k + 6 * ni].reshape(ni, 6)
            rot = Rotation.from_rotvec(poses[:, :3]).as_matrix()
            tr = poses[:, 3:]
        k += _npose(c)
        pts = x[k : k + 3 * npt].reshape(npt, 3)
        k += 3 * npt
        out.append((rot, tr, pts))
    return out


def _residuals(x: np.ndarray, clips: list[Clip], base: Lens, free: Free) -> np.ndarray:
    nl = free.size()
    lens = free.put(base, x[:nl])
    res = []
    for c, (rot, tr, pts) in zip(clips, _unpack(x, clips, nl), strict=True):
        cam = np.einsum("mij,mj->mi", rot[c.obs_image], pts[c.obs_point]) + tr[c.obs_image]
        uv, ok = lens.project(cam)
        d = np.where(ok[:, None] & np.isfinite(uv), uv - c.obs_uv, 50.0)
        res.append(d.ravel())
    return np.concatenate(res)


def _sparsity(clips: list[Clip], nl: int) -> sp.csr_matrix:
    rows, cols = [], []
    r0, k = 0, nl
    for c in clips:
        m = len(c.obs_image)
        rr = r0 + np.arange(2 * m)
        obs = np.repeat(np.arange(m), 2)
        for j in range(nl):
            rows.append(rr)
            cols.append(np.full(2 * m, j))
        if c.fixed_rot is not None:
            for j in range(3):
                rows.append(rr)
                cols.append(np.full(2 * m, k + j))
            for j in range(3):
                rows.append(rr)
                cols.append(k + 3 + 3 * c.obs_image[obs] + j)
        else:
            for j in range(6):
                rows.append(rr)
                cols.append(k + 6 * c.obs_image[obs] + j)
        npose = _npose(c)
        for j in range(3):
            rows.append(rr)
            cols.append(k + npose + 3 * c.obs_point[obs] + j)
        r0 += 2 * m
        k += npose + 3 * len(c.points)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(r0, k))


def adjust(clips: list[Clip], start: Lens, free: Free, scale_px: float = 1.0, max_nfev: int = 60,
           fixed: bool = False) -> dict:  # fmt: skip
    """Joint BA of `clips` with one shared lens (`fixed`: lens held, only structure moves)."""
    nl = free.size()
    x0 = np.concatenate([free.get(start)] + [_block(c) for c in clips])
    pattern = _sparsity(clips, nl)
    if fixed:
        lens_x = x0[:nl]

        def fun(y: np.ndarray) -> np.ndarray:
            return _residuals(np.concatenate([lens_x, y]), clips, start, free)

        sol = least_squares(fun, x0[nl:], jac_sparsity=pattern[:, nl:], loss="cauchy", f_scale=scale_px,
                            max_nfev=max_nfev, x_scale="jac", method="trf", tr_solver="lsmr")  # fmt: skip
        x = np.concatenate([lens_x, sol.x])
    else:
        sol = least_squares(_residuals, x0, args=(clips, start, free), jac_sparsity=pattern, loss="cauchy",
                            f_scale=scale_px, max_nfev=max_nfev, x_scale="jac", method="trf", tr_solver="lsmr")  # fmt: skip
        x = sol.x
    lens = free.put(start, x[:nl])
    res = _residuals(x, clips, start, free).reshape(-1, 2)
    err = np.linalg.norm(res, axis=1)
    out_clips = []
    k = nl
    for c, (rot, tr, pts) in zip(clips, _unpack(x, clips, nl), strict=True):
        align = x[k : k + 3].copy() if c.fixed_rot is not None else c.align
        k += _npose(c) + 3 * len(c.points)
        out_clips.append(replace(c, rotvec=Rotation.from_matrix(rot).as_rotvec(), trans=tr.copy(), points=pts.copy(),
                                 align=align))  # fmt: skip
    return {"lens": lens, "clips": out_clips, "cost": float(sol.cost), "median_px": float(np.median(err)),
            "inliers": float((err < 3 * scale_px).mean()), "jac": None if fixed else sol.jac, "nl": nl,
            "m": len(err)}  # fmt: skip


def lens_covariance(result: dict, clips: list[Clip], scale_px: float = 1.0) -> np.ndarray:
    """Covariance of the free lens parameters (points and poses eliminated), scaled by the residual
    variance of the inliers."""
    jac = sp.csr_matrix(result["jac"])
    nl = result["nl"]
    h = (jac.T @ jac).tocsc()
    n = h.shape[0]
    # Point blocks: the last 3P columns of each clip; poses before them
    idx_pts, idx_rest, k = [], list(range(nl)), nl
    for c in clips:
        npose, npt = _npose(c), len(c.points)
        idx_rest += list(range(k, k + npose))
        idx_pts.append(np.arange(k + npose, k + npose + 3 * npt))
        k += npose + 3 * npt
    assert k == n
    pts = np.concatenate(idx_pts)
    hpp = h[pts][:, pts].tocsr()
    blocks = []
    for b in range(len(pts) // 3):
        blk = hpp[3 * b : 3 * b + 3, 3 * b : 3 * b + 3].toarray()
        blocks.append(np.linalg.pinv(blk + 1e-9 * np.eye(3)))
    inv = sp.block_diag(blocks, format="csr")
    rest = np.array(idx_rest)
    hrr = h[rest][:, rest].toarray()
    hrp = h[rest][:, pts]
    schur = hrr - (hrp @ inv @ hrp.T).toarray()
    cov = np.linalg.pinv(schur, rcond=1e-10)[:nl, :nl]
    return cov * (scale_px**2)


def clip_fit(clip: Clip, start: Lens, free: Free, scale_px: float = 1.0) -> dict:
    """One clip's own lens and its covariance."""
    r = adjust([clip], start, free, scale_px)
    r["cov"] = lens_covariance(r, r["clips"], scale_px)
    return r


def consistent(estimates: list[np.ndarray], covs: list[np.ndarray], chi2_max: float) -> tuple[np.ndarray, np.ndarray, list[bool]]:
    """Inverse-covariance combination, dropping the clip with the largest Mahalanobis distance while any
    exceeds `chi2_max`. Returns the combined vector, its covariance and the kept flags."""
    keep = [True] * len(estimates)
    while sum(keep) >= 2:
        infos = [np.linalg.pinv(c) for c in covs]
        info = sum(i for i, k in zip(infos, keep, strict=True) if k)
        cov = np.linalg.pinv(info)
        mean = cov @ sum(i @ e for i, e, k in zip(infos, estimates, keep, strict=True) if k)
        d2 = [float((e - mean) @ np.linalg.pinv(c + cov * 0) @ (e - mean)) if k else -1 for e, c, k in
              zip(estimates, covs, keep, strict=True)]  # fmt: skip
        worst = int(np.argmax(d2))
        if d2[worst] <= chi2_max:
            return mean, cov, keep
        keep[worst] = False
    k = keep.index(True)
    return estimates[k], covs[k], keep
