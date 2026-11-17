"""Lens distortion (and focal) from straight lines in the scene, without clicks (`r4r lines`).

A straight 3D edge seen by any central camera lies on a plane through the camera centre: its
pixels' rays (`r4r.geometry.camera.rays`, through the lens) lie on a great circle. With the
wrong distortion they bend off it. Tables, shelves, doors, checked cloths and screens give
thousands of such edges over a camera's frames, which pin the lens where tracks cannot: a head
or static camera that never moves relative to the robot, a per-episode static camera.

1. **Chains.** Canny edges per frame; pixels with more than two edge neighbours (junctions)
   are removed, and each 8-connected run of at least `min_length` pixels is a chain, ordered
   along its principal axis.
2. **Straightness.** Per chain `i` with unit rays `r` (its `n` pixels), the scatter
   `M = Σ r rᵀ / n` has eigenvalues `λ0 ≤ λ1 ≤ λ2`: `λ0` is the mean squared distance to the best
   plane through the centre, `λ1` the spread along the edge. The residual
   `e_i = sqrt(λ0 / λ1) · s_i` (pixels, `s_i` the chain's pixel spread along its axis) does not
   shrink when a lens maps every ray closer to the axis, unlike `sqrt(λ0) · f`.
3. **Split.** A chain whose worst pixel lies more than `split_px` off its plane (under the
   current lens) is cut there (Douglas-Peucker style); pieces shorter than `min_length` go.
   Tolerances tighten over `rounds`, starting from the prior lens, so curved images of straight
   edges are kept long while the lens is still wrong.
4. **Fit.** L-BFGS on the free coefficients (and log focal), loss `Σ n_i log(1 + e_i² / δ²)`
   (Cauchy, δ = `delta_px`): curved real objects (mugs, cables) cost little.
5. **Uncertainty.** The robust loss's Hessian at the optimum, scaled by the residual variance
   per chain, gives a standard deviation per parameter; `r4r lines` also fits disjoint halves
   of the episodes, the agreement test used everywhere else.

Both lens models are supported (fisheye Kannala–Brandt, pinhole radial). The coefficients bend
an edge by tenths of a pixel on top of the equidistant model's own bending, so the fit needs
long edges (crossings cut chains short) and many of them. The focal is barely fixed by lines
once a coefficient is free: on synthetic edges (focal 200 px started 8 % off) it landed 5 %
off at 3.5 standard deviations, or 24 % off when the lens had a k2 the fit did not free. Hold
a recorded or fitted focal; fit k1, k2 (`coefficients`).

Ref: Devernay & Faugeras, "Straight lines have to be straight", MVA 2001; Bukhari & Dailey,
"Automatic radial distortion estimation from a single image", JMIV 2013 (here on the sphere).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch

from r4r.geometry import camera
from r4r.geometry.camera import COEFFICIENTS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from r4r.types import K1K2K3K4, UV, Mat3x3


@dataclass(frozen=True, slots=True, kw_only=True)
class PlumbConfig:
    """Edge chains, split tolerances (pixels, loosest first), robust scale and what is free."""

    canny: tuple[int, int] = (60, 150)
    min_length: int = 30
    split_px: tuple[float, ...] = (8.0, 4.0, 2.0, 1.5, 1.5)
    delta_px: float = 0.5
    # Fitted coefficients, k1 first (the rest stay at their prior value)
    coefficients: int = 2
    free_focal: bool = False
    # A free focal stays within this relative range (`exp(range · tanh z)`): at a much shorter
    # focal every ray runs to the lens's limit angle and all chains look alike
    focal_range: float = 0.3
    # Weak Gaussian prior on each fitted coefficient's departure from its start (std)
    coefficient_std: float = 0.5
    # Chains kept per round (the longest), bounding the cost
    max_chains: int = 6000
    iterations: int = 60
    # Pixels this far inside the image border only (vignetting, letterbox edges)
    border: int = 4


@dataclass(frozen=True, slots=True)
class PlumbFit:
    """The fitted lens: coefficients, focal (pixels, fx), their standard deviations (Hessian;
    0 for held ones), the median chain residual (pixels) before and after, and the chains used."""

    distortion: Tensor[[*K1K2K3K4]]
    focal: float
    distortion_std: Tensor[[*K1K2K3K4]]
    focal_std: float
    before_px: float
    after_px: float
    chains: int


def edge_chains(gray: np.ndarray, config: PlumbConfig) -> list[np.ndarray]:
    """Chains [n, 2] (x, y, float pixels) of one uint8 grey image, each ordered along its
    principal axis (step 1 of the module doc)."""

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = (cv2.Canny(blurred, *config.canny) > 0).astype(np.uint8)
    b = config.border
    edges[:b], edges[-b:], edges[:, :b], edges[:, -b:] = 0, 0, 0, 0
    neighbours = cv2.filter2D(edges, cv2.CV_16S, np.ones((3, 3), np.float32), borderType=0)
    edges[(neighbours > 3) & (edges > 0)] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= config.min_length)
    keep = keep[keep > 0]
    if len(keep) == 0:
        return []
    ys, xs = np.nonzero(np.isin(labels, keep))
    label = labels[ys, xs]
    order = np.argsort(label, kind="stable")
    xs, ys, label = xs[order], ys[order], label[order]
    starts = np.flatnonzero(np.r_[True, label[1:] != label[:-1]])
    ends = np.r_[starts[1:], len(label)]
    chains = []
    for a, z in zip(starts, ends, strict=True):
        points = np.stack([xs[a:z], ys[a:z]], 1).astype(np.float64)
        centred = points - points.mean(0)
        axis = np.linalg.svd(centred, full_matrices=False)[2][0]
        chains.append(points[np.argsort(centred @ axis)])
    return chains


def _scatter(rays: Tensor[[int, 3]], index: Tensor[[int]], count: int) -> Tensor[[int, 3, 3]]:
    """Per chain, the mean of `r rᵀ` over its rays (`index`: each ray's chain)."""

    outer = rays[:, :, None] * rays[:, None, :]
    total = rays.new_zeros(count, 3, 3).index_add_(0, index, outer)
    size = torch.bincount(index, minlength=count).to(rays)
    return total / size[:, None, None]


def chain_residuals(
    rays: Tensor[[int, 3]], index: Tensor[[int]], spread: Tensor[[int]], count: int
) -> Tensor[[int]]:
    """Per chain, the straightness residual `sqrt(λ0 / λ1) · s` in pixels (module doc)."""

    # A lens far off (an L-BFGS trial step) can fold rays into NaN: such chains cost the most
    broken = (~torch.isfinite(rays).all(-1)).to(rays)
    bad = rays.new_zeros(count).index_add_(0, index, broken) > 0
    scatter = _scatter(torch.nan_to_num(rays, 0.0, 0.0, 0.0), index, count)
    scatter = torch.where(bad[:, None, None], torch.eye(3, dtype=rays.dtype), scatter)
    values = torch.linalg.eigvalsh(scatter + 1e-12 * torch.eye(3, dtype=rays.dtype))
    return (values[:, 0].clamp_min(0) / values[:, 1].clamp_min(1e-18)).sqrt() * spread


def _split(
    chain: np.ndarray, rays: np.ndarray, focal: float, tolerance: float, min_length: int
) -> list[tuple[int, int]]:
    """Index ranges of `chain` whose pixels all lie within `tolerance` of one great circle."""

    out, stack = [], [(0, len(chain))]
    while stack:
        a, z = stack.pop()
        if z - a < min_length:
            continue
        r = rays[a:z]
        normal = np.linalg.eigh(r.T @ r)[1][:, 0]
        off = np.abs(r @ normal) * focal
        worst = int(off.argmax())
        if off[worst] <= tolerance:
            out.append((a, z))
            continue
        cut = a + min(max(worst, 1), z - a - 1)
        stack += [(a, cut), (cut + 1, z)] if worst > 0 else [(a + 1, z)]
    return out


@dataclass(frozen=True, slots=True)
class _Chains:
    pixels: Tensor[[int, *UV]]
    index: Tensor[[int]]
    spread: Tensor[[int]]
    weight: Tensor[[int]]
    count: int


def _pieces(
    chains: Sequence[np.ndarray],
    intrinsics: Tensor[[*Mat3x3]],
    distortion: Tensor[[*K1K2K3K4]],
    fisheye: bool,
    tolerance: float,
    config: PlumbConfig,
) -> _Chains:
    """The straight pieces of `chains` under the current lens, the longest `max_chains`."""

    flat = torch.from_numpy(np.concatenate(chains))
    rays = camera.rays(intrinsics, flat, distortion, torch.tensor(fisheye)).numpy()
    focal = float(intrinsics[0, 0])
    pieces, offset = [], 0
    for chain in chains:
        r = rays[offset : offset + len(chain)]
        pieces += [chain[a:z] for a, z in _split(chain, r, focal, tolerance, config.min_length)]
        offset += len(chain)
    pieces.sort(key=len, reverse=True)
    pieces = pieces[: config.max_chains]
    pixels = torch.from_numpy(np.concatenate(pieces)) if pieces else torch.zeros(0, 2)
    index = (
        torch.cat([torch.full((len(p),), i) for i, p in enumerate(pieces)])
        if pieces
        else (torch.zeros(0, dtype=torch.long))
    )
    spread = torch.tensor(
        [
            float(np.linalg.svd(p - p.mean(0), compute_uv=False)[0]) / math.sqrt(len(p))
            for p in pieces
        ],
        dtype=torch.float64,
    )
    weight = torch.tensor([float(len(p)) for p in pieces], dtype=torch.float64)
    return _Chains(pixels.double(), index, spread, weight, len(pieces))


def _residuals(
    chains: _Chains,
    intrinsics: Tensor[[*Mat3x3]],
    distortion: Tensor[[*K1K2K3K4]],
    fisheye: bool,
) -> Tensor[[int]]:
    rays = camera.rays(intrinsics, chains.pixels, distortion, torch.tensor(fisheye))
    return chain_residuals(rays, chains.index, chains.spread, chains.count)


def _deviations(
    chains: _Chains,
    intrinsics: Tensor[[*Mat3x3]],
    distortion: Tensor[[*K1K2K3K4]],
    fisheye: bool,
) -> Tensor[[int]]:
    """Each pixel's signed distance to its chain's plane, `(r · n) / sqrt(λ1) · s` (pixels)."""

    with torch.no_grad():
        rays = camera.rays(intrinsics, chains.pixels, distortion, torch.tensor(fisheye))
        values, vectors = torch.linalg.eigh(_scatter(rays, chains.index, chains.count))
        normal = vectors[:, :, 0][chains.index]
        scale = (chains.spread / values[:, 1].clamp_min(1e-18).sqrt())[chains.index]
        return (rays * normal).sum(-1) * scale


def fit_lens(
    chains: Sequence[np.ndarray],
    intrinsics: Tensor[[*Mat3x3]],
    distortion: Tensor[[*K1K2K3K4]],
    fisheye: bool,
    config: PlumbConfig = PlumbConfig(),
) -> PlumbFit:
    """The lens that straightens `chains` (pixels of the image `intrinsics` describes), from
    `distortion` (k1..k4; a pinhole's fourth stays 0) and the focal in `intrinsics`."""

    k0 = intrinsics.double()
    free = min(config.coefficients, COEFFICIENTS if fisheye else 3)
    values = distortion.double().clone()
    zoom = torch.zeros((), dtype=torch.float64)

    def lens(theta: Tensor[[int]]) -> tuple[Tensor[[*Mat3x3]], Tensor[[*K1K2K3K4]]]:
        k = k0.clone()
        scale = torch.ones((), dtype=k0.dtype)
        if config.free_focal:
            scale = torch.exp(config.focal_range * torch.tanh(theta[free]))
        k = torch.cat((k[:2, :2] * scale, k[:2, 2:]), 1)
        k = torch.cat((k, k0[2:]), 0)
        d = torch.cat((theta[:free], values[free:]))
        return k, d

    def objective(chains: _Chains, theta: Tensor[[int]]) -> Tensor[[]]:
        k, d = lens(theta)
        e = _residuals(chains, k, d, fisheye)
        data = (chains.weight * torch.log1p((e / config.delta_px) ** 2)).sum()
        prior = (((theta[:free] - values[:free]) / config.coefficient_std) ** 2).sum()
        return data / chains.weight.sum() + 1e-3 * prior

    theta = torch.cat((values[:free], zoom[None])).clone()
    pieces = None
    for tolerance in config.split_px:
        k, d = lens(theta)
        pieces = _pieces(chains, k.detach(), d.detach(), fisheye, tolerance, config)
        theta = theta.detach().requires_grad_(True)
        optimiser = torch.optim.LBFGS(
            [theta], max_iter=config.iterations, line_search_fn="strong_wolfe"
        )

        # This round's optimiser, pieces and parameters, bound explicitly (LBFGS calls the
        # closure only within this iteration's `step`)
        def closure(
            optimiser: torch.optim.LBFGS = optimiser,
            pieces: _Chains = pieces,
            theta: Tensor[[int]] = theta,
        ) -> Tensor[[]]:
            optimiser.zero_grad()
            loss = objective(pieces, theta)
            loss.backward()
            return loss

        optimiser.step(closure)
    theta = theta.detach()
    k, d = lens(theta)
    assert pieces is not None
    with torch.no_grad():
        residual = _residuals(pieces, k, d, fisheye)
        # The same (final) pieces under the starting lens
        before = float(_residuals(pieces, k0, values, fisheye).median())
    used = list(range(free)) + ([free] if config.free_focal else [])
    std = torch.zeros(free + 1, dtype=torch.float64)
    if used:
        # Gauss-Newton on the pixels' distances to their chain's plane (pixel units, as in
        # `chain_residuals`), Jacobian by central differences: cov = σ² (Jᵀ W J)⁻¹, `W` the IRLS
        # weight of each pixel's chain. It ignores the pixels' correlation along an edge: the
        # halves' agreement (`r4r lines`) is the honest spread
        def deviations(t: Tensor[[int]]) -> Tensor[[int]]:
            return _deviations(pieces, *lens(t), fisheye)

        step = 1e-6
        columns = []
        for u in used:
            delta = torch.zeros_like(theta)
            delta[u] = step
            columns.append((deviations(theta + delta) - deviations(theta - delta)) / (2 * step))
        jacobian = torch.stack(columns, 1)
        w = (1 / (1 + (residual / config.delta_px) ** 2))[pieces.index]
        now = deviations(theta)
        sigma2 = float((w * now**2).sum() / w.sum())
        try:
            cov = torch.linalg.inv(jacobian.T @ (w[:, None] * jacobian)) * sigma2
            std[used] = cov.diagonal().clamp_min(0).sqrt()
        except RuntimeError:
            std[used] = math.inf
    distortion_std = torch.zeros(COEFFICIENTS, dtype=torch.float64)
    distortion_std[:free] = std[:free]
    focal = float(k[0, 0])
    return PlumbFit(
        d.detach(),
        focal,
        distortion_std,
        focal * config.focal_range * float(1 - torch.tanh(theta[free]) ** 2) * float(std[free]),
        before,
        float(residual.median()),
        pieces.count,
    )


def undistorted_view(
    image: np.ndarray,
    intrinsics: Tensor[[*Mat3x3]],
    distortion: Tensor[[*K1K2K3K4]],
    fisheye: bool,
    fov_deg: float = 110.0,
) -> np.ndarray:
    """`image` as an ideal pinhole with the same centre and a `fov_deg` horizontal field would
    see it (a visual check: straight edges must look straight)."""

    height, width = image.shape[:2]
    focal = (width / 2) / math.tan(math.radians(fov_deg) / 2)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    local = np.stack(
        [(xs - (width - 1) / 2) / focal, (ys - (height - 1) / 2) / focal, np.ones_like(xs)], -1
    )
    pixels = camera.project(
        intrinsics.double(),
        torch.from_numpy(local.reshape(-1, 3)),
        distortion.double(),
        torch.tensor(fisheye),
    ).numpy()
    maps = pixels.reshape(height, width, 2).astype(np.float32)
    return cv2.remap(image, maps[..., 0], maps[..., 1], cv2.INTER_LINEAR)
