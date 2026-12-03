"""Pixel distance between two lenses of one raster, and COLMAP camera models as `Lens`."""

from __future__ import annotations

import numpy as np

from r4r.ego.lens import Lens

# COLMAP pixel centres are at +0.5 (corner origin); `Lens` puts them at integers
COLMAP_HALF = 0.5


def lens_error(truth: Lens, other: Lens, step: float = 4.0, inner: float = 1.0) -> dict[str, float]:
    """Where `other` puts the rays of `truth`'s pixels, in px at 512 wide: median, p95, max over the raster
    (pixels with a ray in both; `inner` < 1 keeps the pixels within that share of the half-diagonal)."""
    u = np.arange(0, truth.width - 1 + 1e-9, step)
    v = np.arange(0, truth.height - 1 + 1e-9, step)
    uv = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2)
    if inner < 1:
        half = np.hypot(truth.width, truth.height) / 2
        uv = uv[np.hypot(uv[:, 0] - truth.cx, uv[:, 1] - truth.cy) <= inner * half]
    rays, ok = truth.unproject(uv)
    back, ok2 = other.project(np.where(ok[:, None], rays, [0, 0, 1]))
    keep = ok & ok2 & np.isfinite(back).all(-1)
    d = np.linalg.norm(back[keep] - uv[keep], axis=-1) * 512.0 / truth.width
    if not d.size:
        return {"median": float("nan"), "p95": float("nan"), "max": float("nan"), "coverage": 0.0}
    return {"median": float(np.median(d)), "p95": float(np.percentile(d, 95)), "max": float(d.max()),
            "coverage": float(keep.mean())}  # fmt: skip


def focal_error(truth: Lens, other: Lens) -> float:
    """Relative error of the mean focal (other / truth − 1), in %; only meaningful within one model family."""
    return 100.0 * ((other.fx + other.fy) / (truth.fx + truth.fy) - 1.0)


def from_colmap(model: str, params: list[float], width: int, height: int) -> Lens:
    """A COLMAP camera as a `Lens` (integer pixel centres)."""
    p = [float(x) for x in params]
    h = COLMAP_HALF
    match model:
        case "SIMPLE_PINHOLE":
            return mk("pinhole", p[0], p[0], p[1] - h, p[2] - h, (0.0, 0.0, 0.0), width, height)
        case "PINHOLE":
            return mk("pinhole", p[0], p[1], p[2] - h, p[3] - h, (0.0, 0.0, 0.0), width, height)
        case "SIMPLE_RADIAL":
            return mk("pinhole", p[0], p[0], p[1] - h, p[2] - h, (p[3], 0.0, 0.0), width, height)
        case "RADIAL":
            return mk("pinhole", p[0], p[0], p[1] - h, p[2] - h, (p[3], p[4], 0.0), width, height)
        case "OPENCV":
            return mk("radtan", p[0], p[1], p[2] - h, p[3] - h, (p[4], p[5], p[6], p[7], 0.0), width, height)
        case "SIMPLE_RADIAL_FISHEYE":
            return mk("kb4", p[0], p[0], p[1] - h, p[2] - h, (p[3], 0.0, 0.0, 0.0), width, height)
        case "RADIAL_FISHEYE":
            return mk("kb4", p[0], p[0], p[1] - h, p[2] - h, (p[3], p[4], 0.0, 0.0), width, height)
        case "OPENCV_FISHEYE":
            return mk("kb4", p[0], p[1], p[2] - h, p[3] - h, (p[4], p[5], p[6], p[7]), width, height)
    raise ValueError(model)


def to_colmap(lens: Lens, model: str) -> list[float]:
    """Initial COLMAP params for `model` from a lens (focal and centre only; distortion zero)."""
    f, cx, cy = (lens.fx + lens.fy) / 2, lens.cx + COLMAP_HALF, lens.cy + COLMAP_HALF
    return {
        "SIMPLE_PINHOLE": [f, cx, cy], "PINHOLE": [lens.fx, lens.fy, cx, cy],
        "SIMPLE_RADIAL": [f, cx, cy, 0.0], "RADIAL": [f, cx, cy, 0.0, 0.0],
        "OPENCV": [lens.fx, lens.fy, cx, cy, 0.0, 0.0, 0.0, 0.0],
        "SIMPLE_RADIAL_FISHEYE": [f, cx, cy, 0.0], "RADIAL_FISHEYE": [f, cx, cy, 0.0, 0.0],
        "OPENCV_FISHEYE": [lens.fx, lens.fy, cx, cy, 0.0, 0.0, 0.0, 0.0],
    }[model]  # fmt: skip


def mk(model: str, fx: float, fy: float, cx: float, cy: float, coeffs: tuple, width: int, height: int) -> Lens:
    """`Lens` from positional values."""
    return Lens(model=model, fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy),
                coeffs=tuple(float(c) for c in coeffs), width=int(width), height=int(height))  # fmt: skip
