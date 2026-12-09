"""Camera lenses of egocentric rigs: project, unproject, map to the delivered raster, fit the spec form.

OpenCV camera axes (x right, y down, z forward), pixel centres at integer coordinates. Models:

- `pinhole`: `p = f · ρ(s) · (x, y)/r + c`, `s = r/z`, `ρ = s(1 + k1 s² + k2 s⁴ + k3 s⁶)` (OpenCV radial,
  the spec's `k1 k2 k3 0`);
- `kb4`: the same with `s = θ = atan2(r, z)` and `ρ = θ(1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸)` (OpenCV
  fisheye, Kannala–Brandt, the spec's `fisheye`);
- `double_sphere`: `p = f · (x, y) / (α d2 + (1 − α)(ξ d1 + z)) + c`, `d1 = ‖x‖`,
  `d2 = ‖(x, y, ξ d1 + z)‖` (params `xi alpha`);
- `radtan`: OpenCV's full plumb-bob, radial and tangential (params `k1 k2 p1 p2 k3`, OpenCV order);
  a publisher form, fitted to the spec's `pinhole` (radial only).

Every model is affine in `f, c` per axis, so a crop, resize, letterbox, anamorphic squeeze or stereo
split of the delivered video changes `fx fy cx cy` only (`PixelMap`).

Ref: Usenko, Demmel & Cremers, "The Double Sphere Camera Model", 3DV 2018, Eq. 40-47.
Ref: Kannala & Brandt, TPAMI 2006.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

type Model = Literal["pinhole", "kb4", "double_sphere", "radtan"]

# Coefficients of each model after fx fy cx cy
PARAMS: dict[Model, int] = {"pinhole": 3, "kb4": 4, "double_sphere": 2, "radtan": 5}
NEWTON_STEPS = 20
MIN_DEPTH = 1e-9
# Pixel step of the grid a lens fit samples (delivered pixels)
FIT_STEP = 4.0
LM_STEPS = 60


@dataclass(frozen=True, slots=True)
class PixelMap:
    """Affine pixel map from a source raster to the delivered one: `u' = ax u + bx`, `v' = ay v + by`."""

    ax: float = 1.0
    bx: float = 0.0
    ay: float = 1.0
    by: float = 0.0

    @staticmethod
    def resize(width: float, height: float, new_width: float, new_height: float) -> PixelMap:
        """Resize (anisotropic: an anamorphic squeeze), pixel centres kept: `u' = (u + ½) s − ½`."""
        sx, sy = new_width / width, new_height / height
        return PixelMap(sx, 0.5 * sx - 0.5, sy, 0.5 * sy - 0.5)

    @staticmethod
    def crop(left: float, top: float) -> PixelMap:
        """Crop whose top-left source pixel is `(left, top)` (a stereo half: `left = W/2`)."""
        return PixelMap(1.0, -left, 1.0, -top)

    @staticmethod
    def pad(left: float, top: float) -> PixelMap:
        """Letterbox: the source image placed at `(left, top)` of a larger canvas."""
        return PixelMap(1.0, left, 1.0, top)

    def then(self, other: PixelMap) -> PixelMap:
        """This map followed by `other`."""
        return PixelMap(
            other.ax * self.ax,
            other.ax * self.bx + other.bx,
            other.ay * self.ay,
            other.ay * self.by + other.by,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Lens:
    """Intrinsics `fx fy cx cy` (pixels), model coefficients, and the raster they refer to."""

    model: Model
    fx: float
    fy: float
    cx: float
    cy: float
    coeffs: tuple[float, ...]
    width: int
    height: int

    def __post_init__(self) -> None:
        assert len(self.coeffs) == PARAMS[self.model], (self.model, self.coeffs)

    @property
    def vector(self) -> np.ndarray:
        """`[fx fy cx cy *coeffs]`."""
        return np.array([self.fx, self.fy, self.cx, self.cy, *self.coeffs])

    def with_vector(self, vector: np.ndarray) -> Lens:
        """The same model and raster with `[fx fy cx cy *coeffs]`."""
        fx, fy, cx, cy, *coeffs = (float(v) for v in vector)
        return replace(self, fx=fx, fy=fy, cx=cx, cy=cy, coeffs=tuple(coeffs))

    def mapped(self, pixel_map: PixelMap, width: int, height: int) -> Lens:
        """The lens in a delivered raster `width × height` reached by `pixel_map`."""
        return replace(
            self,
            fx=self.fx * pixel_map.ax,
            fy=self.fy * pixel_map.ay,
            cx=self.cx * pixel_map.ax + pixel_map.bx,
            cy=self.cy * pixel_map.ay + pixel_map.by,
            width=width,
            height=height,
        )

    def spec(self) -> tuple[np.ndarray, np.ndarray]:
        """Spec columns: `intrinsics [fx fy cx cy]`, `distortion [k1 k2 k3 0|k4]` (pinhole/kb4 only)."""
        assert self.model in ("pinhole", "kb4"), self.model
        # an unknown lens (NaN focal) has unknown distortion, its unused 4th slot included
        distortion = np.full(4, np.nan) if not np.isfinite(self.fx) else np.zeros(4)
        distortion[: len(self.coeffs)] = self.coeffs
        return np.array([self.fx, self.fy, self.cx, self.cy]), distortion

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels [..., 2] of camera-frame points [..., 3] and where the model is valid [...]."""
        x, y, z = (points[..., i].astype(np.float64) for i in range(3))
        if self.model == "double_sphere":
            xi, alpha = self.coeffs
            d1 = np.sqrt(x * x + y * y + z * z)
            zeta = xi * d1 + z
            d2 = np.sqrt(x * x + y * y + zeta * zeta)
            denom = alpha * d2 + (1 - alpha) * zeta
            w1 = alpha / (1 - alpha) if alpha <= 0.5 else (1 - alpha) / alpha
            w2 = (w1 + xi) / np.sqrt(2 * w1 * xi + xi * xi + 1)
            valid = (z > -w2 * d1) & (denom > MIN_DEPTH)
            mx, my = x / np.where(valid, denom, 1.0), y / np.where(valid, denom, 1.0)
        elif self.model == "radtan":
            valid = z > MIN_DEPTH
            safe = np.where(valid, z, 1.0)
            mx, my = _radtan(x / safe, y / safe, self.coeffs)
        else:
            r = np.hypot(x, y)
            if self.model == "pinhole":
                valid = z > MIN_DEPTH
                s = r / np.where(valid, z, 1.0)
            else:
                valid = (r > 0) | (z > 0)
                s = np.arctan2(r, z)
            rho = s * _radial(s, self.coeffs)
            scale = np.where(
                r > MIN_DEPTH, rho / np.maximum(r, MIN_DEPTH), _near_axis(z, self.model)
            )
            mx, my = x * scale, y * scale
        uv = np.stack([self.fx * mx + self.cx, self.fy * my + self.cy], -1)
        return np.where(valid[..., None], uv, np.nan), valid

    def unproject(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unit rays [..., 3] of pixels [..., 2] and where the model is valid [...]."""
        mx = (uv[..., 0].astype(np.float64) - self.cx) / self.fx
        my = (uv[..., 1].astype(np.float64) - self.cy) / self.fy
        rho = np.hypot(mx, my)
        if self.model == "double_sphere":
            xi, alpha = self.coeffs
            r2 = rho * rho
            valid = np.ones_like(rho, bool) if alpha <= 0.5 else r2 <= 1 / (2 * alpha - 1)
            root = np.sqrt(np.clip(1 - (2 * alpha - 1) * r2, 0, None))
            mz = (1 - alpha * alpha * r2) / (alpha * root + 1 - alpha)
            k = (mz * xi + np.sqrt(np.clip(mz * mz + (1 - xi * xi) * r2, 0, None))) / (mz * mz + r2)
            rays = np.stack([k * mx, k * my, k * mz - xi], -1)
        elif self.model == "radtan":
            x, y = mx.copy(), my.copy()
            eps = 1e-7
            for _ in range(NEWTON_STEPS):
                dx, dy = _radtan(x, y, self.coeffs)
                ax, ay = _radtan(x + eps, y, self.coeffs)
                bx, by = _radtan(x, y + eps, self.coeffs)
                j00, j10, j01, j11 = (
                    (ax - dx) / eps,
                    (ay - dy) / eps,
                    (bx - dx) / eps,
                    (by - dy) / eps,
                )
                det = j00 * j11 - j01 * j10
                det = np.where(np.abs(det) > 1e-12, det, 1e-12)
                ex, ey = dx - mx, dy - my
                x, y = x - (j11 * ex - j01 * ey) / det, y - (j00 * ey - j10 * ex) / det
            dx, dy = _radtan(x, y, self.coeffs)
            # Converged, on the branch where the polynomial is still increasing (det > 0): past its
            # fold (outside the calibrated field) a pixel has no ray
            valid = (np.hypot(dx - mx, dy - my) < 1e-9) & (det > 0)
            rays = np.stack([x, y, np.ones_like(x)], -1)
        else:
            s, valid = _invert_radial(rho, self.coeffs)
            if self.model == "pinhole":
                rays = np.stack([mx, my, np.ones_like(mx)], -1)
                ratio = np.where(rho > MIN_DEPTH, s / np.maximum(rho, MIN_DEPTH), 1.0)
                rays[..., :2] *= ratio[..., None]
            else:
                ratio = np.where(rho > MIN_DEPTH, np.sin(s) / np.maximum(rho, MIN_DEPTH), 1.0)
                rays = np.stack([mx * ratio, my * ratio, np.cos(s)], -1)
                valid &= s < np.pi
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        return np.where(valid[..., None], rays, np.nan), valid

    def fov_deg(self) -> dict[str, float]:
        """Horizontal, vertical and diagonal field of view through the image edges (deg, NaN past the model)."""
        w, h = self.width - 1.0, self.height - 1.0
        pairs = {
            "h": ((0.0, self.cy), (w, self.cy)),
            "v": ((self.cx, 0.0), (self.cx, h)),
            "d": ((0.0, 0.0), (w, h)),
        }
        out = {}
        for name, (a, b) in pairs.items():
            rays, valid = self.unproject(np.array([a, b]))
            centre = np.array([0.0, 0.0, 1.0])
            angles = np.degrees(np.arccos(np.clip(rays @ centre, -1, 1)))
            out[name] = float(angles.sum()) if valid.all() else float("nan")
        return out


def _radtan(
    x: np.ndarray, y: np.ndarray, coeffs: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV plumb-bob distortion of normalised coordinates (`k1 k2 p1 p2 k3`)."""
    k1, k2, p1, p2, k3 = coeffs
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return (
        x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
        y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
    )


def _radial(s: np.ndarray, coeffs: tuple[float, ...]) -> np.ndarray:
    """`1 + k1 s² + k2 s⁴ + …`."""
    out = np.ones_like(s)
    power = np.ones_like(s)
    for k in coeffs:
        power = power * s * s
        out = out + k * power
    return out


def _near_axis(z: np.ndarray, model: Model) -> np.ndarray:
    """`ρ / r` on the optical axis: `1/z` (pinhole), `1/z` too for the angle model (θ ≈ r/z)."""
    del model
    return 1.0 / np.where(np.abs(z) > MIN_DEPTH, z, 1.0)


def _invert_radial(rho: np.ndarray, coeffs: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    """`s` with `s · d(s) = ρ` (Newton from `s = ρ`) and where it converged on a monotonic branch."""
    s = rho.copy()
    for _ in range(NEWTON_STEPS):
        value = s * _radial(s, coeffs) - rho
        slope = np.ones_like(s)
        power = np.ones_like(s)
        for i, k in enumerate(coeffs, start=1):
            power = power * s * s
            slope = slope + (2 * i + 1) * k * power
        s = s - value / np.where(np.abs(slope) > 1e-9, slope, 1e-9)
    slope = np.ones_like(s)
    power = np.ones_like(s)
    for i, k in enumerate(coeffs, start=1):
        power = power * s * s
        slope = slope + (2 * i + 1) * k * power
    valid = (np.abs(s * _radial(s, coeffs) - rho) < 1e-9) & (slope > 0) & (s >= 0)
    return s, valid


def _grid(lens: Lens, step: float) -> np.ndarray:
    """Pixel grid [N, 2] over the whole raster, edges included."""
    us = np.unique(np.append(np.arange(0.0, lens.width - 1, step), lens.width - 1.0))
    vs = np.unique(np.append(np.arange(0.0, lens.height - 1, step), lens.height - 1.0))
    u, v = np.meshgrid(us, vs)
    return np.stack([u.ravel(), v.ravel()], -1)


def fit(rich: Lens, model: Model, step: float = FIT_STEP) -> tuple[Lens, float]:
    """The `model` lens closest to `rich` over its raster, and the max residual (delivered pixels).

    Rays of a pixel grid through `rich` are projected by the candidate; Levenberg–Marquardt on
    `fx fy cx cy k…` minimises the pixel error. Pixels outside `rich`'s valid field are skipped;
    the residual is the max over all valid grid pixels.
    """
    pixels = _grid(rich, step)
    rays, valid = rich.unproject(pixels)
    pixels, rays = pixels[valid], rays[valid]
    if rich.model == model:
        return rich, 0.0
    start = Lens(
        model=model,
        fx=rich.fx,
        fy=rich.fy,
        cx=rich.cx,
        cy=rich.cy,
        coeffs=(0.0,) * PARAMS[model],
        width=rich.width,
        height=rich.height,
    )
    if rich.model == "double_sphere":
        # Near the axis double sphere is a pinhole of focal f / (1 + ξ)
        xi = rich.coeffs[0]
        start = replace(start, fx=rich.fx / (1 + xi), fy=rich.fy / (1 + xi))
    if model == "pinhole":
        # A pinhole cannot see past 90°: fit the rays in front of the camera only
        front = rays[:, 2] > 0.05
        pixels, rays = pixels[front], rays[front]

    def residual(vector: np.ndarray) -> np.ndarray:
        uv, ok = start.with_vector(vector).project(rays)
        out = uv - pixels
        return np.where(ok[:, None], out, 1e3).ravel()

    vector = _levenberg_marquardt(residual, start.vector)
    fitted = start.with_vector(vector)
    uv, ok = fitted.project(rays)
    error = np.linalg.norm(uv - pixels, axis=-1)
    return fitted, float(np.max(np.where(ok, error, np.inf)))


# Fits already made in this process, by the rich lens's exact bits (model, `fx fy cx cy *coeffs`,
# raster) and the target: per-episode calibrations repeat (human-1m 22310db8: ~18x per meta file)
_FIT_CACHE: dict[tuple, tuple[Lens, float]] = {}
FIT_CACHE_SIZE = 65536


def fit_cached(rich: Lens, model: Model, step: float = FIT_STEP) -> tuple[Lens, float]:
    """`fit`, memoised per process on the exact parameter bits (the same result, bit for bit)."""
    key = (rich.model, rich.vector.tobytes(), rich.width, rich.height, model, float(step))
    hit = _FIT_CACHE.get(key)
    if hit is None:
        if len(_FIT_CACHE) >= FIT_CACHE_SIZE:
            _FIT_CACHE.clear()
        hit = _FIT_CACHE[key] = fit(rich, model, step)
    return hit


def _levenberg_marquardt(residual: object, x: np.ndarray, steps: int = LM_STEPS) -> np.ndarray:
    """Minimise `‖residual(x)‖²` (forward-difference Jacobian, adaptive damping)."""
    assert callable(residual)
    x = x.astype(np.float64).copy()
    r = residual(x)
    energy = float(r @ r)
    damping = 1e-3
    for _ in range(steps):
        eps = 1e-6 * np.maximum(np.abs(x), 1e-3)
        jacobian = np.stack(
            [(residual(x + e) - r) / h for e, h in zip(np.diag(eps), eps, strict=True)], 1
        )
        normal = jacobian.T @ jacobian
        gradient = jacobian.T @ r
        while True:
            step = np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-12), -gradient)
            r_new = residual(x + step)
            e_new = float(r_new @ r_new)
            if e_new < energy:
                x, r, energy, damping = x + step, r_new, e_new, max(damping / 10, 1e-12)
                break
            damping *= 10
            if damping > 1e12:
                return x
        if np.max(np.abs(step)) < 1e-12:
            break
    return x
