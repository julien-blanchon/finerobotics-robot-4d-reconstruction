"""Cross-hand placement for bimanual handheld records whose hands live in separate worlds.

Some bimanual UMI datasets track each hand in its own world frame (iUMI: one offline camera-pose
estimate per hand, "each side uses its own independent world frame"), and the relation between
the two worlds is not even constant over an episode: per 10 s window the best rigid transform
differs by 5-40° and 7-60 cm (`priors/onboarding/umi.md`, 'Cross-hand global placement'). The
second hand's world is placed in the first's per episode and over time from each wrist camera's
view of the other gripper:

1. **Frames:** both wrist cameras every `stride`-th timestep (never the first or last).
2. **Masks:** the distilled other-gripper segmenter (`r4r.crosshand.Segmenter`, CPU).
3. **Bearings:** per mask component outside the own gripper (drawn at its pose, dilated), the
   yellow jaw pixels (HSV) inside it: their centroid is a bearing in the observer's world; the
   matching point is `target`, a fixed point in the other hand's lens frame (the jaws' centre).
4. **Initialisation:** RANSAC over 3-point samples (depth from the yellow area) on the whole
   episode and on `starts` windows of `window` timesteps (the best ones by inlier timesteps).
5. **Curve:** `world0_from_world1(t)` piecewise linear over knots every `knot` timesteps (a
   rotation vector about the initial rotation and a translation per knot), fitted by robust
   Gauss-Newton (Huber `huber_deg`, observations beyond the `cuts` dropped, tightening) with a
   random-walk prior between knots (`walk_deg`, `walk_m` per knot step). Each initialisation is
   fitted; the curve with the most inlier timesteps (< `inlier_deg`) is kept.
6. **Flags:** `coverage` (share of timesteps within `gap` of an inlier), `inlier_share`,
   `split_px` (the other gripper's TCP drawn by curves fitted on the odd and the even observed
   timesteps, median distance at the observations, px at 512). Flagged when `split_px >
   flag_split_px`, `coverage < min_coverage`, `inlier_share < min_inlier_share` or fewer than
   `min_observations` inlier timesteps.

The second hand's camera, `ee` and base poses (and fingertips) are rewritten as
`world0_from_world1(t) @ pose`; the first hand's world is the episode frame.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from r4r.checks.scene import Scene, View
    from r4r.crosshand import Segmenter


@dataclass(frozen=True, slots=True)
class WorldConfig:
    """`worlds` of a `crosshand` entry (`placement: "worlds"`)."""

    # the point of the other gripper its yellow jaw pixels look at, in its lens frame (m)
    target: tuple[float, float, float] = (0.0, 0.044, 0.125)
    stride: int = 10
    knot: int = 30
    walk_deg: float = 4.0
    walk_m: float = 0.06
    huber_deg: float = 2.0
    cuts: tuple[float, ...] = (15.0, 10.0, 6.0)
    inlier_deg: float = 4.0
    ransac_iters: int = 1500
    starts: int = 3
    window: int = 300
    hsv_low: tuple[int, int, int] = (18, 90, 80)
    hsv_high: tuple[int, int, int] = (36, 255, 255)
    min_yellow: int = 6
    # "yellow": the yellow pixels inside a component (iUMI's jaws); "centroid": the component's
    # own centroid (grippers without a distinctive colour)
    observe: str = "yellow"
    jaw_area: float = 0.0030  # m², the visible jaw plates (depth of the RANSAC samples)
    jump: float = 1e9  # knot steps past this many sigmas of the walk are down-weighted (Huber)
    damped: bool = False  # step halving when the robust cost grows (False: plain Gauss-Newton)
    repair: int = 3  # rounds of re-initialising windows the curve leaves unexplained
    gap: int = 90
    flag_split_px: float = 20.0
    min_coverage: float = 0.5
    min_inlier_share: float = 0.5
    min_observations: int = 15
    max_unexplained: float = 0.5
    # Maximum physically plausible separation between the two hands' TCPs (m); None disables.
    max_hand_dist_m: float | None = None

    @classmethod
    def parse(cls, raw: dict[str, object]) -> WorldConfig:
        fields = dict(raw)
        for key in ("target", "cuts", "hsv_low", "hsv_high"):
            if key in fields:
                fields[key] = tuple(fields[key])  # type: ignore[arg-type]
        return cls(**fields)  # type: ignore[arg-type]


# Geometry -----------------------------------------------------------------------------------


def rotations(v: np.ndarray) -> np.ndarray:
    """[N, 3] rotation vectors -> [N, 3, 3]."""

    angle = np.linalg.norm(v, axis=1)
    k = v / np.maximum(angle, 1e-12)[:, None]
    cross = np.zeros((len(v), 3, 3))
    cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    cross[:, 1, 0], cross[:, 2, 0], cross[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3)[None] + s * cross + (1 - c) * cross @ cross


@dataclass(slots=True)
class Bearings:
    """Observations: observer hand (0 sees hand 1's gripper, 1 sees hand 0's), timestep, camera
    centre and unit bearing in the observer's world, yellow area (px), the observed point in
    the other hand's own world."""

    hand: np.ndarray
    t: np.ndarray
    centre: np.ndarray
    bearing: np.ndarray
    area: np.ndarray
    point: np.ndarray

    def __len__(self) -> int:
        return len(self.hand)

    def take(self, index: np.ndarray) -> Bearings:
        return Bearings(*(getattr(self, k)[index] for k in self.__slots__))  # type: ignore[attr-defined]

    @staticmethod
    def join(parts: list[Bearings]) -> Bearings:
        if not parts:
            z = np.zeros((0, 3))
            return Bearings(np.zeros(0, int), np.zeros(0, int), z, z, np.zeros(0), z)
        return Bearings(
            *(np.concatenate([getattr(p, k) for p in parts]) for k in Bearings.__slots__)
        )  # type: ignore[attr-defined]


def _vectors(o: Bearings, r: np.ndarray, x: np.ndarray) -> np.ndarray:
    """From each observer's camera to the observed point, in the observer's world, given
    world0_from_world1 (r [N, 3, 3], x [N, 3]) per observation."""

    forward = np.einsum("nij,nj->ni", r, o.point) + x - o.centre
    backward = np.einsum("nji,nj->ni", r, o.point - x) - o.centre
    return np.where((o.hand == 0)[:, None], forward, backward)


def residuals(o: Bearings, r: np.ndarray, x: np.ndarray) -> np.ndarray:
    """[N, 3] predicted minus observed unit bearing (≈ the angle in rad for small errors)."""

    v = _vectors(o, r, x)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9) - o.bearing


def angles(o: Bearings, r: np.ndarray, x: np.ndarray) -> np.ndarray:
    """[N] bearing errors in degrees."""

    v = _vectors(o, r, x)
    cos = (v * o.bearing).sum(1) / np.maximum(np.linalg.norm(v, axis=1), 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _kabsch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """r, x minimising |r a + x - b|."""

    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    r = vt.T @ d @ u.T
    return r, cb - r @ ca


def ransac(
    o: Bearings,
    focal: float,
    config: WorldConfig,
    iters: int,
    seed: int = 0,
    threshold: float = 3.0,
) -> tuple[int, tuple[np.ndarray, np.ndarray] | None]:
    """One rigid world0_from_world1 from 3-observation samples (each point at the depth its
    yellow area gives), scored by the distinct (camera, timestep) under `threshold` degrees."""

    if len(o) < 3 or len(set(o.t.tolist())) < 3:
        return 0, None
    depth = np.clip(np.sqrt(config.jaw_area * 0.6 * focal**2 / np.maximum(o.area, 1.0)), 0.15, 2.0)
    seen = o.centre + depth[:, None] * o.bearing
    first = np.where((o.hand == 0)[:, None], o.point, seen)  # in world1
    zero = np.where((o.hand == 0)[:, None], seen, o.point)  # in world0
    rng = np.random.default_rng(seed)
    key = o.hand * 1_000_000 + o.t
    best, count = None, 0
    n = len(o)
    for _ in range(iters):
        pick = rng.choice(n, 3, replace=False)
        if len(set(o.t[pick].tolist())) < 3:
            continue
        r, x = _kabsch(first[pick], zero[pick])
        e = angles(o, np.broadcast_to(r, (n, 3, 3)), np.broadcast_to(x, (n, 3)))
        c = len(np.unique(key[e < threshold]))
        if c > count:
            best, count = (r, x), c
    return count, best


class Curve:
    """world0_from_world1 over `length` timesteps from knots every `knot` timesteps: per knot a
    rotation vector (about `base`) and a translation, linear in between."""

    def __init__(self, length: int, knot: int, base: np.ndarray, translation: np.ndarray) -> None:
        self.length, self.knot, self.base = length, knot, base
        self.count = max(2, int(np.ceil((length - 1) / knot)) + 1)
        self.x = np.zeros((self.count, 6))
        self.x[:, 3:] = translation

    def copy(self) -> Curve:
        out = Curve(self.length, self.knot, self.base, np.zeros(3))
        out.x = self.x.copy()
        return out

    def weights(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = np.asarray(t, float) / self.knot
        k = np.clip(np.floor(u).astype(int), 0, self.count - 2)
        return k, np.clip(u - k, 0.0, 1.0)

    def at(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k, w = self.weights(t)
        x = (1 - w)[:, None] * self.x[k] + w[:, None] * self.x[k + 1]
        return rotations(x[:, :3]) @ self.base, x[:, 3:], x

    def matrices(self) -> np.ndarray:
        r, x, _ = self.at(np.arange(self.length))
        out = np.tile(np.eye(4), (self.length, 1, 1))
        out[:, :3, :3], out[:, :3, 3] = r, x
        return out


STEP = 1e-4


def _cost(curve: Curve, o: Bearings, config: WorldConfig, cut: float, walk: np.ndarray) -> float:
    """The robust cost `fit` lowers: Huber on the bearing errors under `cut`, the walk prior."""

    r, x, _ = curve.at(o.t)
    e = np.linalg.norm(np.degrees(residuals(o, r, x)), axis=1)
    h = config.huber_deg
    rho = np.where(e < h, e**2, 2 * h * e - h**2) * (e < cut) + (e >= cut) * (2 * h * cut - h**2)
    d = np.diff(curve.x, axis=0)
    return float(rho.sum() + np.einsum("ki,ij,kj->", d, walk, d))


def fit(curve: Curve, o: Bearings, config: WorldConfig, cut: float, iters: int = 20) -> np.ndarray:
    """Robust Gauss-Newton on the knots (module doc, 5); the observations' errors (deg) after."""

    size = curve.count * 6
    k, w = curve.weights(o.t)
    pairs = ((k, 1 - w), (k + 1, w))
    walk = np.diag(1 / np.r_[[np.radians(config.walk_deg)] * 3, [config.walk_m] * 3] ** 2)
    columns = np.arange(6)
    for _ in range(iters):
        r, x, xt = curve.at(o.t)
        res = np.degrees(residuals(o, r, x))
        jac = np.zeros((len(o), 3, 6))
        for j in range(6):
            moved = xt.copy()
            moved[:, j] += STEP
            jac[:, :, j] = (
                np.degrees(residuals(o, rotations(moved[:, :3]) @ curve.base, moved[:, 3:])) - res
            ) / STEP
        e = np.linalg.norm(res, axis=1)
        weight = np.where(e < config.huber_deg, 1.0, config.huber_deg / np.maximum(e, 1e-9))
        weight = weight * (e < cut)
        a = np.zeros((size, size))
        g = np.zeros(size)
        for ki, wi in pairs:
            ji = jac * wi[:, None, None]
            for kj, wj in pairs:
                block = np.einsum("n,nri,nrj->nij", weight, ji, jac * wj[:, None, None])
                rows = np.broadcast_to((ki[:, None] * 6 + columns)[:, :, None], block.shape)
                cols = np.broadcast_to((kj[:, None] * 6 + columns)[:, None, :], block.shape)
                np.add.at(a, (rows, cols), block)
            np.add.at(g, ki[:, None] * 6 + columns, np.einsum("n,nri,nr->ni", weight, ji, res))
        for q in range(curve.count - 1):
            i, j = q * 6, (q + 1) * 6
            d = curve.x[q + 1] - curve.x[q]
            size_d = float(np.sqrt(d @ walk @ d))  # a robust walk: a knot step past `jump` sigmas
            p = walk * (1.0 if size_d < config.jump else config.jump / size_d)  # can break
            a[i : i + 6, i : i + 6] += p
            a[j : j + 6, j : j + 6] += p
            a[i : i + 6, j : j + 6] -= p
            a[j : j + 6, i : i + 6] -= p
            g[i : i + 6] -= p @ d
            g[j : j + 6] += p @ d
        step = -np.linalg.solve(a + 1e-6 * np.eye(size), g)
        if config.damped:  # halve the step while the robust cost grows
            before = _cost(curve, o, config, cut, walk)
            start = curve.x.copy()
            for _ in range(6):
                curve.x = start + step.reshape(curve.count, 6)
                if _cost(curve, o, config, cut, walk) <= before:
                    break
                step = step / 2
            else:
                curve.x = start
                break
        else:
            curve.x = curve.x + step.reshape(curve.count, 6)  # type: ignore[bad-assignment]  # numpy reshape loses the 2-D shape
        if np.abs(step).max() < 1e-6:
            break
    r, x, _ = curve.at(o.t)
    return angles(o, r, x)


def _inlier_steps(o: Bearings, errors: np.ndarray, threshold: float) -> int:
    keep = errors < threshold
    return len(set(zip(o.hand[keep].tolist(), o.t[keep].tolist(), strict=True)))


def place(
    o: Bearings, length: int, focal: float, config: WorldConfig
) -> tuple[Curve | None, np.ndarray]:
    """The episode's curve (module doc, 4-5) and the observations' errors (deg); None without
    a RANSAC solution."""

    _, found = ransac(o, focal, config, config.ransac_iters)
    if found is None:
        return None, np.full(len(o), np.inf)
    starts = [found]
    if config.starts:
        windows = []
        half = config.window // 2
        for s in range(0, max(1, length - half), half):
            sel = np.flatnonzero((o.t >= s) & (o.t < s + config.window))
            if len(set(zip(o.hand[sel].tolist(), o.t[sel].tolist(), strict=True))) >= 6:
                n, w = ransac(o.take(sel), focal, config, config.ransac_iters // 4, seed=1)
                if w is not None:
                    windows.append((n, w))
        windows.sort(key=lambda item: -item[0])
        starts += [w for _, w in windows[: config.starts]]
    best: tuple[int, Curve, np.ndarray] | None = None
    for r, x in starts:
        curve = Curve(length, config.knot, r, x)
        errors = np.full(len(o), np.inf)
        for cut in config.cuts:
            errors = fit(curve, o, config, cut)
        score = _inlier_steps(o, errors, config.inlier_deg)
        if best is None or score > best[0]:
            best = (score, curve, errors)
    assert best is not None
    _, curve, errors = best
    for _ in range(config.repair):
        repaired = _repair(o, curve, errors, focal, config)
        if repaired is None:
            break
        curve, errors = repaired
    return curve, errors


def _repair(
    o: Bearings, curve: Curve, errors: np.ndarray, focal: float, config: WorldConfig
) -> tuple[Curve, np.ndarray] | None:
    """The window whose observed timesteps the curve explains worst (≥ 5 outlier timesteps,
    > 40 %), re-initialised by a RANSAC on its outliers and the whole curve refitted; kept when it
    explains more timesteps."""

    half = config.window // 2
    worst = None
    for s in range(0, max(1, curve.length - half), half):
        sel = (o.t >= s) & (o.t < s + config.window)
        steps = set(zip(o.hand[sel].tolist(), o.t[sel].tolist(), strict=True))
        bad = sel & (errors >= config.inlier_deg)
        good = _inlier_steps(o.take(np.flatnonzero(sel)), errors[sel], config.inlier_deg)
        n_bad = len(steps) - good
        if n_bad >= 5 and n_bad > 0.4 * len(steps) and (worst is None or n_bad > worst[0]):
            worst = (n_bad, s, np.flatnonzero(bad))
    if worst is None:
        return None
    _, s, bad = worst
    n, found = ransac(o.take(bad), focal, config, config.ransac_iters // 4, seed=2)
    if found is None or n < 5:
        return None
    trial = curve.copy()
    r, x = found
    e_new = angles(
        o.take(bad), np.broadcast_to(r, (len(bad), 3, 3)), np.broadcast_to(x, (len(bad), 3))
    )
    span = o.t[bad][e_new < 3.0]
    k0, k1 = (
        int(span.min()) // curve.knot,
        min(curve.count - 1, int(np.ceil(span.max() / curve.knot))),
    )
    from_base = r @ curve.base.T
    import cv2

    trial.x[k0 : k1 + 1, :3] = cv2.Rodrigues(from_base)[0][:, 0]
    trial.x[k0 : k1 + 1, 3:] = x
    trial_errors = errors
    for cut in config.cuts:
        trial_errors = fit(trial, o, config, cut)
    if _inlier_steps(o, trial_errors, config.inlier_deg) > _inlier_steps(
        o, errors, config.inlier_deg
    ):
        return trial, trial_errors
    return None


# Observations -------------------------------------------------------------------------------


def lens_point(view: View, t: int, target: np.ndarray) -> np.ndarray:
    """`target` (lens frame) in the world of the view's hand at timestep t."""

    world_from_camera = np.linalg.inv(view.camera_from_world[t])
    return world_from_camera[:3, :3] @ target + world_from_camera[:3, 3]


def bearings(
    scene: Scene,
    camera: str,
    other_camera: str,
    hand: int,
    steps: list[int],
    frames: np.ndarray,
    probability: np.ndarray,
    own: np.ndarray,
    config: WorldConfig,
) -> Bearings:
    """One camera's bearings (module doc, 3). `frames` RGB [N, H, W, 3]; `probability` the
    other-gripper map per frame (any size); `own` the own gripper's region [H, W] (bool)."""

    import cv2

    view, other = scene.views[camera], scene.views[other_camera]
    h, w = frames.shape[1:3]
    target = np.asarray(config.target, float)
    kernel = np.ones((5, 5), np.uint8)
    rows: list[tuple[int, np.ndarray, np.ndarray, float, np.ndarray]] = []
    for t, image, p in zip(steps, frames, probability, strict=True):
        if not (view.calibrated(t) and other.calibrated(t)):
            continue
        mask = cv2.resize(p.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if count <= 1:
            continue
        yellow = (
            cv2.inRange(
                cv2.cvtColor(image, cv2.COLOR_RGB2HSV),
                np.array(config.hsv_low, np.uint8),
                np.array(config.hsv_high, np.uint8),
            )
            > 0
        )
        yellow &= ~own
        world_from_camera = np.linalg.inv(view.camera_from_world[t])
        point = lens_point(other, t, target)
        k, d = view.intrinsics[t], view.distortion[t]
        for j in range(1, count):
            area = stats[j, cv2.CC_STAT_AREA]
            if area < 20 or area > 0.15 * h * w:
                continue
            x0, y0, bw, bh = stats[j, :4]
            y0, y1, x0, x1 = (
                max(0, y0 - 3),
                min(h, y0 + bh + 3),
                max(0, x0 - 3),
                min(w, x0 + bw + 3),
            )
            component = labels[y0:y1, x0:x1] == j
            if (component & own[y0:y1, x0:x1]).sum() > 0.3 * area:  # the own gripper
                continue
            if config.observe == "centroid":
                ys, xs = np.nonzero(component & ~own[y0:y1, x0:x1])
            else:
                near = cv2.dilate(component.astype(np.uint8), kernel) > 0
                ys, xs = np.nonzero(near & yellow[y0:y1, x0:x1])
            if len(xs) < config.min_yellow:
                continue
            uv = np.array([[[xs.mean() + x0, ys.mean() + y0]]])
            flat = cv2.fisheye.undistortPoints(uv, k, d[:4]).reshape(2)
            ray = np.r_[flat, 1.0]
            ray /= np.linalg.norm(ray)
            if not np.isfinite(ray).all():
                continue
            rows.append(
                (
                    t,
                    world_from_camera[:3, 3],
                    world_from_camera[:3, :3] @ ray,
                    float(len(xs)),
                    point,
                )
            )
    if not rows:
        return Bearings.join([])
    return Bearings(
        np.full(len(rows), hand),
        np.array([r[0] for r in rows]),
        np.array([r[1] for r in rows]),
        np.array([r[2] for r in rows]),
        np.array([r[3] for r in rows]),
        np.array([r[4] for r in rows]),
    )


# Flags --------------------------------------------------------------------------------------


def _tcp_pixels(
    scene: Scene, o: Bearings, curve: Curve, cameras: tuple[str, str], tcp: dict[int, np.ndarray]
) -> np.ndarray:
    """The other gripper's TCP [N, 2] (px) drawn with `curve` at each observation."""

    from r4r.checks.render import project

    r, x, _ = curve.at(o.t)
    out = np.full((len(o), 2), np.nan)
    for i in range(len(o)):
        h, t = int(o.hand[i]), int(o.t[i])
        p = tcp[1 - h][t]
        world = r[i] @ p + x[i] if h == 0 else r[i].T @ (p - x[i])
        view = scene.views[cameras[h]]
        cam = view.camera_from_world[t]
        out[i] = project(view, t, (cam[:3, :3] @ world + cam[:3, 3])[None], 1.0)[0]
    return out


def split_px(
    scene: Scene,
    o: Bearings,
    curve: Curve,
    config: WorldConfig,
    cameras: tuple[str, str],
    tcp: dict[int, np.ndarray],
    keep: np.ndarray,
) -> float:
    """Median TCP displacement (px at 512) between curves refitted from `curve` on the odd and
    the even observed timesteps (inliers `keep` only)."""

    steps = np.unique(o.t[keep])
    if len(steps) < 6:
        return float("nan")
    odd = np.isin(o.t, steps[1::2])
    halves = []
    for side in (odd, ~odd):
        half = curve.copy()
        part = o.take(np.flatnonzero(keep & side))
        fit(half, part, config, config.cuts[-1])
        halves.append(_tcp_pixels(scene, o.take(np.flatnonzero(keep)), half, cameras, tcp))
    d = np.linalg.norm(halves[0] - halves[1], axis=1)
    width = scene.views[cameras[0]].size[0]
    return float(np.nanmedian(d) * 512 / width) if np.isfinite(d).any() else float("nan")


def _unexplained(o: Bearings, errors: np.ndarray, length: int, config: WorldConfig) -> float:
    """The largest share of observed timesteps the curve leaves unexplained in any window
    (windows with fewer than 5 such timesteps count 0)."""

    half = config.window // 2
    worst = 0.0
    for s in range(0, max(1, length - half), half):
        sel = (o.t >= s) & (o.t < s + config.window)
        steps = len(set(zip(o.hand[sel].tolist(), o.t[sel].tolist(), strict=True)))
        good = _inlier_steps(o.take(np.flatnonzero(sel)), errors[sel], config.inlier_deg)
        if steps - good >= 5:
            worst = max(worst, (steps - good) / steps)
    return worst


def coverage(o: Bearings, keep: np.ndarray, length: int, gap: int) -> float:
    steps = np.unique(o.t[keep])
    if not len(steps):
        return 0.0
    grid = np.arange(length)
    j = np.clip(np.searchsorted(steps, grid), 0, len(steps) - 1)
    near = np.minimum(np.abs(grid - steps[j]), np.abs(grid - steps[np.maximum(j - 1, 0)]))
    return float((near <= gap).mean())


def statistics(
    scene: Scene,
    o: Bearings,
    curve: Curve | None,
    errors: np.ndarray,
    config: WorldConfig,
    cameras: tuple[str, str],
    tcp: dict[int, np.ndarray],
) -> dict[str, object]:
    length = len(scene.frames)
    keep = errors < config.inlier_deg
    inliers = _inlier_steps(o, errors, config.inlier_deg)
    observed = len(set(zip(o.hand.tolist(), o.t.tolist(), strict=True)))
    share = inliers / max(observed, 1)
    cover = coverage(o, keep, length, config.gap)
    split = (
        split_px(scene, o, curve, config, cameras, tcp, keep) if curve is not None else float("nan")
    )
    unexplained = _unexplained(o, errors, length, config)
    max_hand_dist: float | None = None
    if curve is not None:
        mats = curve.matrices()
        t1_in_0 = np.einsum("tij,tj->ti", mats[:, :3, :3], tcp[1]) + mats[:, :3, 3]
        d = np.linalg.norm(tcp[0] - t1_in_0, axis=1)
        finite = np.isfinite(d)
        if finite.any():
            max_hand_dist = float(d[finite].max())
    dist_exceeded = (
        config.max_hand_dist_m is not None
        and max_hand_dist is not None
        and max_hand_dist > config.max_hand_dist_m
    )
    flagged = (
        curve is None
        or unexplained > config.max_unexplained
        or inliers < config.min_observations
        or not np.isfinite(split)
        or split > config.flag_split_px
        or cover < config.min_coverage
        or share < config.min_inlier_share
        or dist_exceeded
    )
    out: dict[str, object] = {
        "placement": "worlds",
        "observations": len(o),
        "by_camera": {c: int((o.hand == i).sum()) for i, c in enumerate(cameras)},
        "inlier_steps": inliers,
        "inlier_share": round(share, 3),
        "res_deg": round(float(np.median(errors[keep])), 2) if keep.any() else None,
        "coverage": round(cover, 3),
        "split_px": round(split, 2) if np.isfinite(split) else None,
        "unexplained": round(unexplained, 3),
        "max_hand_dist_m": None if max_hand_dist is None else round(max_hand_dist, 3),
        "hand_dist_exceeded": bool(dist_exceeded),
        "flagged": bool(flagged),
    }
    if curve is not None:
        steps = np.diff(curve.x, axis=0)
        out["max_step_deg"] = round(
            float(np.degrees(np.linalg.norm(steps[:, :3], axis=1)).max()), 2
        )
        out["max_step_cm"] = round(float(np.linalg.norm(steps[:, 3:], axis=1).max() * 100), 2)
    return out


# Shard --------------------------------------------------------------------------------------


def own_region(
    scene: Scene, camera: str, hand: str, t: int, shape: tuple[int, int], static: np.ndarray | None
) -> np.ndarray:
    """The own gripper's pixels: the stored static mask (dilated) and the drawn own gripper."""

    import cv2

    from r4r.crosshand import convex_parts, draw

    drawn = draw(scene, scene.views[camera], t, convex_parts(scene, hand, 12), 1.0, shape)
    own = cv2.dilate(drawn.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if static is not None:
        resized = cv2.resize(
            static.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
        )
        own |= cv2.dilate(resized, np.ones((11, 11), np.uint8)) > 0
    return own


def episode(
    scene: Scene,
    root: Path,
    segmenter: Segmenter,
    cameras: tuple[str, str],
    hands: tuple[str, str],
    config: WorldConfig,
    statics: dict[str, np.ndarray],
    clock: dict[str, float],
) -> tuple[np.ndarray | None, dict[str, object]]:
    """world0_from_world1 [T, 4, 4] for one episode (None when nothing was placed) and its
    statistics (module doc)."""

    from r4r.data.lerobot import keyframes

    length = len(scene.frames)
    parts = []
    for i, camera in enumerate(cameras):
        view = scene.views[camera]
        steps = [t for t in range(config.stride, length - 1, config.stride) if view.calibrated(t)]
        if not steps:
            continue
        began = time.perf_counter()
        frames = keyframes(root, scene.episode, [int(scene.frames[t]) for t in steps], [camera])[
            camera
        ]
        frames = frames.permute(0, 2, 3, 1).numpy()
        clock["decode"] = clock.get("decode", 0.0) + time.perf_counter() - began
        began = time.perf_counter()
        probability = segmenter(frames)
        clock["segment"] = clock.get("segment", 0.0) + time.perf_counter() - began
        began = time.perf_counter()
        own = own_region(scene, camera, hands[i], steps[0], frames.shape[1:3], statics.get(camera))
        parts.append(
            bearings(scene, camera, cameras[1 - i], i, steps, frames, probability, own, config)
        )
        clock["bearings"] = clock.get("bearings", 0.0) + time.perf_counter() - began
    o = Bearings.join(parts)
    began = time.perf_counter()
    focal = float(
        np.nanmedian([scene.views[cameras[0]].intrinsics[t][0, 0] for t in range(min(length, 10))])
    )
    curve, errors = (
        place(o, length, focal, config) if len(o) >= 3 else (None, np.full(len(o), np.inf))
    )
    names = list(scene.body_names)
    tcp = {i: scene.world_from_body[:, names.index(f"{h}_tcp"), :3, 3] for i, h in enumerate(hands)}
    stats = statistics(scene, o, curve, errors, config, cameras, tcp)
    clock["place"] = clock.get("place", 0.0) + time.perf_counter() - began
    return (None if curve is None else curve.matrices()), stats


def apply(part: object, matrices: np.ndarray, hand: str, camera: str) -> object:
    """The episode's rows with the second hand's camera, `ee` and base poses and fingertips moved
    by world0_from_world1 `matrices` [T, 4, 4]."""

    from r4r.checks.scene import _column
    from r4r.crosshand import _fixed, _poses, _rows

    columns: dict[str, np.ndarray] = {}
    for name in (
        f"observation.camera.{camera}.pose",
        f"observation.ee.{hand}.pose",
        f"observation.base.{hand}.pose",
    ):
        if name in part.column_names:  # type: ignore[attr-defined]
            columns[name] = _rows(matrices @ _poses(_column(part, name)))
    tips = f"observation.ee.{hand}.fingertips"
    if tips in part.column_names:  # type: ignore[attr-defined]
        flat = _column(part, tips)
        points = flat.reshape(len(flat), -1, 3)
        columns[tips] = (
            np.einsum("tij,tpj->tpi", matrices[:, :3, :3], points) + matrices[:, None, :3, 3]
        )
    for name, values in columns.items():
        index = part.column_names.index(name)  # type: ignore[attr-defined]
        part = part.set_column(index, name, _fixed(values, part.schema.field(name).type))  # type: ignore[attr-defined]
    return part
