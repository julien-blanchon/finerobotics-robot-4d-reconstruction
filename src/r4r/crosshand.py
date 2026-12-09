"""Production step `crosshand`: the two hands of a bimanual handheld record placed relative to
each other, per episode and over time, from each wrist camera's view of the other gripper.

Bimanual UMI records track each device on its own (RealOmni 10K-H: two VIO tracks in one world).
Each hand's own camera, lens and fingers are right, but the relative pose of the two tracks drifts
within an episode (RealOmni: 2.7 cm median, p90 5.8 cm, growing over the episode; no constant,
per-session or per-episode correction removes it, `priors/onboarding/umi.md`, 'RealOmni
cross-hand diagnosis'). Every wrist camera sees the other gripper often, so the relative pose is
observed in the images many times per episode. Per episode:

1. **Frames:** every `stride`-th timestep (never the first or last) where the other gripper's
   surface is in the camera's view at its recorded pose (`visible` of its sampled surface points
   inside the frame at 6-80 cm).
2. **Masks:** a small segmenter (`Segmenter`, TorchScript, CPU) gives the other gripper's
   pixels. It was distilled once per dataset from SAM 3 instances matched to the drawn other
   gripper (`experiments/crosshand/`): no GPU per episode.
3. **Observation:** the other gripper's silhouette drawn at its recorded pose (its full meshes,
   `meshes`) is aligned to the mask: the IoU-best shift (`best_shift`), then rotation, scale and
   shift about its centroid (`similarity`), then a local shift around the fingertips
   (`local_shift`). The drawn fingertips moved by that alignment are the observation; frames
   whose aligned IoU is under `min_iou` are dropped.
4. **Correction:** the second hand's record (`hands[1]`) is moved by `theta = (dx, dy, dz, yaw)`:
   a world translation and a rotation about the world z through its camera (gravity is shared
   by the two tracks). At every observed timestep `theta` is a robust least-squares fit (Huber
   `huber` px, Gaussian prior `sigma`) over both cameras' fingertip observations within ±`half`
   timesteps, linearised per observation; between them it is interpolated linearly, beyond the
   first and last held. The first hand (the record's frame) is not moved.
5. **Flags (per episode):** `split_px`, the fingertip displacement between the corrections fitted
   on the odd and the even observations (median over the timesteps both cover, in px at 512):
   an observation set that disagrees with itself; `coverage`, the share of timesteps within
   `gap` timesteps of an observation from each camera; `res_px`, the median fingertip residual.
   An episode is flagged (`flagged`) when `split_px > flag_split_px`, `coverage < min_coverage`
   or fewer than `min_observations` observations. A flagged episode keeps its correction
   (`mode: "flag"`) or is written uncorrected (`mode: "skip"`), per the config.

The record of each episode (shard metadata, `crosshand`) holds the counts, `res_px`,
`split_px`, `coverage`, `flagged`, the largest correction and the seconds per part.

    python -m r4r.crosshand SHARD [--dataset NAME]   # one shard, in place (resumable)
"""

from __future__ import annotations

import functools
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pyarrow as pa

    from r4r.checks.scene import Scene, View
    from r4r.crossworld import WorldConfig

WIDTH = 512  # pixel figures (gates, residuals) are at this image width


@dataclass(frozen=True, slots=True)
class CrossConfig:
    """The `crosshand` entry of a dataset in `priors/production.json`."""

    # TorchScript segmenter (priors-relative): RGB [N, 3, H, W] in 0-1 -> logits [N, 1, H/2, W/2]
    model: str
    # Wrist cameras by hand: the first hand is the reference, the second is corrected
    hands: tuple[str, str] = ("robot0", "robot1")
    # Extra visual meshes for the other gripper's silhouette: body suffix -> STL path relative
    # to the dataset root (bodies whose visuals the description drops, e.g. a housing around
    # the wrist lens)
    meshes: tuple[tuple[str, str], ...] = ()
    stride: int = 16
    parts: int = 12  # convex pieces per mesh for the silhouettes (`convex_parts`)
    scale: float = 0.375  # alignment at this share of the video's size
    min_iou: float = 0.4
    half: int = 40  # timesteps each side pooled per solve
    sigma: tuple[float, float, float, float] = (0.04, 0.04, 0.04, 0.05)  # m, m, m, rad
    huber: float = 6.0
    # A first fit of one theta over the whole episode with this prior (m, m, m, rad); the windowed
    # fits are then pulled towards it instead of towards zero (None: no episode-level fit). With
    # a tight yaw in `sigma`, the yaw is one value per episode and only the translation varies
    episode_sigma: tuple[float, float, float, float] | None = None
    local: bool = True
    gap: int = 90  # timesteps from an observation that still count as covered
    flag_split_px: float = 16.0
    # Also flagged: more than this share of the observations off their correction by over
    # `outlier_px` at the fingertips (masks that disagree with the fit), or a correction moving the
    # hand more than `flag_max_cm` (None: not used)
    flag_outlier_share: float | None = None
    outlier_px: float = 15.0
    flag_max_cm: float | None = None
    min_coverage: float = 0.3
    min_observations: int = 20
    mode: str = "flag"  # flagged episodes: keep the correction ("flag") or write none ("skip")
    # "local": the windowed correction above (one tracking world); "worlds": each hand in its own
    # world, placed over time from bearings of the other gripper's jaws (`r4r.crossworld`)
    placement: str = "local"
    worlds: WorldConfig | None = None
    # Wrist camera per hand when the camera is not named as its hand ("worlds")
    cameras: tuple[str, ...] = ()
    # Static own-gripper masks per camera (PNG, priors-relative; "worlds")
    own_masks: tuple[tuple[str, str], ...] = ()
    note: str = ""

    @classmethod
    def parse(cls, raw: dict[str, object]) -> CrossConfig:
        fields = dict(raw)
        for key in ("meshes", "own_masks"):
            if key in fields:
                fields[key] = tuple(sorted(dict(fields[key]).items()))  # type: ignore[arg-type]
        if "worlds" in fields:
            from r4r.crossworld import WorldConfig

            fields["worlds"] = WorldConfig.parse(dict(fields["worlds"]))  # type: ignore[arg-type]
        for key in ("hands", "sigma", "episode_sigma", "cameras"):
            if key in fields:
                fields[key] = tuple(fields[key])  # type: ignore[arg-type]
        return cls(**fields)  # type: ignore[arg-type]


@dataclass(slots=True)
class Observation:
    """One camera's view of the other gripper at one timestep: the drawn fingertips `drawn`
    [2, 2] and where the mask puts them `seen` [2, 2] (video pixels), the fingertips'
    Jacobian `jacobian` [2, 2, 4] wrt `theta`, the aligned IoU."""

    camera: str
    t: int
    drawn: np.ndarray
    seen: np.ndarray
    jacobian: np.ndarray
    iou: float


@dataclass(slots=True)
class Solution:
    """`theta` [T, 4] per timestep, which timesteps are covered, and the episode's statistics."""

    theta: np.ndarray
    covered: np.ndarray
    stats: dict[str, object] = field(default_factory=dict)


# Alignment of a drawn silhouette to a mask --------------------------------------------------


def _correlate(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`out[s] = Σ_x a(x − s) b(x)` for every cyclic shift `s`."""

    return np.real(np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)))


def _shifted(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros_like(mask)
    ys, ye, xs, xe = max(0, dy), min(h, h + dy), max(0, dx), min(w, w + dx)
    out[ys:ye, xs:xe] = mask[ys - dy : ye - dy, xs - dx : xe - dx]
    return out


def best_shift(
    drawn: np.ndarray, mask: np.ndarray, valid: np.ndarray, reach: int
) -> tuple[int, int, float]:
    """The integer shift (dx, dy), |shift| ≤ `reach`, of the bool silhouette `drawn` that
    maximises its IoU with `mask` inside `valid`, and that IoU."""

    pad = ((0, reach + 2), (0, reach + 2))
    s, m, v = (np.pad(x.astype(np.float32), pad) for x in (drawn, mask & valid, valid))
    inter = _correlate(s, m)
    iou = inter / np.maximum(_correlate(s, v) + m.sum() - inter, 1e-6)
    h, w = iou.shape
    dys, dxs = np.mgrid[-reach : reach + 1, -reach : reach + 1]
    values = iou[dys % h, dxs % w]
    values[dxs**2 + dys**2 > reach**2] = -1.0
    j = np.unravel_index(int(np.argmax(values)), values.shape)
    return int(dxs[j]), int(dys[j]), float(values[j])


def similarity(
    drawn: np.ndarray, mask: np.ndarray, valid: np.ndarray, dx: int, dy: int
) -> tuple[np.ndarray, float]:
    """A 2×3 similarity (rotation and scale about the silhouette's centroid, then a shift)
    from the shift (dx, dy) that maximises the IoU of `drawn` with `mask` in `valid`: a coarse
    grid of rotations (±24°, 6° apart) and scales (0.88-1.12), then coordinate steps of 4, 2, 1."""

    import cv2

    h, w = drawn.shape
    target, inside, source = (
        (mask & valid).astype(np.uint8),
        valid.astype(np.uint8),
        drawn.astype(np.uint8),
    )
    ys, xs = np.nonzero(drawn)
    centre = (float(xs.mean()), float(ys.mean()))

    def affine(r: float, s: float, tx: float, ty: float) -> np.ndarray:
        a = cv2.getRotationMatrix2D(centre, float(np.degrees(r)), float(s))
        a[:, 2] += (tx, ty)
        return a

    def iou(a: np.ndarray) -> float:  # counts by OpenCV: the same integers, faster
        warped = cv2.bitwise_and(cv2.warpAffine(source, a, (w, h), flags=cv2.INTER_NEAREST), inside)
        both = cv2.countNonZero(cv2.bitwise_and(warped, target))
        return both / max(cv2.countNonZero(cv2.bitwise_or(warped, target)), 1)

    best = (iou(affine(0.0, 1.0, dx, dy)), 0.0, 1.0, float(dx), float(dy))
    for r in np.radians(np.arange(-24, 25, 6)):
        for s in (0.88, 1.0, 1.12):
            value = iou(affine(r, s, dx, dy))
            if value > best[0]:
                best = (value, r, s, float(dx), float(dy))
    for step in (4, 2, 1):
        improved = True
        while improved:
            improved = False
            _, r0, s0, x0, y0 = best
            for cand in (
                (r0 + np.radians(step / 2), s0, x0, y0),
                (r0 - np.radians(step / 2), s0, x0, y0),
                (r0, s0 * (1 + step / 100), x0, y0),
                (r0, s0 / (1 + step / 100), x0, y0),
                (r0, s0, x0 + step, y0),
                (r0, s0, x0 - step, y0),
                (r0, s0, x0, y0 + step),
                (r0, s0, x0, y0 - step),
            ):
                value = iou(affine(*cand))
                if value > best[0] + 1e-9:
                    best, improved = (value, *cand), True
    return affine(*best[1:]), best[0]


def local_shift(
    drawn: np.ndarray,
    mask: np.ndarray,
    valid: np.ndarray,
    a: np.ndarray,
    centre: np.ndarray,
    radius: float,
    reach: int,
) -> tuple[int, int, float]:
    """After the similarity `a`, the shift (±`reach`) of the warped silhouette that maximises
    its IoU with `mask` inside a disc of `radius` around `centre` (the aligned fingertips)."""

    import cv2

    h, w = drawn.shape
    warped = cv2.warpAffine(drawn.astype(np.uint8), a, (w, h), flags=cv2.INTER_NEAREST) > 0
    yy, xx = np.ogrid[:h, :w]
    disc = ((xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 < radius**2) & valid
    if disc.sum() < 20:
        return 0, 0, 0.0
    y0, y1 = max(0, int(centre[1] - radius - reach)), min(h, int(centre[1] + radius + reach) + 1)
    x0, x1 = max(0, int(centre[0] - radius - reach)), min(w, int(centre[0] + radius + reach) + 1)
    target, region = (mask & disc)[y0:y1, x0:x1], disc[y0:y1, x0:x1]
    best = (-1.0, 0, 0)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            moved = _shifted(warped, dx, dy)[y0:y1, x0:x1] & region
            value = (moved & target).sum() / max(int((moved | target).sum()), 1)
            if value > best[0]:
                best = (float(value), dx, dy)
    return best[1], best[2], best[0]


# Geometry -----------------------------------------------------------------------------------


def transform(theta: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """4×4: a rotation by `theta[3]` about the world z through `centre`, then the world
    translation `theta[:3]`."""

    c, s = np.cos(theta[3]), np.sin(theta[3])
    out = np.eye(4)
    out[:3, :3] = ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
    out[:3, 3] = centre - out[:3, :3] @ centre + theta[:3]
    return out


def _project(view: View, t: int, points: np.ndarray, camera_from_world: np.ndarray) -> np.ndarray:
    from r4r.checks.render import project

    local = points @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
    return project(view, t, local, 1.0)


def _tips_pixels(
    view: View, t: int, tips: np.ndarray, theta: np.ndarray, centre: np.ndarray, moved: bool
) -> np.ndarray:
    """The other hand's fingertips [2, 3] in the view at timestep `t` with the second hand
    moved by `theta`: the tips themselves (`moved`: they are the second hand's) or the camera."""

    g = transform(theta, centre)
    if moved:
        return _project(view, t, tips @ g[:3, :3].T + g[:3, 3], view.camera_from_world[t])
    world_from_camera = np.linalg.inv(view.camera_from_world[t])
    return _project(view, t, tips, np.linalg.inv(g @ world_from_camera))


STEP = np.array([0.005, 0.005, 0.005, 0.01])  # finite-difference steps of theta


def jacobian(
    view: View, t: int, tips: np.ndarray, centre: np.ndarray, moved: bool
) -> tuple[np.ndarray, np.ndarray]:
    """The fingertips' pixels [2, 2] and their Jacobian [2, 2, 4] wrt theta at 0."""

    base = _tips_pixels(view, t, tips, np.zeros(4), centre, moved)
    cols = [
        (_tips_pixels(view, t, tips, e, centre, moved) - base) / e[i]
        for i, e in enumerate(np.diag(STEP))
    ]
    return base, np.stack(cols, -1)


# The segmenter ------------------------------------------------------------------------------


class Segmenter:
    """The distilled other-gripper segmenter: a TorchScript module and its input size, CPU."""

    def __init__(self, path: Path, threads: int = 1) -> None:
        import torch

        torch.set_num_threads(threads)
        extra = {"size": ""}
        self.module = torch.jit.load(str(path), map_location="cpu", _extra_files=extra).eval()
        self.size = tuple(json.loads(extra["size"]))  # (width, height)

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        """Probability [N, h, w] float32 (half the input size) for uint8 RGB frames [N, H, W, 3]."""

        import torch
        import torch.nn.functional as F

        out = []
        with torch.inference_mode():
            for start in range(0, len(frames), 32):
                x = torch.from_numpy(frames[start : start + 32]).permute(0, 3, 1, 2).float() / 255
                x = F.interpolate(x, (self.size[1], self.size[0]), mode="area")
                out.append(torch.sigmoid(self.module(x.to(torch.float32)))[:, 0].numpy())
        return np.concatenate(out) if out else np.zeros((0, 1, 1), np.float32)


@functools.cache
def _segmenter(path: Path, threads: int) -> Segmenter:
    """The segmenter loaded once per process (every shard of a worker shares it)."""

    return Segmenter(path, threads)


# Per episode --------------------------------------------------------------------------------


def read_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices [3F, 3] and triangles [F, 3] of a binary STL."""

    data = path.read_bytes()
    count = int(np.frombuffer(data[80:84], np.uint32)[0])
    kind = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
    rows = np.frombuffer(data[84 : 84 + 50 * count], kind)
    return rows["corners"].reshape(-1, 3).astype(np.float64), np.arange(3 * count).reshape(-1, 3)


def _with_meshes(scene: Scene, root: Path, config: CrossConfig) -> Scene:
    """The scene with the config's extra meshes on each hand's body of that suffix."""

    from dataclasses import replace

    surfaces = list(scene.surfaces)
    for suffix, rel in config.meshes:
        vertices, faces = read_stl(root / rel)
        for hand in config.hands:
            name = f"{hand}_{suffix}"
            if name in scene.body_names:
                surfaces.append((scene.body_names.index(name), vertices, faces))
    return replace(scene, surfaces=surfaces)


def convex_parts(scene: Scene, hand: str, pieces: int) -> list[tuple[int, np.ndarray]]:
    """The hand's meshes as convex pieces (body, vertices [N, 3] in its frame): each mesh's
    vertices split into `pieces` spatial clusters (k-means, fixed seed; a thin mesh gets fewer),
    a silhouette being the union of the pieces' projected hulls (`draw`). Computed once per
    process for the same meshes (every episode of a dataset)."""

    digest = hashlib.blake2b(f"{hand}/{pieces}".encode(), digest_size=16)
    for body, vertices, _ in scene.surfaces:
        if scene.body_names[body].startswith(hand + "_"):
            digest.update(np.int64(body).tobytes())
            digest.update(np.ascontiguousarray(vertices, np.float64).tobytes())
    key = digest.hexdigest()
    if key not in _PARTS:
        _PARTS[key] = _convex_parts(scene, hand, pieces)
    return _PARTS[key]


_PARTS: dict[str, list[tuple[int, np.ndarray]]] = {}


def _convex_parts(scene: Scene, hand: str, pieces: int) -> list[tuple[int, np.ndarray]]:
    rng = np.random.default_rng(0)
    out = []
    for body, vertices, _ in scene.surfaces:
        if not scene.body_names[body].startswith(hand + "_"):
            continue
        points = np.unique(np.round(vertices, 4), axis=0)
        if len(points) > 4000:
            points = points[rng.choice(len(points), 4000, replace=False)]
        k = max(1, min(pieces, len(points) // 50))
        centres = points[rng.choice(len(points), k, replace=False)]
        for _ in range(10):
            label = np.argmin(((points[:, None] - centres[None]) ** 2).sum(-1), 1)
            centres = np.stack(
                [points[label == j].mean(0) if (label == j).any() else centres[j] for j in range(k)]
            )
        out.extend((body, points[label == j]) for j in range(k) if (label == j).sum() >= 4)
    return out


def draw(
    scene: Scene,
    view: View,
    t: int,
    parts: list[tuple[int, np.ndarray]],
    scale: float,
    shape: tuple[int, int],
) -> np.ndarray:
    """bool silhouette [h, w] at `scale`: the union of the parts' projected convex hulls (points
    within 2 cm of the camera plane or behind it left out)."""

    import cv2

    from r4r.checks.render import project

    mask = np.zeros(shape, np.uint8)
    camera = view.camera_from_world[t]
    for body, points in parts:
        pose = camera @ scene.world_from_body[t, body]
        local = points @ pose[:3, :3].T + pose[:3, 3]
        local = local[local[:, 2] > 0.02]
        if len(local) < 3:
            continue
        pixel = project(view, t, local, scale)
        pixel = pixel[np.isfinite(pixel).all(1) & (np.abs(pixel) < 4 * max(shape)).all(1)]
        if len(pixel) >= 3:
            cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pixel).astype(np.int32)), 1)
    return mask > 0


def _hand_points(scene: Scene, hand: str, per_body: int = 60) -> np.ndarray:
    """[N, 4] (body, x, y, z): a sample of the hand's surface vertices in their bodies' frames."""

    rng = np.random.default_rng(1)
    out = []
    for body, vertices, _ in scene.surfaces:
        if scene.body_names[body].startswith(hand + "_"):
            pick = rng.choice(len(vertices), min(len(vertices), per_body), replace=False)
            out.append(np.c_[np.full(len(pick), body), vertices[pick]])
    return np.concatenate(out)


def candidate_steps(scene: Scene, camera: str, other: str, stride: int) -> list[int]:
    """Timesteps (every `stride`-th, never the first or last) where ≥ 25 % of the other hand's
    sampled surface is inside the camera's frame, 6-80 cm in front of it."""

    from r4r.checks.render import project

    view = scene.views[camera]
    w, h = view.size
    points = _hand_points(scene, other)
    body, local = points[:, 0].astype(int), points[:, 1:]
    out = []
    for t in range(stride, len(scene.frames) - 1, stride):
        if not view.calibrated(t) or not np.isfinite(scene.world_from_body[t, body]).all():
            continue
        pose = scene.world_from_body[t, body]
        world = np.einsum("nij,nj->ni", pose[:, :3, :3], local) + pose[:, :3, 3]
        cam = view.camera_from_world[t]
        p = world @ cam[:3, :3].T + cam[:3, 3]
        uv = project(view, t, p, 1.0)
        inside = (p[:, 2] > 0.06) & (p[:, 2] < 0.8) & (uv[:, 0] > 0) & (uv[:, 0] < w)
        inside &= (uv[:, 1] > 0) & (uv[:, 1] < h)
        if inside.mean() >= 0.25:
            out.append(t)
    return out


def _circle(view: View, t: int, shape: tuple[int, int], scale: float) -> np.ndarray:
    """The fisheye's image circle (where the lens reaches ~95°) at `scale`."""

    h, w = shape
    k = view.intrinsics[t]
    yy, xx = np.mgrid[0:h, 0:w]
    radius = 0.97 * min(view.size[0] / 2 + 40, 1.6 * k[0, 0]) * scale
    return (xx - k[0, 2] * scale) ** 2 + (yy - k[1, 2] * scale) ** 2 < radius**2


def observe(
    scene: Scene,
    images: dict[str, tuple[list[int], np.ndarray]],
    tips: dict[str, np.ndarray],
    segmenter: Segmenter,
    config: CrossConfig,
    clock: dict[str, float],
) -> list[Observation]:
    """Every camera's observations of the other gripper (module doc, 2-3). `images`: per camera
    its timesteps and RGB frames; `tips`: per hand the fingertips [T, 2, 3]."""

    import cv2

    first, second = config.hands
    out = []
    for camera, (steps, frames) in images.items():
        other = second if camera == first else first
        view = scene.views[camera]
        began = time.perf_counter()
        probability = segmenter(frames)
        clock["segment"] = clock.get("segment", 0.0) + time.perf_counter() - began
        began = time.perf_counter()
        w, h = (round(x * config.scale) for x in view.size)
        pieces = convex_parts(scene, other, config.parts)
        reach = int(100 * config.scale * view.size[0] / WIDTH)
        for t, p in zip(steps, probability, strict=True):
            drawn = draw(scene, view, t, pieces, config.scale, (h, w))
            valid = _circle(view, t, (h, w), config.scale)
            mask = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
            if (drawn & valid).sum() < 400 * config.scale**2 or mask.sum() < 50:
                continue
            # mask components near the drawn gripper only
            count, labels = cv2.connectedComponents(mask.astype(np.uint8))
            near = (
                cv2.dilate(
                    drawn.astype(np.uint8), np.ones((int(140 * config.scale) | 1,) * 2, np.uint8)
                )
                > 0
            )
            keep = [
                k
                for k in range(1, count)
                if (near & (labels == k)).sum() > 0.5 * (labels == k).sum()
            ]
            mask = np.isin(labels, keep)
            if mask.sum() < 50:
                continue
            dx, dy, _ = best_shift(drawn, mask, valid, reach)
            a, iou = similarity(drawn, mask, valid, dx, dy)
            if iou < config.min_iou:
                continue
            centre = np.linalg.inv(scene.views[second].camera_from_world[t])[:3, 3]
            drawn_tips, jac = jacobian(view, t, tips[other][t], centre, moved=other == second)
            scaled = (drawn_tips + 0.5) * config.scale - 0.5
            seen = scaled @ a[:, :2].T + a[:, 2]
            if config.local:
                lx, ly, _ = local_shift(
                    drawn,
                    mask,
                    valid,
                    a,
                    seen.mean(0),
                    45 * config.scale,
                    max(2, int(12 * config.scale)),
                )
                seen = seen + np.array([lx, ly])
            seen = (seen + 0.5) / config.scale - 0.5
            out.append(Observation(camera, t, drawn_tips, seen, jac, iou))
        clock["align"] = clock.get("align", 0.0) + time.perf_counter() - began
    return out


def _robust(
    near: list[Observation],
    config: CrossConfig,
    px: float,
    sigma: tuple[float, ...],
    mean: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Robust theta (Huber `huber` px, Gaussian prior `sigma` about `mean`) from observations,
    and their median fingertip residual (px at 512)."""

    a = np.concatenate([o.jacobian.reshape(4, 4) for o in near])
    y = np.concatenate([(o.seen - o.drawn).reshape(4) for o in near])
    quality = np.repeat([o.iou for o in near], 4)
    weight, theta = quality.copy(), mean.copy()
    prior = np.diag(1 / np.asarray(sigma) ** 2)
    for _ in range(8):
        aw = a * weight[:, None]
        theta = np.linalg.solve(a.T @ aw + prior, aw.T @ y + prior @ mean)
        r = np.hypot(*(a @ theta - y).reshape(-1, 2).T).repeat(2) * px
        weight = quality * np.where(r < config.huber, 1.0, config.huber / np.maximum(r, 1e-9))
    return theta, float(np.median(np.hypot(*(a @ theta - y).reshape(-1, 2).T)) * px)


def _solve_at(
    obs: list[Observation], t: int, config: CrossConfig, px: float, mean: np.ndarray
) -> tuple[np.ndarray, float] | None:
    """Robust theta from the observations within ±half of `t` (module doc, 4) and their median
    fingertip residual (px at 512); None without observations."""

    near = [o for o in obs if abs(o.t - t) <= config.half]
    if not near:
        return None
    return _robust(near, config, px, config.sigma, mean)


def _episode_theta(obs: list[Observation], config: CrossConfig, px: float) -> np.ndarray:
    """The episode-level theta the windowed fits are pulled towards (`episode_sigma`)."""

    if config.episode_sigma is None or not obs:
        return np.zeros(4)
    return _robust(obs, config, px, config.episode_sigma, np.zeros(4))[0]


def _curve(
    obs: list[Observation], length: int, config: CrossConfig, px: float, mean: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """theta [T, 4] solved at every observed timestep and interpolated (held beyond the ends),
    the solved timesteps, the residuals."""

    steps = sorted({o.t for o in obs})
    solved, times, residuals = [], [], []
    for t in steps:
        found = _solve_at(obs, t, config, px, mean)
        if found is not None:
            solved.append(found[0])
            times.append(t)
            residuals.append(found[1])
    if not solved:
        return np.tile(mean, (length, 1)), np.array([], int), []
    arr = np.array(solved)
    grid = np.arange(length)
    theta = np.stack([np.interp(grid, times, arr[:, k]) for k in range(4)], 1)
    return theta, np.array(times), residuals


def solve(
    obs: list[Observation], length: int, config: CrossConfig, width: int, cameras: tuple[str, ...]
) -> Solution:
    """The episode's correction and its flags (module doc, 4-5)."""

    px = WIDTH / width
    mean = _episode_theta(obs, config, px)
    theta, _, residuals = _curve(obs, length, config, px, mean)
    covered = np.ones(length, bool)
    for camera in cameras:
        seen = np.array(sorted({o.t for o in obs if o.camera == camera}))
        near = np.zeros(length, bool)
        if len(seen):
            grid = np.arange(length)
            j = np.clip(np.searchsorted(seen, grid), 1, len(seen)) - 1
            gap = np.minimum(
                np.abs(grid - seen[j]), np.abs(grid - seen[np.minimum(j + 1, len(seen) - 1)])
            )
            near = gap <= config.gap
        covered &= near
    # odd / even observation split: the fingertip displacement between the two corrections
    steps = sorted({o.t for o in obs})
    odd = {t for i, t in enumerate(steps) if i % 2}
    halves = [
        _curve([o for o in obs if (o.t in odd) == flag], length, config, px, mean)[0]
        for flag in (True, False)
    ]
    split = [
        float(np.max(np.linalg.norm(o.jacobian @ (halves[0][o.t] - halves[1][o.t]), axis=-1)) * px)
        for o in obs
    ]
    split_px = float(np.median(split)) if split else float("nan")
    coverage = float(covered.mean())
    off = [
        float(np.max(np.linalg.norm(o.jacobian @ theta[o.t] - (o.seen - o.drawn), axis=-1)) * px)
        for o in obs
    ]
    outliers = float(np.mean(np.array(off) > config.outlier_px)) if off else float("nan")
    max_cm = float(np.abs(theta[:, :3]).max() * 100)
    flagged = (
        len(obs) < config.min_observations
        or not np.isfinite(split_px)
        or split_px > config.flag_split_px
        or coverage < config.min_coverage
        or (config.flag_outlier_share is not None and outliers > config.flag_outlier_share)
        or (config.flag_max_cm is not None and max_cm > config.flag_max_cm)
    )
    stats = {
        "observations": len(obs),
        "by_camera": {c: sum(o.camera == c for o in obs) for c in cameras},
        "res_px": round(float(np.median(residuals)), 2) if residuals else None,
        "split_px": round(split_px, 2) if np.isfinite(split_px) else None,
        "coverage": round(coverage, 3),
        "outliers": round(outliers, 3) if np.isfinite(outliers) else None,
        "max_cm": round(max_cm, 2),
        "max_yaw_deg": round(float(np.degrees(np.abs(theta[:, 3]).max())), 2),
        "flagged": bool(flagged),
    }
    return Solution(theta, covered, stats)


# Shard I/O ----------------------------------------------------------------------------------


def _poses(column: np.ndarray) -> np.ndarray:
    from r4r.checks.scene import _matrix

    return _matrix(column)


def _rows(matrices: np.ndarray) -> np.ndarray:
    """[T, 7] x, y, z, qx, qy, qz, qw of [T, 4, 4] (NaN kept)."""

    import torch

    from r4r.geometry import se3

    out = np.full((len(matrices), 7), np.nan)
    finite = np.isfinite(matrices).all(axis=(1, 2))
    out[finite, :3] = matrices[finite, :3, 3]
    if finite.any():
        wxyz = se3.matrix_to_quaternion(torch.from_numpy(matrices[finite, :3, :3])).numpy()
        out[finite, 3:] = wxyz[:, [1, 2, 3, 0]]
    return out


def _fixed(values: np.ndarray, kind: pa.DataType) -> pa.Array:
    """`values` [T, ...] as a (possibly nested) fixed-size-list column of type `kind`."""

    import pyarrow as pa

    if not pa.types.is_fixed_size_list(kind):
        return pa.array(values.reshape(-1).astype(np.float64), kind)
    inner = _fixed(
        values.reshape(-1, *values.shape[2:]) if values.ndim > 2 else values.reshape(-1),
        kind.value_type,
    )
    return pa.FixedSizeListArray.from_arrays(inner, kind.list_size)


def apply(part: pa.Table, theta: np.ndarray, hand: str) -> pa.Table:
    """The episode's rows with the second hand (`hand`: its camera, `ee` pose and fingertips)
    moved by `theta` [T, 4] about its camera's position."""

    from r4r.checks.scene import _column

    camera = _poses(_column(part, f"observation.camera.{hand}.pose"))
    centre = camera[:, :3, 3]
    g = np.stack(
        [
            transform(th, c) if np.isfinite(c).all() else np.eye(4)
            for th, c in zip(theta, centre, strict=True)
        ]
    )
    columns: dict[str, np.ndarray] = {f"observation.camera.{hand}.pose": _rows(g @ camera)}
    ee = f"observation.ee.{hand}.pose"
    if ee in part.column_names:
        columns[ee] = _rows(g @ _poses(_column(part, ee)))
    base = f"observation.base.{hand}.pose"
    if base in part.column_names:
        columns[base] = _rows(g @ _poses(_column(part, base)))
    tips = f"observation.ee.{hand}.fingertips"
    if tips in part.column_names:
        flat = _column(part, tips)
        points = flat.reshape(len(flat), -1, 3)
        columns[tips] = np.einsum("tij,tpj->tpi", g[:, :3, :3], points) + g[:, None, :3, 3]
    for name, values in columns.items():
        part = part.set_column(
            part.column_names.index(name), name, _fixed(values, part.schema.field(name).type)
        )
    return part


def _own_masks(config: CrossConfig) -> dict[str, np.ndarray]:
    import cv2

    from r4r.data.priors import PRIORS

    out = {}
    for camera, rel in config.own_masks:
        image = cv2.imread(str(PRIORS / rel), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(PRIORS / rel)
        out[camera] = np.asarray(image) > 0
    return out


def _place_worlds(
    scene: Scene,
    part: pa.Table,
    root: Path,
    segmenter: Segmenter,
    config: CrossConfig,
    statics: dict[str, np.ndarray],
    clock: dict[str, float],
    record: dict[str, object],
    began: float,
) -> pa.Table:
    """One episode of `placement: "worlds"` (`r4r.crossworld`): the second hand's columns moved
    by the placement, the statistics recorded."""

    from r4r.crossworld import WorldConfig, episode
    from r4r.crossworld import apply as move

    cameras = config.cameras or config.hands
    wcfg = config.worlds or WorldConfig()
    matrices, stats = episode(
        scene,
        root,
        segmenter,
        (cameras[0], cameras[1]),
        (config.hands[0], config.hands[1]),
        wcfg,
        statics,
        clock,
    )
    apply_it = matrices is not None and not (stats["flagged"] and config.mode == "skip")
    if apply_it:
        part = move(part, matrices, config.hands[1], cameras[1])  # type: ignore[assignment]
    if stats.get("hand_dist_exceeded"):
        record["invalid"] = (
            record.get("invalid")
            or f"crosshand: max_hand_dist_m {stats.get('max_hand_dist_m')} > {wcfg.max_hand_dist_m}"
        )
    stats["applied"] = bool(apply_it)
    stats["seconds"] = round(time.perf_counter() - began, 2)
    record["crosshand"] = stats
    return part


def correct_shard(
    dataset: str, root: Path, path: Path, config: CrossConfig, threads: int = 1
) -> dict[str, float]:
    """Rewrite one shard with every episode's cross-hand correction and record it (`crosshand`
    in each episode's summary); skipped when every record has one. Returns seconds per part."""

    import pyarrow.parquet as pq

    from r4r.checks.scene import Scene, _column, body_poses, effector_points, views_from_table
    from r4r.data.lerobot import keyframes
    from r4r.data.priors import PRIORS
    from r4r.output import LAYOUT_KEY
    from r4r.reconstruction import read_summary, write_shard

    records = read_summary(path)
    if records and all("crosshand" in r for r in records):
        return {}
    if LAYOUT_KEY not in (pq.read_schema(path).metadata or {}):
        return {}  # no episode of the shard was reconstructed (no layout): nothing to correct
    segmenter = _segmenter(PRIORS / config.model, threads)
    statics = _own_masks(config)
    table = pq.read_table(path)
    layout_json = json.loads((pq.read_schema(path).metadata or {})[LAYOUT_KEY])
    index = np.array(table.column("episode_index").to_pylist())
    by_episode = {int(r["episode"]): r for r in records}
    first, second = config.hands
    parts: list[pa.Table] = []
    clock: dict[str, float] = {}
    for number in dict.fromkeys(index.tolist()):
        part = table.take(np.flatnonzero(index == number))
        record = by_episode.setdefault(int(number), {"episode": int(number)})
        began = time.perf_counter()
        try:
            world, surfaces, names = body_poses(dataset, int(number))
            scene = Scene(
                dataset=dataset,
                episode=int(number),
                frames=np.array(part.column("frame_index").to_pylist()),
                views=views_from_table(part, layout_json),
                world_from_body=world,
                surfaces=surfaces,
                effectors=effector_points(part, layout_json),
                body_names=names,
            )
        except Exception as error:  # an episode the reconstruction failed: rows kept as written
            record["crosshand"] = {"skipped": f"no scene: {error}"[:200]}
            parts.append(part)
            continue
        if not all(c in scene.views for c in config.cameras or (first, second)):
            record["crosshand"] = {"skipped": "a wrist camera is not calibrated"}
            parts.append(part)
            continue
        if config.placement == "worlds":
            part = _place_worlds(
                scene, part, root, segmenter, config, statics, clock, record, began
            )
            parts.append(part)
            continue
        scene = _with_meshes(scene, root, config)
        tips = {
            h: _column(part, f"observation.ee.{h}.fingertips").reshape(len(part), -1, 3)
            for h in config.hands
        }
        images = {}
        for camera, other in ((first, second), (second, first)):
            steps = candidate_steps(scene, camera, other, config.stride)
            if steps:
                start = time.perf_counter()
                decoded = keyframes(
                    root, scene.episode, [int(scene.frames[t]) for t in steps], [camera], gap=None
                )[camera]
                clock["decode"] = clock.get("decode", 0.0) + time.perf_counter() - start
                images[camera] = (steps, decoded.permute(0, 2, 3, 1).numpy())
        obs = observe(scene, images, tips, segmenter, config, clock)
        width = scene.views[first].size[0]
        solution = solve(obs, len(part), config, width, config.hands)
        stats = dict(solution.stats)
        apply_it = not (stats["flagged"] and config.mode == "skip")
        if apply_it and obs:
            part = apply(part, solution.theta, second)
        stats["applied"] = bool(apply_it and obs)
        stats["seconds"] = round(time.perf_counter() - began, 2)
        record["crosshand"] = stats
        parts.append(part)
    layout = (pq.read_schema(path).metadata or {}).get(LAYOUT_KEY)
    write_shard(path, parts, list(by_episode.values()), None if layout is None else layout.decode())
    return clock


def main() -> None:
    from r4r.cli import dataset_root
    from r4r.produce import steps_for

    args = sys.argv[1:]
    path = Path(args[0])
    dataset = (
        args[args.index("--dataset") + 1]
        if "--dataset" in args
        else f"{path.parent.parent.name}/datasets/{path.parent.name}"
    )
    root = dataset_root(dataset)
    steps = steps_for(f"{root.parent.parent.name}/{root.name}")
    if steps.crosshand is None:
        raise SystemExit(f"{dataset}: no crosshand entry in the production config")
    began = time.process_time()
    clock = correct_shard(dataset, root, path, steps.crosshand)
    print(
        json.dumps(
            {k: round(v, 2) for k, v in clock.items()}
            | {"cpu_s": round(time.process_time() - began, 2)}
        )
    )


if __name__ == "__main__":
    main()
