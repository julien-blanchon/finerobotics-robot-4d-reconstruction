"""One camera mount per setup (a robot unit, a session, a station) from the robot's own parts in
the image: DINOv2 part offsets pooled over the setup's episodes. No solve, no clicks.

Each sampled episode's camera pose comes from the priors alone. A moving camera's pose is FK
of its link times its mount. A static camera's pose is its prior pose in the base frame. So
the robot's parts are drawn where the priors put them. If a setup's camera is off by a small
rotation, its parts are drawn shifted in every frame, by the same amount over the episodes. A
DINO feature classifier finds the real parts, and the shift is measured from the setup's
frames together:

1. Shots: per setup, `episodes` episodes. Each one gives up to `frames` frames where the
   measured bodies (`bodies`: name substrings, e.g. hand, wrist) project inside the image.
   With `crop`, the frame is cut to a `crop`-pixel window around the drawn parts and resized
   to `side`, with the intrinsics to match, so a feature cell covers a few pixels of the part.
2. Features: DINOv2 ViT-S/14 patch descriptors (`r4r.checks.features`), reduced by PCA to
   `pca` dimensions (fitted on a sample of all shots) and bilinearly upsampled ×2.
3. Labels: each body's drawn silhouette (convex hull per geom, painted far to near) as its
   coverage of the fine grid.
4. Classifier: a linear softmax from descriptors to bodies + background. It is trained on the
   labels of the other setups (`folds` folds of setups), so a setup's own error is not in its
   own classifier.
5. Pooled alignment: per measured body and frame, the score of shifting the drawn
   silhouette by δ cells, `S(δ) = Σ P(x) M(x − δ) / Σ M`. Each frame's map minus its median is
   summed over all the setup's frames, weighted by area. The pooled map has one peak where
   single frames are noisy.
6. Model bias: a body's drawn mesh differs from the real part the same way in every setup.
   Its pooled peak over a group of setups (`group_prefix`: setups whose names share their first
   N characters, e.g. a robot generation) is subtracted. What remains is the setup's own shift.
   This assumes the priors are right on average over the group.
7. Mount: the bodies' shifts (weighted by area × peak height) give the image shift (du, dv).
   A camera rotation `E` (`wc' = wc · E`) moves the image by about `f · tan(angle)`, so
   `rx = atan(dv / f)` and `ry = −atan(du / f)`; the roll is not fitted. The mount becomes
   `mount · E`.
8. Rounds: the labels are drawn again with each setup's new mount (`rounds` in all), so the
   classifier learns from cleaner maps.
9. Agreement: the even and the odd episodes run the same chain separately. A setup whose two
   rotations differ by more than `gate_deg` is not written.

Calibrated on AIROA HSR (50 units, head camera): held-out fingertip clicks 21.7 → 15.8 px, 47
other clicks 21.0 → 13.4 px (`priors/onboarding/toyota__hsr.md`). Per-frame peaks and
whole-frame features (8-px cells) found the direction but not the size. So did the arm links,
which hardly move between units while the hand moves the full click offset.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from r4r.data.episode import usable_steps

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from torch import Tensor


# Label maps are drawn at SUB × the fine grid, then pooled to coverage fractions
SUB = 4
# A cell is a body's label when that body covers more than this share of it
LABEL_SHARE = 0.5
# Background cells: no drawn robot within this many cells
BACKGROUND_GAP = 2
# Cap on the training samples of one classifier
MAX_SAMPLES = 150_000


@dataclass(frozen=True, slots=True, kw_only=True)
class PartsConfig:
    # Bodies whose shift is measured: substrings of body names
    bodies: tuple[str, ...] = ("hand", "wrist", "finger", "gripper")
    # Bodies left out of the labels: substrings (e.g. the head's own links)
    exclude: tuple[str, ...] = ()
    # Episodes per setup and frames per episode
    episodes: int = 24
    frames: int = 6
    # The measured bodies' origins this far inside the image (fraction of the width)
    margin: float = 0.05
    # Nearest depth of a measured body (m)
    near: float = 0.15
    # Crop around the drawn parts (pixels of the frame; 0: the whole frame), resized to `side`
    crop: int = 192
    side: int = 448
    pca: int = 128
    folds: int = 5
    # Pooled alignment maps: shifts up to this many fine cells
    radius: int = 14
    # A body counts in a setup's shift when its summed coverage reaches this (cells)
    min_area: float = 200.0
    rounds: int = 3
    # Halves (even / odd episodes) must agree within this (degrees) to write the setup
    gate_deg: float = 1.0
    # Bias groups: setups whose names share this many first characters (0: one group for all,
    # -1: no bias subtraction)
    group_prefix: int = 0


@dataclass(slots=True)
class Shots:
    """One episode's frames for the mount fit: the images (crops), the intrinsics per frame,
    the camera and body poses from the priors, and the lens."""

    episode: int
    images: Tensor | None  # uint8 [F, 3, H, W] (dropped once the features are in)
    size: tuple[int, int]  # H, W of the images
    intrinsics: np.ndarray  # [F, 3, 3] (of the crop)
    world_from_camera: np.ndarray  # [F, 4, 4]
    world_from_body: np.ndarray  # [F, B, 4, 4]
    distortion: np.ndarray | None
    fisheye: bool
    features: Tensor | None = None  # PCA patches [F, r, c, pca], fp16


@dataclass(slots=True)
class Setup:
    name: str
    shots: list[Shots]
    # The camera's mount before the fit (body_from_camera, or base_from_camera when static)
    mount: np.ndarray
    # Corrections of the three chains: all episodes, even ones, odd ones
    chains: dict[str, np.ndarray] = field(default_factory=lambda: {c: np.eye(4) for c in CHAINS})


CHAINS = ("all", "even", "odd")


@dataclass(frozen=True, slots=True)
class MountFit:
    name: str
    correction: np.ndarray  # E [4, 4] on the camera side: mount' = mount · E
    mount: np.ndarray  # mount · E
    degrees: tuple[float, float, float]  # E's rotation vector (deg)
    halves_deg: float  # angle between the even and the odd chains' rotations
    shift_px: tuple[float, float]  # the last round's remaining image shift (all chain)
    episodes: tuple[int, ...]
    frames: int
    passed: bool


# ---------------------------------------------------------------------------------------------
# Geometry


def rotation(x: Sequence[float]) -> np.ndarray:
    """Rotation matrix of a rotation vector (Rodrigues)."""

    x = np.asarray(x, float)
    angle = float(np.linalg.norm(x))
    if angle < 1e-12:
        return np.eye(3)
    k = x / angle
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def rotation_vector(r: np.ndarray) -> np.ndarray:
    angle = math.acos(float(np.clip((np.trace(r) - 1) / 2, -1, 1)))
    if angle < 1e-9:
        return np.zeros(3)
    return (
        angle
        / (2 * math.sin(angle))
        * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    )


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Degrees between two rotations (3×3 or the rotation part of 4×4)."""

    r = a[:3, :3].T @ b[:3, :3]
    return math.degrees(math.acos(float(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def correction_from_shift(du: float, dv: float, focal: float) -> np.ndarray:
    """The camera-side rotation `E` (4×4, `wc' = wc · E`) that moves the drawing by (du, dv)
    pixels near the image centre: `rx = atan(dv / f)`, `ry = −atan(du / f)`."""

    out = np.eye(4)
    out[:3, :3] = rotation([math.atan(dv / focal), -math.atan(du / focal), 0.0])
    return out


def project(
    intrinsics: np.ndarray, local: np.ndarray, distortion: np.ndarray | None, fisheye: bool
) -> np.ndarray:
    """Pixels [N, 2] of camera-frame points [N, 3] (r4r's lens model)."""

    if distortion is None or not np.any(distortion):
        z = np.maximum(local[:, 2], 1e-6)
        u = local[:, 0] / z * intrinsics[0, 0] + intrinsics[0, 2]
        v = local[:, 1] / z * intrinsics[1, 1] + intrinsics[1, 2]
        return np.stack([u, v], 1)
    from r4r.geometry.camera import project as lens_project

    return lens_project(
        torch.from_numpy(np.asarray(intrinsics, np.float64)),
        torch.from_numpy(np.ascontiguousarray(local, np.float64)),
        torch.from_numpy(np.asarray(distortion, np.float64)),
        torch.tensor(fisheye),
    ).numpy()


def crop_intrinsics(intrinsics: np.ndarray, x0: int, y0: int, scale: float) -> np.ndarray:
    """Intrinsics of the window at (x0, y0) of a frame, resized by `scale` (pixel centres at
    integer coordinates)."""

    k = np.array(intrinsics, float)
    out = np.eye(3)
    out[0, 0], out[1, 1] = k[0, 0] * scale, k[1, 1] * scale
    out[0, 2] = (k[0, 2] - x0 + 0.5) * scale - 0.5
    out[1, 2] = (k[1, 2] - y0 + 0.5) * scale - 0.5
    return out


# ---------------------------------------------------------------------------------------------
# Body maps


def coverage(
    shots: Shots,
    i: int,
    surfaces: Sequence[tuple[int, np.ndarray, np.ndarray]],
    grid: tuple[int, int],
    correction: np.ndarray,
) -> dict[int, np.ndarray]:
    """Per body, its share of each fine cell [gh, gw] of frame `i`, drawn with the camera at
    `world_from_camera · correction`: convex hull per geom, painted far to near."""

    gh, gw = grid
    scale = SUB * gw / shots.size[1]
    wc = shots.world_from_camera[i] @ correction
    cw = np.linalg.inv(wc)
    canvas = np.full((SUB * gh, SUB * gw), -1, np.int32)
    hulls = []
    for body, vertices, _ in surfaces:
        pose = cw @ shots.world_from_body[i][body].astype(np.float64)
        local = vertices.astype(np.float64) @ pose[:3, :3].T + pose[:3, 3]
        ok = local[:, 2] > 0.02
        if ok.sum() < 3:
            continue
        px = project(shots.intrinsics[i], local[ok], shots.distortion, shots.fisheye) * scale
        if not np.isfinite(px).all() or np.abs(px).max() > 16 * max(canvas.shape):
            continue
        hulls.append(
            (float(local[ok, 2].mean()), body, cv2.convexHull(np.round(px * 4).astype(np.int32)))
        )
    for _, body, hull in sorted(hulls, key=lambda g: -g[0]):
        cv2.fillConvexPoly(canvas, hull, int(body), cv2.LINE_8, shift=2)
    out = {}
    for body in np.unique(canvas):
        if body >= 0:
            out[int(body)] = (
                (canvas == body).astype(np.float32).reshape(gh, SUB, gw, SUB).mean((1, 3))
            )
    return out


def cell_labels(
    cover: Mapping[int, np.ndarray], classes: Mapping[int, int], grid: tuple[int, int]
) -> np.ndarray:
    """Class per cell [gh, gw]: a body's class where it covers most (> LABEL_SHARE), background
    (0) far from any drawn robot, else −1 (ignored). Bodies without a class count as class 1."""

    total = np.zeros(grid, np.float32)
    best = np.zeros(grid, np.float32)
    labels = np.full(grid, -1, np.int64)
    for body, share in cover.items():
        total += share
        sel = (share > LABEL_SHARE) & (share > best)
        labels[sel] = classes.get(body, 1)
        best = np.maximum(best, share)
    k = 2 * BACKGROUND_GAP + 1
    near = cv2.dilate((total > 0.02).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    labels[~near] = 0
    return labels


# ---------------------------------------------------------------------------------------------
# Classifier and alignment


def train_softmax(
    x: Tensor, y: Tensor, classes: int, steps: int = 150, l2: float = 1e-3
) -> tuple[Tensor, Tensor]:
    """Linear softmax classifier (L-BFGS, class-balanced cross-entropy): weights and bias."""

    x, y = x.float(), y.long()
    weight = torch.zeros(x.shape[1], classes, requires_grad=True)
    bias = torch.zeros(classes, requires_grad=True)
    counts = torch.bincount(y, minlength=classes).float().clamp_min(1)
    balance = (1 / counts) / (1 / counts).mean()
    opt = torch.optim.LBFGS([weight, bias], max_iter=steps, line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        opt.zero_grad()
        loss = F.cross_entropy(x @ weight + bias, y, weight=balance) + l2 * (weight * weight).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return weight.detach(), bias.detach()


def align(probability: Tensor, mask: Tensor, radius: int) -> Tensor:
    """`S(δ) = Σ P(x)·M(x − δ) / Σ M` for integer shifts |δ| ≤ radius (cells): [2r+1, 2r+1],
    index [radius + dy, radius + dx]."""

    ys, xs = torch.nonzero(mask > 0, as_tuple=True)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    kernel = mask[y0:y1, x0:x1]
    padded = F.pad(probability[None, None], (radius, radius, radius, radius))
    window = padded[0, 0, y0 : y1 + 2 * radius, x0 : x1 + 2 * radius]
    return F.conv2d(window[None, None], kernel[None, None])[0, 0] / kernel.sum()


def peak(score: np.ndarray) -> tuple[np.ndarray, float]:
    """The (dx, dy) cells of a score map's maximum (parabolic sub-cell refinement) and its
    height above the map's median."""

    r, c = np.unravel_index(int(np.argmax(score)), score.shape)

    def parabola(a: float, b: float, d: float) -> float:
        den = a - 2 * b + d
        return 0.0 if abs(den) < 1e-12 else float(np.clip(0.5 * (a - d) / den, -0.5, 0.5))

    h, w = score.shape
    dy = parabola(score[r - 1, c], score[r, c], score[r + 1, c]) if 0 < r < h - 1 else 0.0
    dx = parabola(score[r, c - 1], score[r, c], score[r, c + 1]) if 0 < c < w - 1 else 0.0
    radius = (h - 1) // 2
    return np.array([c - radius + dx, r - radius + dy]), float(score.max() - np.median(score))


@dataclass(slots=True)
class Pooled:
    """Summed (median-removed, area-weighted) alignment maps of one body over frames."""

    score: np.ndarray
    area: float = 0.0

    def add(self, s: np.ndarray, area: float) -> None:
        self.score += (s - np.median(s)) * area
        self.area += area

    def mean(self) -> np.ndarray:
        return self.score / max(self.area, 1e-9)


def group_of(name: str, prefix: int) -> str:
    return "all" if prefix <= 0 else name[:prefix]


def setup_shift(
    pooled: Mapping[int, Pooled], bias: Mapping[int, np.ndarray] | None, min_area: float
) -> tuple[np.ndarray, int] | None:
    """A setup's shift (cells, dx dy): the bodies' pooled peaks minus their bias, weighted by
    area × peak height. None when no body reaches `min_area`."""

    values, weights = [], []
    for body, maps in pooled.items():
        if maps.area < min_area:
            continue
        at, height = peak(maps.mean())
        values.append(at - (bias.get(body, 0.0) if bias is not None else 0.0))
        weights.append(maps.area * max(height, 1e-4))
    if not values:
        return None
    v, w = np.array(values), np.array(weights)
    return (v * w[:, None]).sum(0) / w.sum(), len(values)


def biases(
    pooled: Mapping[tuple[str, int], Pooled], prefix: int
) -> dict[str, dict[int, np.ndarray]] | None:
    """Per bias group and body, the peak (cells) of the group's summed maps. None when
    `prefix` < 0 (no subtraction)."""

    if prefix < 0:
        return None
    summed: dict[tuple[str, int], Pooled] = {}
    for (name, body), maps in pooled.items():
        acc = summed.setdefault((group_of(name, prefix), body), Pooled(np.zeros_like(maps.score)))
        acc.score += maps.score
        acc.area += maps.area
    out: dict[str, dict[int, np.ndarray]] = {}
    for (g, body), maps in summed.items():
        out.setdefault(g, {})[body] = peak(maps.mean())[0]
    return out


# ---------------------------------------------------------------------------------------------
# Loading


@functools.cache
def _model(path: Path, mounts: tuple, bodies: tuple) -> tuple:
    from r4r.viz.overlay import surfaces

    from .robot import compile_model, load_robot

    robot = load_robot(path, cameras=mounts, bodies=bodies).to("cpu", torch.float64)
    model = compile_model(path, None, mounts, bodies, visual=True)
    import mujoco

    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(model.nbody)
    ]
    assert all(robot.body(n) == b for b, n in enumerate(names) if b > 0), "body order differs"
    drawn = [(b, v.astype(np.float32), f.astype(np.int32)) for b, v, f in surfaces(model)]
    return robot, drawn, names


def matching(names: Sequence[str], parts: Sequence[str]) -> list[int]:
    return [b for b, n in enumerate(names) if b > 0 and any(p in n for p in parts)]


def load_shots(
    root: Path, number: int, camera: str, config: PartsConfig
) -> tuple[Shots | None, dict]:
    """Episode `number` prepared for the mount fit (module doc, step 1); None when the measured
    bodies are never inside the image. Also returns the robot's drawn surfaces, body names and
    the camera's mount."""

    from r4r.cli import pinhole_guess
    from r4r.data.lerobot import keyframes, load_episode

    from .kinematics import corrected_qpos, forward_kinematics
    from .lens import lens_from_priors
    from .robot import CameraMount, body_mounts, qpos_from_state

    episode = load_episode(root, number, decode=())
    mounts = tuple(
        CameraMount.from_prior(c.name, c.prior, c.mount, c.moving) for c in episode.cameras
    )
    robot, drawn, names = _model(episode.robot, mounts, body_mounts(episode.priors))
    stream = next(c for c in episode.cameras if c.name == camera)
    qpos = qpos_from_state(robot, episode.state.to(torch.float64), episode.joints)
    fitted = episode.priors.kinematics
    if fitted is not None:
        qpos = corrected_qpos(robot, qpos, fitted.offsets, fitted.time_offset)
    world = forward_kinematics(robot, qpos).numpy()
    ci = robot.camera(camera)
    mount = (stream.pose if stream.pose is not None else robot.body_from_camera[ci]).numpy()
    wc = world[:, robot.camera_body[ci]] @ mount
    height, width = stream.size
    if stream.intrinsics is not None:
        k = stream.intrinsics.numpy().astype(float)
    else:
        assert stream.prior.focal is not None, f"{camera}: no focal in the priors"
        k = np.array(pinhole_guess(stream.prior.focal, stream.prior.aspect, width, height))
    lens = lens_from_priors([stream.prior], torch.from_numpy(k)[None])
    distortion = None if lens is None else lens.distortion[0].numpy()
    fisheye = False if lens is None else bool(lens.fisheye[0])
    info = {"surfaces": drawn, "names": names, "mount": mount}
    measured = matching(names, config.bodies)
    if not measured:
        raise ValueError(f"no body name contains any of {config.bodies}")
    origins = world[:, measured][..., :3, 3]  # [T, N, 3]
    cw = np.linalg.inv(wc)
    local = np.einsum("tij,tnj->tni", cw[:, :3, :3], origins) + cw[:, None, :3, 3]
    uv = project(k, local.reshape(-1, 3), distortion, fisheye).reshape(*local.shape[:2], 2)
    m = config.margin * width
    inside = (local[..., 2] > config.near) & (uv[..., 0] > m) & (uv[..., 0] < width - m)
    inside &= (uv[..., 1] > m) & (uv[..., 1] < height - m)
    rows = np.array([t for t in np.flatnonzero(inside.all(1)) if t in usable_steps(len(inside))])
    if len(rows) < 2:
        return None, info
    pick = sorted(
        set(
            rows[
                np.linspace(0, len(rows) - 1, config.frames + 2).round().astype(int)[1:-1]
            ].tolist()
        )
    )
    images = keyframes(root, number, pick, [camera])[camera]
    intrinsics = np.repeat(k[None], len(pick), 0)
    if config.crop > 0:
        crop = min(config.crop, width, height)
        scale = config.side / crop
        crops = []
        for n, t in enumerate(pick):
            centre = uv[t].mean(0)
            x0 = int(np.clip(round(centre[0] - crop / 2), 0, width - crop))
            y0 = int(np.clip(round(centre[1] - crop / 2), 0, height - crop))
            window = images[n, :, y0 : y0 + crop, x0 : x0 + crop][None].float()
            crops.append(
                F.interpolate(
                    window, (config.side, config.side), mode="bicubic", align_corners=False
                )[0]
            )
            intrinsics[n] = crop_intrinsics(k, x0, y0, scale)
        images = torch.stack(crops).clamp(0, 255).round().to(torch.uint8)
    size = (int(images.shape[-2]), int(images.shape[-1]))
    shots = Shots(
        number,
        images,
        size,
        intrinsics,
        wc[pick],
        world[pick].astype(np.float32),
        distortion,
        fisheye,
    )
    return shots, info


def setup_episodes(
    root: Path, camera: str, by: str | None = None, holdout: set[int] | None = None
) -> tuple[dict[str, list[int]], str]:
    """Each setup's episodes (sorted) from the episodes table's column `by` (default
    `station.<camera>` when the table has it, else `station`), without `holdout`, and the
    column used. Rows of other cameras are skipped when the table has a `camera` column (rows
    with none hold for every camera)."""

    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    names = pq.read_schema(path).names
    column = by or (f"station.{camera}" if f"station.{camera}" in names else "station")
    if column not in names:
        raise ValueError(f"{path.name} has no column {column}")
    table = pq.read_table(
        path, columns=["episode", column, *(["camera"] if "camera" in names else [])]
    )
    if "camera" in names:
        # A row without a camera holds for every camera (robomind2 agilex-5b28: all null)
        table = table.filter(
            pc.or_kleene(pc.equal(table["camera"], camera), pc.is_null(table["camera"]))
        )
    runs: dict[str, set[int]] = {}
    skip = holdout or set()
    for episode, name in zip(table["episode"].to_pylist(), table[column].to_pylist(), strict=True):
        if name is not None and int(episode) not in skip:
            runs.setdefault(str(name), set()).add(int(episode))
    return {n: sorted(e) for n, e in runs.items()}, column


def gather_setups(
    root: Path,
    runs: Mapping[str, Sequence[int]],
    camera: str,
    config: PartsConfig,
    log: Callable[[str], None] = print,
) -> tuple[list[Setup], dict]:
    """Per setup, `config.episodes` episodes with the parts in view (module doc, step 1), tried
    in an even spread over its episodes (up to 3× as many). Setups with fewer than 2 are left
    out. Also returns the drawn surfaces and body names (`load_shots`)."""

    from .station import samples

    setups, info = [], None
    for name, episodes in runs.items():
        shots, mount = [], None
        for number in samples(sorted(episodes), 3 * config.episodes):
            if len(shots) >= config.episodes:
                break
            found, info = load_shots(root, number, camera, config)
            mount = info["mount"] if mount is None else mount
            if found is not None:
                shots.append(found)
        frames = sum(len(s.intrinsics) for s in shots)
        if len(shots) < 2 or mount is None:
            log(f"{name}: {len(shots)} episodes with the parts in view, skipped")
            continue
        setups.append(Setup(name, shots, mount))
        log(f"{name}: {len(shots)} episodes, {frames} frames")
    if not setups or info is None:
        raise ValueError("no setup with the parts in view")
    return setups, {"surfaces": info["surfaces"], "names": info["names"]}


def add_features(
    setups: Sequence[Setup], config: PartsConfig, device: str = "cpu", sample: int = 400
) -> None:
    """DINOv2 patches of every shot, reduced by a PCA fitted on up to `sample` frames."""

    from r4r.checks.features import extract

    shots = [s for setup in setups for s in setup.shots]
    rng = np.random.default_rng(0)
    order = rng.permutation(len(shots))
    fit, count = [], 0
    for j in order:
        f = extract(shots[j].images, config.side, device).patches
        fit.append(f.reshape(-1, f.shape[-1]).float().cpu())
        count += len(shots[j].images)
        if count >= sample:
            break
    data = torch.cat(fit)
    data = data[torch.randperm(len(data), generator=torch.Generator().manual_seed(0))[:200_000]]
    mean = data.mean(0)
    _, _, v = torch.linalg.svd(data - mean, full_matrices=False)
    components = v[: config.pca].T.contiguous()
    for s in shots:
        f = extract(s.images, config.side, device).patches.float().cpu()
        s.features = ((f - mean) @ components).half()
        s.images = None


def fine(features: Tensor) -> Tensor:
    """PCA patches [F, r, c, D] upsampled ×2 and normalised: [F, 2r, 2c, D]."""

    x = features.float().permute(0, 3, 1, 2)
    x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    return F.normalize(x.permute(0, 2, 3, 1), dim=-1)


# ---------------------------------------------------------------------------------------------
# The fit


type Cover = dict[int, np.ndarray]


def _draw(
    setup: Setup,
    surfaces: Sequence[tuple[int, np.ndarray, np.ndarray]],
    grid: tuple[int, int],
    first: bool,
) -> tuple[list[list[Cover]], list[list[Cover]]]:
    """A setup's body maps per shot and frame, drawn with its all-chain correction (training
    labels and the all chain) and with its own half's chain (the even and odd chains; the same
    maps in the first round)."""

    covers, halves = [], []
    for j, sh in enumerate(setup.shots):
        frames = range(len(sh.intrinsics))
        own = [coverage(sh, i, surfaces, grid, setup.chains["all"]) for i in frames]
        covers.append(own)
        half = setup.chains["even" if j % 2 == 0 else "odd"]
        halves.append(own if first else [coverage(sh, i, surfaces, grid, half) for i in frames])
    return covers, halves


def _samples(
    setup: Setup,
    covers: Sequence[Sequence[Cover]],
    classes: Mapping[int, int],
    grid: tuple[int, int],
    rng: np.random.Generator,
) -> tuple[Tensor, Tensor]:
    """A setup's training cells: every labelled body cell and as many background cells (at
    least 60 a frame)."""

    xs, ys = [], []
    for sh, frames in zip(setup.shots, covers, strict=True):
        assert sh.features is not None
        f = fine(sh.features)
        for i, cover in enumerate(frames):
            labels = cell_labels(cover, classes, grid).ravel()
            pos, neg = np.flatnonzero(labels > 0), np.flatnonzero(labels == 0)
            neg = rng.choice(neg, min(len(neg), max(60, len(pos))), replace=False)
            sel = np.concatenate([pos, neg])
            xs.append(f[i].reshape(-1, f.shape[-1])[sel])
            ys.append(torch.from_numpy(labels[sel]))
    return torch.cat(xs), torch.cat(ys)


def _classifiers(
    bank: Mapping[str, tuple[Tensor, Tensor]], fold: Mapping[str, int], classes: int
) -> dict[int, tuple[Tensor, Tensor]]:
    """One classifier per fold, trained on the other folds' setups."""

    models = {}
    for k in sorted(set(fold.values())):
        train = [n for n in bank if fold[n] != k] or list(bank)
        x = torch.cat([bank[n][0] for n in train])
        y = torch.cat([bank[n][1] for n in train])
        if len(x) > MAX_SAMPLES:
            keep = torch.randperm(len(x), generator=torch.Generator().manual_seed(k))
            x, y = x[keep[:MAX_SAMPLES]], y[keep[:MAX_SAMPLES]]
        models[k] = train_softmax(x, y, classes)
    return models


def _pool(
    setup: Setup,
    covers: Sequence[Sequence[Cover]],
    halves: Sequence[Sequence[Cover]],
    model: tuple[Tensor, Tensor],
    classes: Mapping[int, int],
    measured: set[int],
    radius: int,
    pooled: dict[str, dict[tuple[str, int], Pooled]],
) -> None:
    """Add a setup's alignment maps (module doc, step 5) to the all chain and its halves'."""

    weight, bias = model
    for j, sh in enumerate(setup.shots):
        assert sh.features is not None
        prob = torch.softmax(fine(sh.features) @ weight + bias, -1)
        half = "even" if j % 2 == 0 else "odd"
        for chain, frames in (("all", covers[j]), (half, halves[j])):
            for i, cover in enumerate(frames):
                for b, m in cover.items():
                    if b not in measured or b not in classes or m.sum() < 3.0:
                        continue
                    mask = torch.from_numpy(m)
                    score = align(prob[i, :, :, classes[b]], mask, radius).numpy()
                    key = (setup.name, b)
                    acc = pooled[chain].setdefault(key, Pooled(np.zeros_like(score)))
                    acc.add(score, float(m.sum()))


def _step(
    setups: Sequence[Setup],
    pooled: Mapping[str, Mapping[tuple[str, int], Pooled]],
    config: PartsConfig,
    grid: tuple[int, int],
) -> dict[str, dict[str, np.ndarray]]:
    """Each setup's chains moved by their pooled shift (module doc, steps 6-7); the shifts
    (pixels) per setup and chain."""

    shifts: dict[str, dict[str, np.ndarray]] = {}
    for chain in CHAINS:
        bias = biases(pooled[chain], config.group_prefix)
        for s in setups:
            own = {b: p for (n, b), p in pooled[chain].items() if n == s.name}
            group = None if bias is None else bias.get(group_of(s.name, config.group_prefix), {})
            found = setup_shift(own, group, config.min_area)
            if found is None:
                continue
            sh = s.shots[0]
            du, dv = found[0] * sh.size[1] / grid[1]
            correction = correction_from_shift(du, dv, float(sh.intrinsics[0, 0, 0]))
            s.chains[chain] = s.chains[chain] @ correction
            shifts.setdefault(s.name, {})[chain] = np.array([du, dv])
    return shifts


def fit_mounts(
    setups: Sequence[Setup],
    surfaces: Sequence[tuple[int, np.ndarray, np.ndarray]],
    names: Sequence[str],
    config: PartsConfig,
    log: Callable[[str], None] = print,
) -> list[MountFit]:
    """The per-setup mounts (module doc, steps 3-9) from setups with features."""

    drawn = [s for s in surfaces if not any(p in names[s[0]] for p in config.exclude)]
    measured = set(matching(names, config.bodies))
    order = sorted(setups, key=lambda s: s.name)
    fold = {s.name: i % max(1, min(config.folds, len(order))) for i, s in enumerate(order)}
    first = order[0].shots[0].features
    assert first is not None, "add_features first"
    grid = (2 * first.shape[1], 2 * first.shape[2])
    rng = np.random.default_rng(0)
    last: dict[str, dict[str, np.ndarray]] = {}
    for round_ in range(config.rounds):
        maps = {s.name: _draw(s, drawn, grid, round_ == 0) for s in order}
        area: dict[int, float] = {}
        for covers, _ in maps.values():
            for cover in (c for frames in covers for c in frames):
                for b, m in cover.items():
                    area[b] = area.get(b, 0.0) + float(m.sum())
        bodies = sorted(b for b, a in area.items() if a >= 50)
        classes = {b: i + 2 for i, b in enumerate(bodies)}
        bank = {s.name: _samples(s, maps[s.name][0], classes, grid, rng) for s in order}
        models = _classifiers(bank, fold, len(bodies) + 2)
        pooled: dict[str, dict[tuple[str, int], Pooled]] = {c: {} for c in CHAINS}
        for s in order:
            covers, halves = maps[s.name]
            model = models[fold[s.name]]
            _pool(s, covers, halves, model, classes, measured, config.radius, pooled)
        last = _step(order, pooled, config, grid)
        log(f"round {round_ + 1}/{config.rounds}: {len(bodies)} bodies, {len(order)} setups")
    out = []
    for s in order:
        e = s.chains["all"]
        halves_deg = angle_between(s.chains["even"], s.chains["odd"])
        found = last.get(s.name, {})
        ok = all(c in found for c in CHAINS) and halves_deg <= config.gate_deg
        out.append(
            MountFit(
                name=s.name,
                correction=e,
                mount=s.mount @ e,
                degrees=tuple(np.degrees(rotation_vector(e[:3, :3])).round(3).tolist()),
                halves_deg=round(halves_deg, 3),
                shift_px=tuple(found.get("all", np.zeros(2)).round(2).tolist()),
                episodes=tuple(sh.episode for sh in s.shots),
                frames=sum(len(sh.intrinsics) for sh in s.shots),
                passed=ok,
            )
        )
    return out


def report(fit: MountFit) -> dict:
    """A fit as JSON values."""

    return {
        "rotation_deg": list(fit.degrees),
        "halves_deg": fit.halves_deg,
        "passed": fit.passed,
        "last_shift_px": list(fit.shift_px),
        "episodes": list(fit.episodes),
        "frames": fit.frames,
    }


def mount_fields(fit: MountFit) -> dict:
    """Priors fields of a fitted mount: position, orientation (w, x, y, z) and its record."""

    from r4r.geometry import se3

    q = se3.matrix_to_quaternion(torch.from_numpy(fit.mount[:3, :3].copy())).tolist()
    if q[0] < 0:
        q = [-v for v in q]
    return {
        "position": [round(float(v), 5) for v in fit.mount[:3, 3]],
        "orientation": [round(float(v), 6) for v in q],
        "fitted": {
            "from": "r4r mount (DINO part offsets pooled over the setup)",
            "episodes": list(fit.episodes),
            "rotation_deg": list(fit.degrees),
            "halves_deg": fit.halves_deg,
        },
    }
