"""A per-episode camera rotation from robot parts found by DINO features (`r4r correct`).

Some datasets hold a camera whose orientation changes from episode to episode by a few degrees
(AgiBot G1's top_head: up to ~5° of yaw, 15-20 px), which no dataset-level value removes. Here the
image itself says where the robot's parts are:

1. *Part classifier* (once per dataset and camera): a linear softmax over DINOv2 patch features
   (`r4r.checks.features`, upsampled ×2) into the robot's bodies plus background, trained on the
   body maps the reconstruction draws (each geom's projected convex hull, painted far to near) on
   frames of other episodes. Cells a body covers > 0.5 take its class, cells with no robot
   within 2 cells are background, the rest are ignored.
2. *Part offsets* (per episode): on `frames` frames where an end effector is in view, each
   body's drawn coverage is shifted (±`radius` of the width, sub-cell peak) to best fit that
   body's probability map.
3. *Rotation*: the camera rotation `E` (`world_from_camera' = world_from_camera · E`) that moves
   each body's drawn centroid onto its shifted pixel, Gauss-Newton with a Huber loss (one cell)
   and priors of `rotation_prior` (degrees) and `translation_prior` (metres, i.e. rotation only).
4. *Gate*: applied only with at least `min_parts` part offsets over `min_frames` frames and a
   rotation of at most `max_rotation` (and at least `min_rotation`) degrees; otherwise the camera
   stays as reconstructed.

Measured on G1 top_head (docs/verification.md, "Per-episode top_head correction"); on simulated
data the same part offsets reach 2-5 px. Ref: Oquab et al., DINOv2, arXiv:2304.07193.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from r4r.checks.render import _usable, project

if TYPE_CHECKING:
    import pyarrow as pa

    from r4r.checks.scene import Scene, View

SUB = 4  # body maps are painted at SUB × the feature grid, then pooled to coverage per cell


@dataclass(frozen=True, slots=True, kw_only=True)
class PartsConfig:
    frames: int = 12  # frames per episode with an end effector in view
    long_side: int = 448  # DINO input (longer side, px)
    factor: int = 2  # feature upsampling
    radius: float = 0.15  # shift search, fraction of the image width
    margin: float = 0.04  # an end effector counts as in view this fraction inside the border
    min_cells: float = 3.0  # a body is aligned when it covers at least this many cells
    min_body_cells: int = 20  # a body gets a class when it covers this many training cells
    max_samples: int = 80_000  # training cells (random subset beyond)
    rotation_prior: float = 8.0  # degrees
    translation_prior: float = 0.002  # metres
    max_rotation: float = 6.0  # degrees: larger corrections are not applied
    # degrees: smaller corrections are not applied (ActionNet T1: the part offsets' noise is
    # ~3 deg, so small corrections add error; 0 applies every correction)
    min_rotation: float = 0.0
    min_parts: int = 12
    min_frames: int = 4


@dataclass(frozen=True, slots=True)
class PartModel:
    """The classifier `softmax(f · weight + bias)` over classes 0 (background), 1 (robot, no
    class of its own) and one per body in `bodies` (names; index = class − 2)."""

    weight: torch.Tensor  # [384, C]
    bias: torch.Tensor  # [C]
    bodies: tuple[str, ...]
    episodes: tuple[int, ...]  # the training episodes

    def classes(self, body_names: tuple[str, ...]) -> dict[int, int]:
        """Body index (into `body_names`) -> class."""

        return {body_names.index(b): i + 2 for i, b in enumerate(self.bodies) if b in body_names}

    def save(self, path: object) -> None:
        torch.save(
            {
                "weight": self.weight,
                "bias": self.bias,
                "bodies": self.bodies,
                "episodes": self.episodes,
            },
            path,
        )

    @staticmethod
    def load(path: object) -> PartModel:
        raw = torch.load(path, weights_only=False)
        return PartModel(raw["weight"], raw["bias"], tuple(raw["bodies"]), tuple(raw["episodes"]))


@dataclass(frozen=True, slots=True)
class Correction:
    """An episode's camera correction `E` (camera frame) and whether the gate passed."""

    matrix: np.ndarray  # [4, 4]
    degrees: float
    parts: int
    frames: int
    applied: bool
    reason: str

    def record(self) -> dict[str, object]:
        """The episode record's `corrections.<camera>` entry."""

        out: dict[str, object] = {
            "degrees": round(self.degrees, 3),
            "parts": self.parts,
            "frames": self.frames,
            "applied": self.applied,
        }
        return out | ({"reason": self.reason} if self.reason else {})


def view_steps(scene: Scene, view: View, effectors: np.ndarray, config: PartsConfig) -> list[int]:
    """`config.frames` timesteps spread over those where an end effector (`effectors [T, A, 3]`,
    episode frame) projects inside the image, in front of the camera (never the first or the
    last frame, `usable_steps`)."""

    from r4r.data.episode import usable_steps

    w, h = view.size
    inside = np.zeros(len(scene.frames), bool)
    for t in usable_steps(len(scene.frames)):
        if not view.calibrated(t):
            continue
        cfw = view.camera_from_world[t]
        pts = effectors[t][np.isfinite(effectors[t]).all(1)]
        if not len(pts):
            continue
        local = pts @ cfw[:3, :3].T + cfw[:3, 3]
        uv = project(view, t, local, 1.0)
        inside[t] = bool(
            (
                (local[:, 2] > 0.1)
                & (uv[:, 0] > config.margin * w)
                & (uv[:, 0] < (1 - config.margin) * w)
                & (uv[:, 1] > config.margin * h)
                & (uv[:, 1] < (1 - config.margin) * h)
            ).any()
        )
    found = np.flatnonzero(inside)
    if not len(found):
        return []
    pick = np.linspace(0, len(found) - 1, config.frames + 2).round().astype(int)[1:-1]
    return sorted({int(found[i]) for i in pick})


def body_maps(
    scene: Scene, view: View, t: int, grid: tuple[int, int], camera_from_world: np.ndarray
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Per body its coverage of the `grid` (rows, cols) cells `{body: [gh, gw]}` (each geom's
    projected convex hull, painted far to near) and its centroid in the camera frame."""

    gh, gw = grid
    w = view.size[0]
    scale = SUB * gw / w
    label = np.full((SUB * gh, SUB * gw), -1, np.int16)
    found = []
    for body, vertices, _ in scene.surfaces:
        pose = camera_from_world @ scene.world_from_body[t, body]
        local = vertices @ pose[:3, :3].T + pose[:3, 3]
        ok = _usable(view, t, local)
        if ok.sum() < 3:
            continue
        px = project(view, t, local[ok], scale)
        if not np.isfinite(px).all() or np.abs(px).max() > 16 * label.shape[1]:
            continue
        hull = cv2.convexHull(np.round(px * 4).astype(np.int32))
        found.append((body, hull, float(local[ok, 2].mean()), local[ok].mean(0)))
    centroids: dict[int, list[np.ndarray]] = {}
    for body, hull, _, c in sorted(found, key=lambda g: -g[2]):
        cv2.fillConvexPoly(label, hull, int(body), cv2.LINE_8, shift=2)
        centroids.setdefault(body, []).append(c)
    cover = {}
    for b in np.unique(label):
        if b >= 0:
            cover[int(b)] = (label == b).astype(np.float32).reshape(gh, SUB, gw, SUB).mean((1, 3))
    return cover, {b: np.mean(v, 0) for b, v in centroids.items()}


def cell_labels(cover: dict[int, np.ndarray], classes: dict[int, int]) -> np.ndarray:
    """Class per cell (module doc, step 1): −1 where ignored."""

    shape = next(iter(cover.values())).shape if cover else (1, 1)
    total = np.zeros(shape, np.float32)
    label = np.full(shape, -1, np.int64)
    best = np.zeros(shape, np.float32)
    for b, m in cover.items():
        total += m
        chosen = (m > 0.5) & (m > best)
        label[chosen] = classes.get(b, 1)
        best = np.maximum(best, m)
    near = cv2.dilate((total > 0.02).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    label[~near] = 0
    return label


def train_softmax(
    x: torch.Tensor, y: torch.Tensor, classes: int, steps: int = 150, l2: float = 1e-3
) -> tuple[torch.Tensor, torch.Tensor]:
    """A class-balanced linear softmax (L-BFGS)."""

    x, y = x.float(), y.long()
    weight = torch.zeros(x.shape[1], classes, requires_grad=True)
    bias = torch.zeros(classes, requires_grad=True)
    counts = torch.bincount(y, minlength=classes).float().clamp_min(1)
    balance = (1 / counts) / (1 / counts).mean()
    opt = torch.optim.LBFGS([weight, bias], max_iter=steps, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = F.cross_entropy(x @ weight + bias, y, weight=balance) + l2 * (weight * weight).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return weight.detach(), bias.detach()


def align(prob: torch.Tensor, cover: torch.Tensor, radius: int) -> torch.Tensor:
    """`S(δ) = Σ P(x)·M(x − δ) / Σ M` for integer shifts `|δ| ≤ radius` cells: [2r+1, 2r+1]."""

    ys, xs = torch.nonzero(cover > 0, as_tuple=True)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    kernel = cover[y0:y1, x0:x1]
    padded = F.pad(prob[None, None], (radius, radius, radius, radius))
    crop = padded[0, 0, y0 : y1 + 2 * radius, x0 : x1 + 2 * radius]
    return F.conv2d(crop[None, None], kernel[None, None])[0, 0] / kernel.sum()


def _peak(s: torch.Tensor, r: int, c: int) -> tuple[float, float]:
    """Parabolic sub-cell refinement of the peak at (r, c): (dx, dy)."""

    def para(a: float, b: float, d: float) -> float:
        den = a - 2 * b + d
        return 0.0 if abs(den) < 1e-9 else float(np.clip(0.5 * (a - d) / den, -0.5, 0.5))

    h, w = s.shape
    dy = para(float(s[r - 1, c]), float(s[r, c]), float(s[r + 1, c])) if 0 < r < h - 1 else 0.0
    dx = para(float(s[r, c - 1]), float(s[r, c]), float(s[r, c + 1])) if 0 < c < w - 1 else 0.0
    return dx, dy


def body_offsets(
    probs: dict[int, torch.Tensor], cover: dict[int, np.ndarray], radius: int, min_cells: float
) -> dict[int, tuple[float, float, float]]:
    """Per body with enough drawn cells: its best shift (dx, dy, cells) and a weight (area ×
    the peak's margin over the median score)."""

    out = {}
    for b, m in cover.items():
        if b not in probs or m.sum() < min_cells:
            continue
        s = align(probs[b], torch.from_numpy(m), radius)
        r, c = divmod(int(s.argmax()), 2 * radius + 1)
        fx, fy = _peak(s, r, c)
        out[b] = (
            c - radius + fx,
            r - radius + fy,
            float(m.sum()) * max(float(s.max() - s.median()), 1e-3),
        )
    return out


def _rodrigues(x: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(x))
    if angle < 1e-12:
        return np.eye(3)
    a = x / angle
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def se3_exp(x: np.ndarray) -> np.ndarray:
    """Rotation vector x[:3] and translation x[3:] -> 4×4."""

    out = np.eye(4)
    out[:3, :3] = _rodrigues(x[:3])
    out[:3, 3] = x[3:]
    return out


def refine(
    view: View,
    steps: np.ndarray,
    world_from_camera: np.ndarray,
    points: np.ndarray,
    pixels: np.ndarray,
    weights: np.ndarray,
    cell: float,
    prior: tuple[float, float],
) -> np.ndarray:
    """`E` minimising the Huber (`cell` px) reprojection of world `points [N, 3]`, seen at
    timesteps `steps [N]` from `world_from_camera [N, 4, 4]`, through `world_from_camera · E`
    onto `pixels [N, 2]`; Gaussian priors `prior` (radians, metres) on E's rotation and
    translation."""

    camera_from_world = np.linalg.inv(world_from_camera)
    local0 = (
        np.einsum("nij,nj->ni", camera_from_world[:, :3, :3], points) + camera_from_world[:, :3, 3]
    )

    def residual(x: np.ndarray) -> np.ndarray:
        inverse = np.linalg.inv(se3_exp(x))
        local = local0 @ inverse[:3, :3].T + inverse[:3, 3]
        out = np.empty((len(points), 2))
        for t in np.unique(steps):
            sel = steps == t
            out[sel] = project(view, int(t), local[sel], 1.0)
        return (out - pixels).ravel()

    x = np.zeros(6)
    sigma = np.array([prior[0]] * 3 + [prior[1]] * 3)
    w = np.repeat(weights, 2)
    for _ in range(8):
        r = residual(x)
        huber = np.where(np.abs(r) < cell, 1.0, cell / np.maximum(np.abs(r), 1e-9))
        jac = np.empty((len(r), 6))
        for j in range(6):
            e = np.zeros(6)
            e[j] = 1e-6
            jac[:, j] = (residual(x + e) - r) / 1e-6
        wt = w * huber
        a = jac.T @ (wt[:, None] * jac) + np.diag(1 / sigma**2) * cell**2
        g = jac.T @ (wt * r) + x / sigma**2 * cell**2
        step = -np.linalg.solve(a, g)
        x = x + step
        if np.abs(step).max() < 1e-7:
            break
    return se3_exp(x)


def gate(
    matrix: np.ndarray, parts: int, frames: int, config: PartsConfig
) -> tuple[float, bool, str]:
    """The correction's angle (degrees), whether it is applied, and why not."""

    degrees = float(np.degrees(np.arccos(np.clip((np.trace(matrix[:3, :3]) - 1) / 2, -1, 1))))
    if parts < config.min_parts or frames < config.min_frames:
        return degrees, False, f"too few parts ({parts} on {frames} frames)"
    if degrees > config.max_rotation:
        return degrees, False, f"rotation {degrees:.1f} deg > {config.max_rotation}"
    if degrees < config.min_rotation:
        return degrees, False, f"rotation {degrees:.1f} deg < {config.min_rotation}"
    return degrees, True, ""


def fine_features(images: torch.Tensor, config: PartsConfig, device: str) -> torch.Tensor:
    """Unit DINO descriptors on the upsampled grid [S, gh, gw, 384] of uint8 frames [S, 3, H, W]."""

    from r4r.checks.features import extract, upsampled

    found = extract(images, config.long_side, device)
    return upsampled(
        type(found)(found.patches.float().cpu(), found.global_.float().cpu(), found.size),
        config.factor,
    )


def training_cells(
    scene: Scene, view: View, steps: list[int], fine: torch.Tensor, body_names: tuple[str, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Descriptors and labels (body index + 2, 1 robot, 0 background) of an episode's cells."""

    grid = tuple(fine.shape[1:3])
    every = {b: b + 2 for b in range(len(body_names))}
    xs, ys = [], []
    for i, t in enumerate(steps):
        cover, _ = body_maps(scene, view, t, grid, view.camera_from_world[t])
        label = cell_labels(cover, every)
        keep = torch.from_numpy(label >= 0)
        xs.append(fine[i][keep])
        ys.append(torch.from_numpy(label[label >= 0]))
    return torch.cat(xs), torch.cat(ys)


def fit_model(
    cells: list[tuple[torch.Tensor, torch.Tensor]],
    body_names: tuple[str, ...],
    episodes: tuple[int, ...],
    config: PartsConfig,
) -> PartModel:
    """The classifier from training episodes' cells (labels as `training_cells`)."""

    x = torch.cat([c[0] for c in cells])
    y = torch.cat([c[1] for c in cells])
    counts = torch.bincount(y, minlength=len(body_names) + 2)
    kept = [b for b in range(len(body_names)) if counts[b + 2] >= config.min_body_cells]
    remap = torch.ones(len(body_names) + 2, dtype=torch.long)  # bodies without a class: robot
    remap[0] = 0
    for i, b in enumerate(kept):
        remap[b + 2] = i + 2
    y = remap[y]
    if len(x) > config.max_samples:
        chosen = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
        x, y = x[chosen[: config.max_samples]], y[chosen[: config.max_samples]]
    weight, bias = train_softmax(x, y, len(kept) + 2)
    return PartModel(weight, bias, tuple(body_names[b] for b in kept), episodes)


def correct_view(
    scene: Scene,
    view: View,
    steps: list[int],
    fine: torch.Tensor,
    model: PartModel,
    body_names: tuple[str, ...],
    config: PartsConfig,
) -> Correction:
    """The episode's correction for `view` from its frames' features (module doc, steps 2-4)."""

    return correct_from_probabilities(
        scene, view, steps, probabilities(fine, model), model, body_names, config
    )


def probabilities(fine: torch.Tensor, model: PartModel) -> torch.Tensor:
    """Class probabilities per cell [S, gh, gw, C] of upsampled descriptors [S, gh, gw, 384]."""

    weight, bias = model.weight.to(fine), model.bias.to(fine)
    return torch.softmax(fine @ weight + bias, -1)


def batch_probabilities(
    images: list[torch.Tensor], model: PartModel, config: PartsConfig, device: str
) -> list[torch.Tensor]:
    """Class probabilities (CPU, float32) for several episodes' frames ([S_i, 3, H, W] uint8,
    one size) in one DINO pass on `device`: features, ×`factor` upsampling and the classifier
    all on the device, so only the small probability maps come back."""

    from r4r.checks.features import extract, upsampled

    found = extract(torch.cat(images), config.long_side, device, batch=64)
    prob = probabilities(upsampled(found, config.factor), model).float().cpu()
    return list(torch.split(prob, [len(i) for i in images]))


def correct_from_probabilities(
    scene: Scene,
    view: View,
    steps: list[int],
    prob: torch.Tensor,
    model: PartModel,
    body_names: tuple[str, ...],
    config: PartsConfig,
) -> Correction:
    """`correct_view` from the class probabilities [S, gh, gw, C] (`probabilities`)."""

    classes = model.classes(body_names)
    gh, gw = prob.shape[1:3]
    w = view.size[0]
    cell = w / gw
    radius = round(config.radius * w / cell)
    rows, pts, px, wts = [], [], [], []
    for i, t in enumerate(steps):
        wc = np.linalg.inv(view.camera_from_world[t])
        cover, cents = body_maps(scene, view, t, (gh, gw), view.camera_from_world[t])
        probs = {b: prob[i, :, :, classes[b]] for b in cover if b in classes}
        for b, (dx, dy, weight) in body_offsets(probs, cover, radius, config.min_cells).items():
            uv = project(view, t, cents[b][None], 1.0)[0]
            rows.append(t)
            pts.append(wc[:3, :3] @ cents[b] + wc[:3, 3])
            px.append(uv + np.array([dx, dy]) * cell)
            wts.append(weight)
    frames = len(set(rows))
    if len(rows) < max(config.min_parts, 6):
        return Correction(np.eye(4), 0.0, len(rows), frames, False, f"too few parts ({len(rows)})")
    steps_arr = np.array(rows)
    wcs = np.linalg.inv(view.camera_from_world[steps_arr])
    weights = np.array(wts) / max(wts)
    prior = (math.radians(config.rotation_prior), config.translation_prior)
    matrix = refine(view, steps_arr, wcs, np.array(pts), np.array(px), weights, cell, prior)
    degrees, applied, reason = gate(matrix, len(rows), frames, config)
    return Correction(matrix, degrees, len(rows), frames, applied, reason)


def rotated_cameras(
    table: pa.Table,
    camera: str,
    matrices: dict[int, np.ndarray],
    carried: tuple[str, ...] = (),
) -> pa.Table:
    """A shard's frame table with `camera`'s pose column (spec layout, episode frame) moved to
    `pose · E` on the rows of each episode in `matrices` (episode -> E).

    `carried`: other cameras rigid on the same link (AgiBot G1's head fisheyes beside
    top_head), moved with it: per frame `W = pose · E · pose⁻¹` (the head turned about the
    corrected camera's centre), each carried camera's pose to `W · pose`. The correction
    measures how far the head sits from where its kinematics put it, which every camera on the
    head shares."""

    if carried and matrices:
        table = _carried(table, camera, matrices, carried)

    import pyarrow as pa

    from r4r.output import _vectors, pose_matrix, pose_vector

    if not matrices:
        return table
    name = f"observation.camera.{camera}.pose"
    column = table.column(name).combine_chunks()
    poses = torch.from_numpy(
        np.asarray(column.flatten().to_numpy(zero_copy_only=False), np.float64).reshape(-1, 7)
    )
    episodes = np.asarray(table.column("episode_index").to_numpy())
    moved = poses.clone()
    for episode, matrix in matrices.items():
        rows = torch.from_numpy(np.flatnonzero(episodes == episode))
        if len(rows):
            moved[rows] = pose_vector(pose_matrix(poses[rows]) @ torch.from_numpy(matrix))
    finite = torch.isfinite(poses).all(1)
    moved[~finite] = poses[~finite]
    out = _vectors(moved)
    return table.set_column(table.schema.get_field_index(name), pa.field(name, out.type), out)


def _carried(
    table: pa.Table, camera: str, matrices: dict[int, np.ndarray], carried: tuple[str, ...]
) -> pa.Table:
    """`table` with each camera of `carried` moved by `camera`'s correction (`rotated_cameras`),
    `camera` itself unchanged."""

    import pyarrow as pa

    from r4r.output import _vectors, pose_matrix, pose_vector

    def poses(name: str) -> torch.Tensor:
        column = table.column(name).combine_chunks()
        flat = np.asarray(column.flatten().to_numpy(zero_copy_only=False), np.float64)
        return torch.from_numpy(flat.reshape(-1, 7))

    reference = pose_matrix(poses(f"observation.camera.{camera}.pose"))
    episodes = np.asarray(table.column("episode_index").to_numpy())
    world = torch.eye(4, dtype=torch.float64).repeat(len(reference), 1, 1)
    for episode, matrix in matrices.items():
        rows = torch.from_numpy(np.flatnonzero(episodes == episode))
        if len(rows):
            moved = reference[rows] @ torch.from_numpy(matrix)
            world[rows] = moved @ torch.linalg.inv(reference[rows])
    world[~torch.isfinite(world).all(-1).all(-1)] = torch.eye(4, dtype=torch.float64)
    for other in carried:
        name = f"observation.camera.{other}.pose"
        if name not in table.column_names:
            continue
        before = poses(name)
        moved = pose_vector(world @ pose_matrix(before))
        finite = torch.isfinite(before).all(1)
        moved[~finite] = before[~finite]
        out = _vectors(moved)
        table = table.set_column(table.schema.get_field_index(name), pa.field(name, out.type), out)
    return table
