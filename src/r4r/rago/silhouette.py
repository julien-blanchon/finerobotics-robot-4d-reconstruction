"""A static camera of one setup fitted to the robot's silhouette, on the CPU.

Some static cameras are re-placed between setups (source repos, stations, sessions) where
scene matches, neighbour seeds and transferred points cannot pin them. On a static camera the
robot is the main thing that moves, so its mask comes free from background subtraction, and
the description's surface, posed by the recorded joints, must cover it. The only place robot
meshes enter a solve; everything else stays mesh-free.

1. Frames: per sampled episode, `frames` evenly spaced frames; their per-pixel median is the
   episode's background. Its `rest` frame (joints nearest their median) is the robot the
   background shows.
2. Masks: a frame's CIELAB distance to the background above `threshold`, opened and closed.
   Foreground is where the robot is now and where it rests in the background (its ghost),
   plus held objects, cables, shadows and people.
3. Model: points sampled on the description's surfaces (area-weighted), posed by forward
   kinematics at each frame (`X = W_b(q_t) · x`) and at rest. A point that moved more than
   `moved` from its resting place must be on the mask; one that did not is background.
4. Loss over a setup's frames, `ρ(r) = r² / (1 + r²)` with `r = d / σ` (Geman-McClure: bounded,
   so masks' clutter and occluded parts cost at most 1 each):
   - each moved point to the mask: `d` its pixel's distance to the mask (distance transform);
   - each mask pixel (a sample) to the nearest projected point, now or at rest.
   Finger points count `finger_weight` (opening and held objects are uncertain). Points of
   `exclude` bodies (an uncertain gripper) explain mask pixels but need not lie on the mask.
5. Fit: Adam on the camera's rotation, centre (and log focal when free) from every start
   (seeds × perturbations) at once, σ annealed through `sigmas`; the lowest loss wins. With
   `free_body` (a second arm's base), a rigid correction of that body's subtree in the world
   is fitted too, under a Gaussian prior (`prior_body_position`, `prior_body_deg`). With
   `free_tool` (a gripper whose distance from the flange differs per setup: an adapter or a
   camera housing mounted or not), that body's subtree slides along the body's own z by one
   offset per setup (bounded by `max_tool`, Gaussian prior `prior_tool`).
6. Score, on frames of other episodes than the fit's: the share of moved points inside the
   mask (`precision`) and the IoU of the drawn robot (now ∪ rest) with the mask. Low scores
   flag a setup whose camera is still wrong.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from einops import einsum, rearrange, repeat

from r4r.data.episode import spread_steps, usable_steps
from r4r.geometry import se3

from . import virtual

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import mujoco
    from torch import Tensor

    from r4r.types import RGB, UV, XYZ, Mat4x4

    from .robot import BodyMount, CameraMount, Robot


# A frame is a candidate when this share of the robot's points moved from rest, and its mask
# covers less than this share of the image (more is a lighting change)
MOVED_SHARE = 0.2
MAX_AREA = 0.4
# A point explains mask pixels when its weight (moved share × finger weight) exceeds this
EXPLAINS = 0.05
# A robot mask covering less of the image than this is empty (segmentation)
MIN_ROBOT = 0.005
# Mask values (0-255) above this are the robot: binary masks hold 0/255, soft ones (`segment
# --soft`) the robot probability ×255; soft pixels above the floor are sampled ∝ probability
ROBOT, SOFT_FLOOR = 127, 25
# Joint values beyond this (rad or m) are corrupt state rows (robomind2 agilex: −292.66)
CORRUPT = 10.0


@dataclass(frozen=True, slots=True, kw_only=True)
class SilhouetteConfig:
    # Frames decoded per episode (background median, candidates) and kept per episode
    frames: int = 40
    kept: int = 3
    # Mask: CIELAB distance to the background, opening and closing kernels (pixels)
    threshold: float = 20.0
    open_px: int = 3
    close_px: int = 7
    # Surface points per body (area-weighted samples) and mask pixels sampled per frame
    points: int = 150
    samples: int = 300
    # A point moved this far from its resting place (m) counts fully as foreground
    moved: float = 0.04
    finger_weight: float = 0.3
    # Weight of the mask-to-model term against the model-to-mask one
    coverage_weight: float = 0.5
    # Robust scale schedule (pixels) and Adam steps per scale; learning rates (rad, m, log f)
    sigmas: tuple[float, ...] = (40.0, 20.0, 10.0, 5.0)
    steps: int = 60
    # Every start runs the first `coarse` scales; the `keep` best run the rest
    coarse: int = 2
    keep: int = 3
    # Surface points per body that explain mask pixels (a subset: the nearest-point search)
    explainers: int = 20
    lr_rotation: float = 0.01
    lr_position: float = 0.01
    lr_focal: float = 0.01
    # Gaussian prior on the camera's departure from its seed (m, degrees) and its weight
    # against the bounded loss (module doc, step 5)
    prior_position: float = 0.3
    prior_orientation_deg: float = 20.0
    prior_weight: float = 0.05
    # Starts per seed: perturbations of the seed's orientation (degrees) and position (m)
    turn_deg: float = 10.0
    shift: float = 0.1
    # Score: a moved point within this many pixels of the mask is inside it; a setup passes
    # with at least these held-out precision and IoU
    inside_px: float = 3.0
    pass_precision: float = 0.7
    pass_iou: float = 0.5
    # An arm is seen in a frame when this share of its finger points lands on the mask; a setup
    # passes only if its frames show two arms, or one arm spread over this share of the
    # image diagonal
    arm_visible: float = 0.5
    pass_spread: float = 0.25
    # The episodes' own cameras (each refined alone) must lie within this median distance (m)
    # of the setup's: clicks against it gave AUC 0.85 (lane02) / 0.65 (5b28), against 0.43
    # for IoU, 0.54-0.72 for two disjoint halves' agreement
    pass_scatter: float = 0.03
    # The same limit in pixels (when > 0, used instead of `pass_scatter`): the median
    # displacement of the drawn robot between each episode's camera and the setup's. For far
    # cameras, whose single-episode refits move mostly along the view axis (little in the image)
    pass_scatter_px: float = 0.0
    # Bodies (regex on names) left out of the model-to-mask term: their points still explain
    # mask pixels (a gripper whose real shape differs from the drawn one)
    exclude: str = ""
    # A body (name) whose subtree moves rigidly with a fitted correction (a second arm's base
    # re-placed per setup), its prior (m, degrees) and learning rates
    free_body: str = ""
    prior_body_position: float = 0.15
    prior_body_deg: float = 15.0
    # Weight of the body and tool priors (kept when the camera's departure prior is off, as for
    # seedless `grid` starts)
    prior_body_weight: float = 0.05
    lr_body: float = 0.002
    # A body (name) whose subtree slides along the body's own z by a fitted offset per setup
    # (a gripper's distance from the flange), the offset's bound and prior (m), learning rate
    free_tool: str = ""
    max_tool: float = 0.08
    prior_tool: float = 0.2
    lr_tool: float = 0.05


@dataclass(frozen=True, slots=True)
class Views:
    """A setup's frames prepared for the fit: per frame `F` the posed surface points now and at
    rest [F, N, 3], each point's weight (moved, finger), the mask's distance transform [F, H, W]
    (pixels to the nearest mask pixel), sampled mask pixels [F, M, 2] and the masks;
    `explains`: each point's weight as an explainer of mask pixels (`weight` before `exclude`)."""

    now: Tensor[[int, int, *XYZ]]
    rest: Tensor[[int, int, *XYZ]]
    weight: Tensor[[int, int]]
    distance: Tensor[[int, int, int]]
    samples: Tensor[[int, int, *UV]]
    masks: np.ndarray
    explains: Tensor[[int, int]]
    # Points of the `free_body` subtree and the pivot its correction turns about; None: none
    free: Tensor[[int]] | None = None
    pivot: Tensor[[*XYZ]] | None = None
    # Points of the `free_tool` subtree and its body's z axis per frame, now and at rest
    # [F, 3]; None: none
    tool: Tensor[[int]] | None = None
    axis_now: Tensor[[int, *XYZ]] | None = None
    axis_rest: Tensor[[int, *XYZ]] | None = None


@dataclass(frozen=True, slots=True)
class SilhouetteFit:
    """The fitted `base_from_camera`, focal (pixels) and loss, and the start it came from."""

    pose: Tensor[[*Mat4x4]]
    focal: float
    loss: float
    start: int
    # The `free_body` subtree's correction in the world (`X' = body @ X`); None: not fitted
    body: Tensor[[*Mat4x4]] | None = None
    # The `free_tool` subtree's offset along its body's z (m); None: not fitted
    tool: float | None = None


# Bodies whose names match are fingers (down-weighted, and what `arms_seen` counts)
# Then: Trossen WXAI jaws (`*_gripper_left/right`), i2rt YAM jaws (`*_tip_left/right`), the
# SO-100 / SO-101 moving jaw (`*_moving_jaw_so100_v1_link`, `*_moving_jaw_so101_v1_link`)
FINGERS = (
    r"link7$|link8$|finger|_gripper_(left|right)$|_tip_(left|right)$|moving_jaw_so10[01]_v1_link$"
)


def surface_points(
    model: mujoco.MjModel, count: int, fingers: str = FINGERS, exclude: str = ""
) -> tuple[Tensor[[int]], Tensor[[int, *XYZ]], Tensor[[int]], Tensor[[int]]]:
    """`count` points per body on its drawn surfaces (`viz.overlay.surfaces`), area-weighted:
    each point's body, its position in the body frame, whether the body is a finger and
    whether its name matches `exclude` (empty: none)."""

    import re

    from r4r.viz.overlay import surfaces

    by_body: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for body, vertices, faces in surfaces(model):
        by_body.setdefault(body, []).append((vertices, faces))
    rng = np.random.default_rng(0)
    bodies, points, finger, excluded = [], [], [], []
    for body, parts in sorted(by_body.items()):
        triangles = np.concatenate([v[f] for v, f in parts])  # [faces, 3 corners, 3]
        area = np.linalg.norm(
            np.cross(*(triangles[:, 1:] - triangles[:, :1]).transpose(1, 0, 2)), axis=-1
        )
        if area.sum() <= 0:
            continue
        chosen = rng.choice(len(triangles), count, p=area / area.sum())
        a, b = rng.random((2, count, 1))
        flip = a + b > 1
        a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
        corner = triangles[chosen]
        points.append(
            corner[:, 0] + a * (corner[:, 1] - corner[:, 0]) + b * (corner[:, 2] - corner[:, 0])
        )
        bodies.append(np.full(count, body))
        name = model.body(body).name
        finger.append(np.full(count, bool(re.search(fingers, name))))
        excluded.append(np.full(count, bool(exclude) and bool(re.search(exclude, name))))
    return (
        torch.from_numpy(np.concatenate(bodies)),
        torch.from_numpy(np.concatenate(points)),
        torch.from_numpy(np.concatenate(finger)),
        torch.from_numpy(np.concatenate(excluded)),
    )


def background(frames: Tensor[[int, *RGB, int, int]]) -> np.ndarray:
    """The per-pixel median of uint8 frames [T, 3, H, W] -> [H, W, 3] uint8 (RGB)."""

    return np.median(rearrange(frames, "t c h w -> t h w c").numpy(), 0).astype(np.uint8)


def change_mask(frame: np.ndarray, back: np.ndarray, config: SilhouetteConfig) -> np.ndarray:
    """Pixels that differ from the background: CIELAB distance above `threshold`, opened and
    closed; [H, W] uint8 (255 foreground)."""

    # Auto exposure and white balance change between frames: the background scaled per
    # channel to the frame's median brightness first
    gain = np.median(frame.reshape(-1, 3), 0) / np.maximum(np.median(back.reshape(-1, 3), 0), 1)
    scaled = np.clip(back * gain, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(frame, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_back = cv2.cvtColor(scaled, cv2.COLOR_RGB2LAB).astype(np.float32)
    mask = (np.linalg.norm(lab - lab_back, axis=-1) > config.threshold).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((config.open_px,) * 2, np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((config.close_px,) * 2, np.uint8))


def rest_frame(qpos: Tensor[[int, int]]) -> int:
    """The frame whose joints are nearest their per-joint median: the robot the background
    (per-pixel median of the frames) mostly shows."""

    median = qpos.median(0).values
    return int((qpos - median).abs().sum(-1).argmin())


def posed(
    world_from_body: Tensor[[int, int, *Mat4x4]], body: Tensor[[int]], local: Tensor[[int, *XYZ]]
) -> Tensor[[int, int, *XYZ]]:
    """Surface points `X = W_b(q_t) · x` per frame [T, N, 3]."""

    pose = world_from_body[:, body]  # [T, N, 4, 4]
    return einsum(pose[..., :3, :3], local, "t n i j, n j -> t n i") + pose[..., :3, 3]


def views(
    now: Tensor[[int, int, *XYZ]],
    rest: Tensor[[int, int, *XYZ]],
    finger: Tensor[[int]],
    masks: Sequence[np.ndarray],
    config: SilhouetteConfig,
    segmented: bool = False,
    excluded: Tensor[[int]] | None = None,
    free: Tensor[[int]] | None = None,
    tool: tuple[Tensor[[int]], Tensor[[int, *XYZ]], Tensor[[int, *XYZ]]] | None = None,
) -> Views:
    """`Views` from posed points now and at rest and each frame's mask. `segmented`: the masks
    show the robot itself (a segmentation model), not what changed: every point must be on
    them, moved or not. `excluded` points only explain mask pixels. `tool`: the `free_tool`
    subtree's points and its body's z axis per frame now and at rest."""

    moved = torch.linalg.norm(now - rest, dim=-1) / config.moved
    if segmented:
        moved = torch.ones_like(moved)
    explains = moved.clamp(max=1.0) * torch.where(finger, config.finger_weight, 1.0)
    weight = explains if excluded is None else explains * ~excluded
    distance, samples = [], []
    rng = np.random.default_rng(0)
    for mask in masks:
        # An empty mask has no zero to measure from (OpenCV returns ~1e38): cap at the image
        far = float(max(mask.shape))
        robot = np.where(mask > ROBOT, 255, 0).astype(np.uint8)
        distance.append(np.minimum(cv2.distanceTransform(255 - robot, cv2.DIST_L2, 5), far))
        # A soft mask (segmentation probability ×255): pixels sampled in proportion to it
        soft = bool(((mask > 0) & (mask < 255)).any())
        ys, xs = np.nonzero(mask > SOFT_FLOOR if soft else mask)
        if len(xs) == 0:
            samples.append(np.full((config.samples, 2), np.nan))
            continue
        if soft:
            p = mask[ys, xs].astype(np.float64)
            pick = rng.choice(len(xs), config.samples, p=p / p.sum())
        else:
            pick = rng.choice(len(xs), config.samples, replace=len(xs) < config.samples)
        samples.append(np.stack([xs[pick], ys[pick]], -1).astype(np.float64))
    # float32: the fit's precision is pixels
    return Views(
        now.float(),
        rest.float(),
        weight.float(),
        torch.from_numpy(np.stack(distance)).float(),
        torch.from_numpy(np.stack(samples)).float(),
        np.stack(masks),
        explains.float(),
        free,
        None
        if free is None or not bool(free.any())
        else now[:, free].reshape(-1, 3).mean(0).float(),
        *((None, None, None) if tool is None else (tool[0], tool[1].float(), tool[2].float())),
    )


def project(
    rotation: Tensor[[int, 3, 3]],
    centre: Tensor[[int, *XYZ]],
    focal: Tensor[[int]],
    size: tuple[int, int],
    points: Tensor[[int, int, *XYZ]],
) -> tuple[Tensor[[int, int, int, *UV]], Tensor[[int, int, int]]]:
    """Pixels of points [F, N, 3] in each camera `S` (`world_from_camera` rotation, centre,
    focal; principal point at the image centre): [S, F, N, 2] and whether in front."""

    height, width = size
    if points.dim() == 3:
        points = points[None]
    local = einsum(rotation, points - centre[:, None, None], "s j i, s f n j -> s f n i")
    depth = local[..., 2]
    xy = local[..., :2] / depth.clamp(min=1e-3)[..., None]
    centre_px = torch.tensor([(width - 1) / 2, (height - 1) / 2], dtype=points.dtype)
    return focal[:, None, None, None] * xy + centre_px, depth > 0.05


def _rho(distance: Tensor, sigma: float) -> Tensor:
    r = (distance / sigma) ** 2
    return r / (1 + r)


def loss(
    data: Views,
    rotation: Tensor[[int, 3, 3]],
    centre: Tensor[[int, *XYZ]],
    focal: Tensor[[int]],
    sigma: float,
    config: SilhouetteConfig,
    body: tuple[Tensor[[int, 3]], Tensor[[int, 3]]] | None = None,
    tool: Tensor[[int]] | None = None,
) -> Tensor[[int]]:
    """Per camera `S`: weighted mean of moved points' robust distance to the mask, plus
    `coverage_weight` × mean of mask samples' robust distance to the robot (now or at rest).
    `body`: per camera the `free_body` subtree's turn and move about `data.pivot`; `tool`:
    per camera the `free_tool` subtree's offset along its body's z (m)."""

    _frames, height, width = data.distance.shape
    step = max(config.points // config.explainers, 1)
    now, rest = corrected(data, data.now, body), corrected(data, data.rest[:, ::step], body, step)
    now = extended(data, now, tool, data.axis_now)
    rest = extended(data, rest, tool, data.axis_rest, step)
    uv, front = project(rotation, centre, focal, (height, width), now)
    grid = torch.stack([uv[..., 0] / (width - 1), uv[..., 1] / (height - 1)], -1) * 2 - 1
    count = len(rotation)
    # Every camera's points in one lookup per frame (no copy of the distance maps)
    sampled = torch.nn.functional.grid_sample(
        data.distance[:, None],
        rearrange(grid, "s f n uv -> f (s n) 1 uv"),
        padding_mode="border",
        align_corners=True,
    )
    distance = rearrange(sampled, "f 1 (s n) 1 -> s f n", s=count)
    inside = (grid.abs() <= 1).all(-1) & front
    weight = data.weight[None] * inside
    # Points outside the image say nothing (the mask ends at the border)
    precision = (_rho(distance, sigma) * weight).sum((1, 2)) / weight.sum((1, 2)).clamp(min=1)

    # Only points that moved explain a change (a static body near the camera would explain
    # anything): where they are now and where the background shows them
    rest_uv, rest_front = project(rotation, centre, focal, (height, width), rest)
    explain = torch.cat([uv[:, :, ::step], rest_uv], 2)
    moving = (data.explains[:, ::step] > EXPLAINS)[None]
    valid = torch.cat([front[:, :, ::step] & moving, rest_front & moving], 2)
    samples = data.samples[None].expand(count, -1, -1, -1)
    with torch.no_grad():
        gap = torch.cdist(samples.nan_to_num(-1e4), explain)  # [S, F, M, 2N]
        gap = gap.masked_fill(~valid[:, :, None], math.inf)
        nearest = gap.argmin(-1)
    chosen = torch.gather(explain, 2, repeat(nearest, "s f m -> s f m uv", uv=2))
    near = torch.linalg.norm(samples - chosen, dim=-1)
    known = ~samples[..., 0].isnan() & valid.any(-1)[..., None]
    coverage = (_rho(near.nan_to_num(0.0), sigma) * known).sum((1, 2)) / known.sum((1, 2)).clamp(
        min=1
    )
    return precision + config.coverage_weight * coverage


def corrected(
    data: Views,
    points: Tensor[[int, int, *XYZ]],
    body: tuple[Tensor[[int, 3]], Tensor[[int, 3]]] | None,
    step: int = 1,
) -> Tensor:
    """`points` [F, N/step, 3] with the `free_body` subtree turned by `exp(ω)` about the pivot
    and moved by `t`, per camera [S, F, N/step, 3]; unchanged [F, N/step, 3] without a body."""

    if body is None or data.free is None or data.pivot is None:
        return points
    turn, move = body
    pivot = data.pivot.to(points)
    rotation = se3.so3_exp(turn)  # [S, 3, 3]
    moved = (
        einsum(rotation, points[None] - pivot, "s i j, s f n j -> s f n i")
        + pivot
        + move[:, None, None]
    )
    free = data.free[::step].to(points.device)[None, None, :, None]
    return torch.where(free, moved, points[None].expand_as(moved))


def extended(
    data: Views,
    points: Tensor,
    tool: Tensor[[int]] | None,
    axis: Tensor[[int, *XYZ]] | None,
    step: int = 1,
) -> Tensor:
    """`points` ([F, N/step, 3] or per camera [S, F, N/step, 3]) with the `free_tool` subtree
    slid by each camera's offset `tool` [S] along its body's z `axis` [F, 3]: per camera
    [S, F, N/step, 3]; unchanged without a tool."""

    if tool is None or data.tool is None or axis is None:
        return points
    if points.dim() == 3:
        points = points[None].expand(len(tool), -1, -1, -1)
    moved = points + tool.to(points)[:, None, None, None] * axis.to(points)[None, :, None, :]
    on = data.tool[::step].to(points.device)[None, None, :, None]
    return torch.where(on, moved, points)


def body_correction(turn: Tensor[[3]], move: Tensor[[3]], pivot: Tensor[[*XYZ]]) -> Tensor:
    """The world correction `[[R, p + t − R p]]` of a turn and move about `pivot`."""

    rotation = se3.so3_exp(turn.double())
    pivot = pivot.double()
    return se3.from_rotation_translation(rotation, pivot + move.double() - rotation @ pivot)


def mirrored(
    seeds: Sequence[tuple[Tensor[[*Mat4x4]], float]], centre: Tensor[[*XYZ]]
) -> list[tuple[Tensor[[*Mat4x4]], float]]:
    """Each seed and its mirror across the table: the camera turned by 180 deg about the vertical
    (world z) through `centre` (the robot's middle). A static camera re-placed between setups
    may face the robot from the other side; a seed on the wrong side does not get there."""

    turn = torch.eye(4, dtype=torch.float64)
    turn[0, 0] = turn[1, 1] = -1.0
    centre = centre.double()
    shift = torch.eye(4, dtype=torch.float64)
    shift[:3, 3] = centre
    back = torch.eye(4, dtype=torch.float64)
    back[:3, 3] = -centre
    flip = shift @ turn @ back
    return [s for pose, focal in seeds for s in ((pose, focal), (flip @ pose.double(), focal))]


def starts(
    seeds: Sequence[tuple[Tensor[[*Mat4x4]], float]], config: SilhouetteConfig
) -> tuple[Tensor[[int, 3, 3]], Tensor[[int, *XYZ]], Tensor[[int]], Tensor[[int]]]:
    """Each seed (pose, focal) and its perturbations: turned by ±`turn_deg` about the camera's
    x and y axes, moved by ±`shift` along its optical axis; and each start's seed (the index of
    its unperturbed start)."""

    rotations, centres, focals, seed = [], [], [], []
    turn = math.radians(config.turn_deg)
    offsets = [(0.0, 0.0, 0.0)] + [
        (sx * turn, sy * turn, 0.0) for sx in (-1, 0, 1) for sy in (-1, 0, 1) if sx or sy
    ]
    for pose, focal in seeds:
        first = len(rotations)
        for ox, oy, _ in offsets:
            for depth in (0.0, -config.shift, config.shift) if ox == oy == 0 else (0.0,):
                turned = pose[:3, :3] @ se3.so3_exp(torch.tensor([ox, oy, 0.0], dtype=pose.dtype))
                rotations.append(turned)
                centres.append(pose[:3, 3] + depth * pose[:3, 2])
                focals.append(focal)
                seed.append(first)
    return (
        torch.stack(rotations),
        torch.stack(centres),
        torch.tensor(focals, dtype=torch.float64),
        torch.tensor(seed),
    )


# Starts descended together through the coarse scales (memory: starts × frames × points)
CHUNK = 64


def grid(
    centre: Tensor[[*XYZ]], focal: float, count: int, seed: int = 0
) -> list[tuple[Tensor[[*Mat4x4]], float]]:
    """`count` seedless starts: cameras 0.5-3 m from the robot's middle `centre`, all around it
    and 10-80 deg above it (world z up), each looking at a point within 15 cm of the centre
    (the robot in view), no roll. For a setup with no usable seed (one arm in view, a mirrored
    placement, a camera re-placed every recording)."""

    rng = np.random.default_rng(seed)
    out = []
    centre = centre.double()
    for _ in range(count):
        distance = rng.uniform(0.5, 3.0)
        azimuth = rng.uniform(0, 2 * math.pi)
        elevation = math.radians(rng.uniform(10, 80))
        offset = torch.tensor(
            [
                math.cos(elevation) * math.cos(azimuth),
                math.cos(elevation) * math.sin(azimuth),
                math.sin(elevation),
            ],
            dtype=torch.float64,
        )
        position = centre + distance * offset
        target = centre + torch.from_numpy(rng.uniform(-0.15, 0.15, 3))
        z = (target - position) / torch.linalg.norm(target - position)
        x = torch.linalg.cross(z, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64))
        x = x / torch.linalg.norm(x)
        y = torch.linalg.cross(z, x)
        out.append((se3.from_rotation_translation(torch.stack([x, y, z], 1), position), focal))
    return out


def fit(
    data: Views,
    seeds: Sequence[tuple[Tensor[[*Mat4x4]], float]],
    free_focal: bool,
    config: SilhouetteConfig,
    perturb: bool = True,
) -> SilhouetteFit:
    """The camera from every start at once through the coarse scales (in chunks of `CHUNK`
    starts), then the `keep` best through the fine ones (module doc, step 5). `perturb`: each
    seed also turned and moved (`starts`); off for dense seedless starts (`grid`)."""

    if perturb:
        rotation, centre, focal, seed = starts(seeds, config)
    else:
        rotation = torch.stack([p[:3, :3] for p, _ in seeds])
        centre = torch.stack([p[:3, 3] for p, _ in seeds])
        focal = torch.tensor([f for _, f in seeds], dtype=torch.float64)
        seed = torch.arange(len(seeds))
    rotation, centre, focal = rotation.to(data.now), centre.to(data.now), focal.to(data.now)
    anchor = (rotation[seed], centre[seed])  # each start's unperturbed seed
    coarse, fine = config.sigmas[: config.coarse], config.sigmas[config.coarse :]
    parts = [
        _descend(
            data,
            rotation[i : i + CHUNK],
            centre[i : i + CHUNK],
            focal[i : i + CHUNK],
            (anchor[0][i : i + CHUNK], anchor[1][i : i + CHUNK]),
            coarse,
            free_focal,
            config,
        )
        for i in range(0, len(rotation), CHUNK)
    ]
    rotation = torch.cat([p[0] for p in parts])
    centre = torch.cat([p[1] for p in parts])
    focal = torch.cat([p[2] for p in parts])
    losses = torch.cat([p[3] for p in parts])
    body = (
        None
        if parts[0][4] is None
        else (torch.cat([p[4][0] for p in parts]), torch.cat([p[4][1] for p in parts]))
    )
    tool = None if parts[0][5] is None else torch.cat([p[5] for p in parts])
    best = torch.argsort(losses)[: config.keep]
    rotation, centre, focal, losses, body, tool = _descend(
        data,
        rotation[best],
        centre[best],
        focal[best],
        (anchor[0][best], anchor[1][best]),
        fine,
        free_focal,
        config,
        None if body is None else (body[0][best], body[1][best]),
        None if tool is None else tool[best],
    )
    winner = int(losses.argmin())
    pose = se3.from_rotation_translation(rotation[winner], centre[winner]).double()
    correction = None
    if body is not None and data.pivot is not None:
        correction = body_correction(body[0][winner], body[1][winner], data.pivot)
    return SilhouetteFit(
        pose,
        float(focal[winner]),
        float(losses[winner]),
        int(best[winner]),
        correction,
        None if tool is None else float(tool[winner]),
    )


def refine(
    data: Views, start: SilhouetteFit, config: SilhouetteConfig, hold_body: bool = False
) -> SilhouetteFit:
    """The fine scales only, from one camera (`start`): the pooled camera of a setup from
    a half's fit, or one episode's camera. `hold_body`: the start's `free_body` correction
    stays as it is (an episode's own camera under the setup's second-arm base). A fitted tool
    offset is held at the start's."""

    pose = start.pose.to(data.now)
    rotation, centre = pose[None, :3, :3], pose[None, :3, 3]
    focal = torch.tensor([start.focal]).to(data.now)
    fine = config.sigmas[config.coarse :]
    # A fitted `free_body` correction is the start too (from zero, the camera would absorb it)
    body0 = None
    if start.body is not None and data.pivot is not None:
        turn = se3.so3_log(start.body[:3, :3].double())
        pivot = data.pivot.double()
        move = start.body[:3, 3].double() - pivot + start.body[:3, :3].double() @ pivot
        body0 = (turn[None].to(data.now), move[None].to(data.now))
    tool = None if start.tool is None else torch.tensor([start.tool]).to(data.now)
    rotation, centre, focal, losses, body, _ = _descend(
        data,
        rotation,
        centre,
        focal,
        (rotation, centre),
        fine,
        False,
        config,
        body0,
        tool,
        False,
        hold_body,
    )
    pose = se3.from_rotation_translation(rotation[0], centre[0]).double()
    correction = None
    if body is not None and data.pivot is not None:
        correction = body_correction(body[0][0], body[1][0], data.pivot)
    return SilhouetteFit(
        pose, float(focal[0]), float(losses[0]), start.start, correction, start.tool
    )


def scatter(
    episodes: Sequence[EpisodeFrames], fit: SilhouetteFit, config: SilhouetteConfig
) -> float:
    """The median distance (m) from a setup's camera to each episode's own camera (refined
    alone from it). A setup whose episodes show one placement and pin it lands them close; a
    setup that mixes placements, or whose frames leave the camera loose, spreads them."""

    return scatters(episodes, fit, config)[0]


def scatters(
    episodes: Sequence[EpisodeFrames], fit: SilhouetteFit, config: SilhouetteConfig
) -> tuple[float, float, float]:
    """`scatter` in metres and in pixels: per episode, its own camera (refined alone from the
    setup's) against the setup's, as the centre distance, as the median displacement of the
    episode's drawn robot (surface points, `free_body` corrected) between the two images, and
    as that displacement over the finger points only (the fingertips the clicks measure)."""

    metres, pixels, tips = [], [], []
    for episode in episodes:
        data = stacked([episode], config)
        # The setup's second-arm base held: refitting it per episode lets the camera wander
        own = refine(data, fit, config, hold_body=True)
        metres.append(agreement(own.pose, fit.pose)[0])
        points = with_body(episode, fit.body).now.reshape(1, -1, 3)
        height, width = episode.masks[0].shape[:2]
        uv, front = [], []
        for pose in (fit.pose, own.pose):
            camera = pose.to(points)
            p, f = project(
                camera[None, :3, :3],
                camera[None, :3, 3],
                torch.tensor([fit.focal]).to(points),
                (height, width),
                points,
            )
            uv.append(p[0, 0])
            front.append(f[0, 0])
        both = front[0] & front[1]
        inside = both & (uv[0][:, 0] >= 0) & (uv[0][:, 0] < width)
        inside &= (uv[0][:, 1] >= 0) & (uv[0][:, 1] < height)
        moved = torch.linalg.norm(uv[1] - uv[0], dim=-1)
        if bool(inside.any()):
            pixels.append(float(moved[inside].median()))
        finger = inside & episode.finger.to(inside.device).repeat(len(episode.now))
        if bool(finger.any()):
            tips.append(float(moved[finger].median()))

    def median(values: list[float]) -> float:
        return float(np.median(values)) if values else math.inf

    return median(metres), median(pixels), median(tips)


def agreement(a: Tensor[[*Mat4x4]], b: Tensor[[*Mat4x4]]) -> tuple[float, float]:
    """How far two fits of one camera are apart: centre distance (m) and rotation (degrees).
    Two disjoint samples of a setup's episodes that agree pin its camera; a setup that mixes
    placements, or whose frames leave the camera loose, does not."""

    moved = float(torch.linalg.norm(a[:3, 3] - b[:3, 3]))
    turned = math.degrees(float(se3.so3_log(a[:3, :3].mT @ b[:3, :3]).norm()))
    return moved, turned


def _slide(
    data: Views,
    focal0: Tensor[[int]],
    tool0: Tensor[[int]] | None,
    fit: bool,
    config: SilhouetteConfig,
) -> Tensor[[int]] | None:
    """The `free_tool` offsets' free variables `u` (the offset is `max_tool · tanh(u)`: bounded),
    from `tool0` (zero without), trainable when `fit`; None without a tool."""

    if data.tool is None:
        return None
    start = torch.zeros_like(focal0) if tool0 is None else tool0.to(focal0)
    ratio = (start / config.max_tool).clamp(-0.999, 0.999)
    return torch.atanh(ratio).detach().clone().requires_grad_(fit)


def _body_params(
    data: Views,
    centre0: Tensor[[int, *XYZ]],
    body0: tuple[Tensor[[int, 3]], Tensor[[int, 3]]] | None,
    hold_body: bool,
) -> tuple[Tensor[[int, 3]], Tensor[[int, 3]]] | None:
    """The `free_body` correction's turn and move per start (from `body0`, else zero), fitted
    unless `hold_body`; None without a free body."""

    if data.free is None or data.pivot is None:
        return None
    start = body0 or (torch.zeros_like(centre0), torch.zeros_like(centre0))
    return (
        start[0].detach().clone().requires_grad_(not hold_body),
        start[1].detach().clone().requires_grad_(not hold_body),
    )


def _descend(
    data: Views,
    rotation0: Tensor[[int, 3, 3]],
    centre0: Tensor[[int, *XYZ]],
    focal0: Tensor[[int]],
    anchor: tuple[Tensor[[int, 3, 3]], Tensor[[int, *XYZ]]],
    sigmas: Sequence[float],
    free_focal: bool,
    config: SilhouetteConfig,
    body0: tuple[Tensor[[int, 3]], Tensor[[int, 3]]] | None = None,
    tool0: Tensor[[int]] | None = None,
    fit_tool: bool = True,
    hold_body: bool = False,
) -> tuple[
    Tensor[[int, 3, 3]],
    Tensor[[int, *XYZ]],
    Tensor[[int]],
    Tensor[[int]],
    tuple[Tensor[[int, 3]], Tensor[[int, 3]]] | None,
    Tensor[[int]] | None,
]:
    """Adam on every camera's pose (and log focal, the `free_body` correction from `body0`
    unless `hold_body`, and the `free_tool` offset from `tool0`, held there unless `fit_tool`)
    through `sigmas`: the cameras, their losses at the last scale, the corrections and the tool
    offsets.

    The pose moves in the camera frame about a pivot `p` on the optical axis at the robot's
    median depth: `X_c = E (X_c0 − p) + p + t`, `E = exp(ω)`, i.e. `R = R0 Eᵀ`,
    `c = c0 + R0 p − R (p + t)`. Turning about the robot rather than the camera centre keeps
    rotation and translation nearly independent (a camera turned about its centre moves the
    whole image, which a translation then undoes: a slow valley for Adam).
    """

    with torch.no_grad():
        local = einsum(
            rotation0, data.now[None] - centre0[:, None, None], "s j i, s f n j -> s f n i"
        )
        depth = local[..., 2].flatten(1).median(1).values.clamp(min=0.1)
    pivot = torch.zeros_like(centre0)
    pivot[:, 2] = depth
    turn = torch.zeros_like(centre0, requires_grad=True)
    move = torch.zeros_like(centre0, requires_grad=True)
    zoom = torch.zeros_like(focal0, requires_grad=True)
    groups: list[dict[str, object]] = [
        {"params": [turn], "lr": config.lr_rotation},
        {"params": [move], "lr": config.lr_position},
    ]
    if free_focal:
        groups.append({"params": [zoom], "lr": config.lr_focal})
    body = _body_params(data, centre0, body0, hold_body)
    if body is not None and not hold_body:
        groups.append({"params": list(body), "lr": config.lr_body})
    slide = _slide(data, focal0, tool0, fit_tool, config)
    if slide is not None and fit_tool:
        groups.append({"params": [slide], "lr": config.lr_tool})
    optimiser = torch.optim.Adam(groups)

    def tool() -> Tensor | None:
        return None if slide is None else config.max_tool * torch.tanh(slide)

    def body_prior() -> Tensor:
        spread = torch.zeros_like(focal0)
        if body is not None:
            spread = spread + (body[1].norm(dim=-1) / config.prior_body_position) ** 2
            spread = spread + (body[0].norm(dim=-1) / math.radians(config.prior_body_deg)) ** 2
        if slide is not None and fit_tool:
            spread = spread + (tool() / config.prior_tool) ** 2  # type: ignore[operator]
        return config.prior_body_weight * spread

    def camera() -> tuple[Tensor, Tensor, Tensor]:
        rotation = rotation0 @ se3.so3_exp(turn).mT
        centre = (
            centre0
            + einsum(rotation0, pivot, "s i j, s j -> s i")
            - einsum(rotation, pivot + move, "s i j, s j -> s i")
        )
        return rotation, centre, focal0 * torch.exp(zoom)

    def prior(rotation: Tensor, centre: Tensor) -> Tensor:
        """`w · (|Δc|² / r² + |Δθ|² / a²)` from each start's seed: a bimanual robot seen with
        one arm in view fits a mirrored camera (the other arm on it) as well as the right one."""

        turned = se3.so3_log(anchor[0].mT @ rotation).norm(dim=-1)
        moved = torch.linalg.norm(centre - anchor[1], dim=-1)
        spread = (moved / config.prior_position) ** 2
        spread = spread + (turned / math.radians(config.prior_orientation_deg)) ** 2
        return config.prior_weight * spread

    for sigma in sigmas:
        for _ in range(config.steps):
            optimiser.zero_grad()
            total = loss(data, *camera(), sigma, config, body, tool()) + prior(*camera()[:2])
            (total + body_prior()).sum().backward()
            optimiser.step()
    with torch.no_grad():
        rotation, centre, focal = camera()
        final = loss(data, rotation, centre, focal, sigmas[-1], config, body, tool())
        kept = None if body is None else (body[0].detach(), body[1].detach())
        offset = tool()
        return rotation, centre, focal, final, kept, None if offset is None else offset.detach()


@dataclass(frozen=True, slots=True)
class SilhouetteScore:
    """On held-out frames: the share of moved surface points inside the mask, and the IoU of
    the drawn robot (now ∪ rest) with the mask (medians over frames)."""

    precision: float
    iou: float
    frames: int


def score(
    data: Views,
    pose: Tensor[[*Mat4x4]],
    focal: float,
    drawn: Sequence[np.ndarray],
    config: SilhouetteConfig,
) -> SilhouetteScore:
    """`SilhouetteScore` of a camera on `data` (frames not used in its fit); `drawn` are the
    robot's rendered silhouettes (now ∪ rest) with that camera, one per frame."""

    frames, height, width = data.distance.shape
    camera = pose.to(data.now)
    focal_t = torch.tensor([focal]).to(data.now)
    uv, front = project(
        camera[None, :3, :3], camera[None, :3, 3], focal_t, (height, width), data.now
    )
    u, v = uv[0, ..., 0].round().long(), uv[0, ..., 1].round().long()
    inside = front[0] & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    near = torch.zeros_like(inside)
    index = torch.arange(frames)[:, None].expand_as(u)
    near[inside] = data.distance[index[inside], v[inside], u[inside]] <= config.inside_px
    moved = (data.weight > 0.5) & inside
    # Pooled over frames: many frames show few moved points
    precision = (near & moved).sum() / moved.sum().clamp(min=1)
    ious = []
    for mask, robot in zip(data.masks, drawn, strict=True):
        union = np.logical_or(mask > ROBOT, robot > 0).sum()
        ious.append(np.logical_and(mask > ROBOT, robot > 0).sum() / max(union, 1))
    return SilhouetteScore(float(precision), float(np.median(ious)), frames)


def render(
    world_from_body: np.ndarray,
    world_from_camera: np.ndarray,
    focal: float,
    size: tuple[int, int],
    geoms: Sequence[tuple[int, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """The robot's silhouette [H, W] uint8 (255 on the robot): every surface triangle
    (`viz.overlay.surfaces`) filled at its projection."""

    height, width = size
    out = np.zeros((height, width), np.uint8)
    camera_from_world = np.linalg.inv(world_from_camera)
    intrinsics = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    for body, vertices, faces in geoms:
        pose = camera_from_world @ world_from_body[body]
        local = vertices @ pose[:3, :3].T + pose[:3, 3]
        ok = (local[:, 2] > 0.02)[faces].all(1)
        pixel = (local @ intrinsics.T)[:, :2] / np.maximum(local[:, 2:3], 1e-6)
        polygons = np.round(pixel[faces[ok]] * 4).astype(np.int64)
        near = (np.abs(polygons) < 8 * max(width, height) * 4).all((1, 2))
        # One triangle per call: `fillPoly` given them all fills by parity, so a closed
        # mesh's front and back faces cancel and the silhouette came out hollow (a lattice)
        for triangle in polygons[near].astype(np.int32):
            cv2.fillConvexPoly(out, triangle, 255, shift=2)
    return out


@dataclass(frozen=True, slots=True)
class EpisodeFrames:
    """One episode's frames kept for a fit or a score (module doc, steps 1-3): the posed surface
    points now and at rest [F, N, 3], which points are fingers, the masks, the bodies' poses
    now [F, L, 4, 4] and at rest [L, 4, 4] (for drawing) and the frame indices."""

    now: Tensor[[int, int, *XYZ]]
    rest: Tensor[[int, int, *XYZ]]
    finger: Tensor[[int]]
    masks: list[np.ndarray]
    world: Tensor[[int, int, *Mat4x4]]
    world_rest: Tensor[[int, *Mat4x4]]
    frames: list[int]
    # Masks of the robot itself (segmentation) rather than of change (module doc, step 2)
    segmented: bool = False
    # Points of `exclude` bodies (they explain mask pixels only); None: none
    excluded: Tensor[[int]] | None = None
    # Points and bodies of the `free_body` subtree; None / (): none
    free: Tensor[[int]] | None = None
    free_bodies: tuple[int, ...] = ()
    # Points and bodies of the `free_tool` subtree (its body first); None / (): none
    tool: Tensor[[int]] | None = None
    tool_bodies: tuple[int, ...] = ()

    def tool_axes(self) -> tuple[Tensor[[int, int]], Tensor[[int, *XYZ]], Tensor[[int, *XYZ]]]:
        """The `free_tool` subtree's points and its body's z axis per kept frame, now and at
        rest (for `views`)."""

        assert self.tool is not None and self.tool_bodies
        body = self.tool_bodies[0]
        now = self.world[:, body, :3, 2]
        rest = self.world_rest[body, :3, 2].expand_as(now)
        return self.tool, now, rest


def with_tool(episode: EpisodeFrames, offset: float | None) -> EpisodeFrames:
    """The episode with its `free_tool` subtree (points and bodies) slid by `offset` (m) along
    the tool body's z, now and at rest."""

    if offset is None or episode.tool is None or not episode.tool_bodies:
        return episode
    import dataclasses

    ids, body = list(episode.tool_bodies), episode.tool_bodies[0]
    world, world_rest = episode.world.clone(), episode.world_rest.clone()
    axis_now = episode.world[:, body, :3, 2]  # [F, 3]
    axis_rest = episode.world_rest[body, :3, 2]
    world[:, ids, :3, 3] += offset * axis_now[:, None]
    world_rest[ids, :3, 3] += offset * axis_rest
    on = episode.tool[None, :, None]
    now = torch.where(on, episode.now + offset * axis_now[:, None].to(episode.now), episode.now)
    rest = torch.where(on, episode.rest + offset * axis_rest.to(episode.rest), episode.rest)
    return dataclasses.replace(episode, now=now, rest=rest, world=world, world_rest=world_rest)


def episode_frames(
    images: Tensor[[int, *RGB, int, int]],
    world: Tensor[[int, int, *Mat4x4]],
    qpos: Tensor[[int, int]],
    frames: Sequence[int],
    model: tuple[Tensor[[int]], Tensor[[int, *XYZ]], Tensor[[int]]],
    config: SilhouetteConfig,
) -> EpisodeFrames:
    """From an episode's `frames` (decoded `images`, bodies' poses `world`, joints `qpos`): the
    background, the rest frame and the `kept` frames whose masks are largest (below 40 % of the
    image: a lighting change, not the robot) among those where the robot moved from rest, at
    least 3 frames apart. `model`: `surface_points`."""

    body, local, finger, excluded = model
    back = background(images)
    rest = rest_frame(qpos)
    now = posed(world, body, local)
    at_rest = now[rest : rest + 1].expand_as(now)
    moved = (torch.linalg.norm(now - at_rest, dim=-1) / config.moved).clamp(max=1).mean(1)
    pictures = rearrange(images, "t c h w -> t h w c").numpy()
    masks = [change_mask(p, back, config) for p in pictures]
    area = torch.tensor([float((m > 0).mean()) for m in masks])
    order = torch.argsort(area * (moved > MOVED_SHARE) * (area < MAX_AREA), descending=True)
    kept: list[int] = []
    for i in order.tolist():
        if all(abs(i - j) >= 3 for j in kept):
            kept.append(i)
        if len(kept) == config.kept:
            break
    return EpisodeFrames(
        now[kept],
        at_rest[kept],
        finger,
        [masks[i] for i in kept],
        world[kept],
        world[rest],
        [frames[i] for i in kept],
        excluded=excluded,
    )


def spread_frames(qpos: Tensor[[int, int]], count: int) -> list[int]:
    """`count` of an episode's candidate frames far apart in joint space, starting with the one
    farthest from the median pose: the frames a segmentation model masks (chosen before any
    image is read, so the GPU job and the fit pick the same ones)."""

    chosen = [int((qpos - qpos.median(0).values).abs().sum(-1).argmax())]
    while len(chosen) < min(count, len(qpos)):
        gap = torch.cdist(qpos, qpos[chosen]).min(1).values
        chosen.append(int(gap.argmax()))
    return sorted(chosen)


def segmented_frames(
    masks: Sequence[np.ndarray],
    world: Tensor[[int, int, *Mat4x4]],
    frames: Sequence[int],
    model: tuple[Tensor[[int]], Tensor[[int, *XYZ]], Tensor[[int]]],
) -> EpisodeFrames:
    """`EpisodeFrames` from robot masks (a segmentation model) at `frames`, the bodies posed
    there by `world`."""

    body, local, finger, excluded = model
    # A frame where the model found no robot (out of view, or missed) says nothing
    seen = [i for i, m in enumerate(masks) if (m > ROBOT).mean() > MIN_ROBOT]
    now = posed(world[seen], body, local)
    return EpisodeFrames(
        now,
        now,
        finger,
        [masks[i] for i in seen],
        world[seen],
        world[0],
        [frames[i] for i in seen],
        True,
        excluded,
    )


def stacked(episodes: Sequence[EpisodeFrames], config: SilhouetteConfig) -> Views:
    """`Views` of several episodes' kept frames together."""

    return views(
        torch.cat([e.now for e in episodes]),
        torch.cat([e.rest for e in episodes]),
        episodes[0].finger,
        [m for e in episodes for m in e.masks],
        config,
        all(e.segmented for e in episodes),
        episodes[0].excluded,
        episodes[0].free,
        None
        if episodes[0].tool is None
        else (
            episodes[0].tool,
            torch.cat([e.tool_axes()[1] for e in episodes]),
            torch.cat([e.tool_axes()[2] for e in episodes]),
        ),
    )


def scored(
    episodes: Sequence[EpisodeFrames],
    pose: Tensor[[*Mat4x4]],
    focal: float,
    geoms: Sequence[tuple[int, np.ndarray, np.ndarray]],
    config: SilhouetteConfig,
    body: Tensor[[*Mat4x4]] | None = None,
) -> SilhouetteScore:
    """`score` of a camera on episodes' kept frames, the robot drawn now ∪ at rest (the
    `free_body` subtree moved by `body`)."""

    drawn = []
    camera = pose.double().numpy()
    episodes = [with_body(e, body) for e in episodes]
    for episode in episodes:
        rest = episode.world_rest.double().numpy()
        for k, mask in enumerate(episode.masks):
            size = mask.shape[:2]
            now = render(episode.world[k].double().numpy(), camera, focal, size, geoms)
            both = (
                now
                if episode.segmented
                else np.maximum(now, render(rest, camera, focal, size, geoms))
            )
            # Decimated meshes leave pinholes
            drawn.append(cv2.morphologyEx(both, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    return score(stacked(episodes, config), pose, focal, drawn, config)


def with_body(episode: EpisodeFrames, body: Tensor[[*Mat4x4]] | None) -> EpisodeFrames:
    """The episode with its `free_body` subtree (points and bodies) moved by `body`."""

    if body is None or episode.free is None or not episode.free_bodies:
        return episode
    import dataclasses

    move = body.to(episode.world)
    world, world_rest = episode.world.clone(), episode.world_rest.clone()
    ids = list(episode.free_bodies)
    world[:, ids] = move @ world[:, ids]
    world_rest[ids] = move @ world_rest[ids]
    turned = einsum(move[:3, :3].to(episode.now), episode.now, "i j, f n j -> f n i")
    now = torch.where(
        episode.free[None, :, None], turned + move[:3, 3].to(episode.now), episode.now
    )
    turned = einsum(move[:3, :3].to(episode.rest), episode.rest, "i j, f n j -> f n i")
    rest = torch.where(
        episode.free[None, :, None], turned + move[:3, 3].to(episode.rest), episode.rest
    )
    return dataclasses.replace(episode, now=now, rest=rest, world=world, world_rest=world_rest)


@dataclass(frozen=True, slots=True)
class Loaded:
    """An episode's kept frames for one static camera, the camera's prior placement
    (`base_from_camera` or None, focal or None, the focal's relative range) and the description's
    drawn surfaces (for `scored`)."""

    frames: EpisodeFrames
    prior: tuple[Tensor[[*Mat4x4]] | None, float | None, float | None]
    geoms: list[tuple[int, np.ndarray, np.ndarray]]
    # Each surface point's arm (`arm_of_bodies`), for `arms_seen`
    arm: Tensor[[int]]
    # The `free_body`'s world pose (static) and its priors correction (`parent_from_body`
    # after the description's offset); None without a free body
    free_world: Tensor[[*Mat4x4]] | None = None
    free_prior: Tensor[[*Mat4x4]] | None = None
    # The `free_tool`'s priors correction (`parent_from_body` after the description's offset);
    # None without a tool
    tool_prior: Tensor[[*Mat4x4]] | None = None


def load(
    root: Path,
    number: int,
    camera: str,
    config: SilhouetteConfig,
    masks: Mapping[int, np.ndarray] | None = None,
) -> Loaded | None:
    """Episode `number` of the dataset `root` prepared for `camera` (module doc, steps 1-3):
    `frames` frames decoded alone, the description posed by the priors' corrected kinematics.
    `masks`: robot masks from a segmentation model per frame index (`segment_frames`), used
    instead of background subtraction. None when its state holds corrupt values (|q| > 10)."""

    from r4r.data.lerobot import keyframes, load_episode

    from .kinematics import corrected_qpos, forward_kinematics
    from .robot import CameraMount, body_mounts, qpos_from_state

    episode = load_episode(root, number, decode=())
    mounts = tuple(
        CameraMount.from_prior(c.name, c.prior, c.mount, c.moving) for c in episode.cameras
    )
    bodies = body_mounts(episode.priors)
    robot, model, geoms, arm, subtree = _model(
        episode.robot, mounts, bodies, config.points, config.exclude, config.free_body
    )
    tool_tree = (
        _model(episode.robot, mounts, bodies, config.points, config.exclude, config.free_tool)[4]
        if config.free_tool
        else []
    )
    qpos = qpos_from_state(robot, episode.state.to(torch.float64), episode.joints)
    fitted = episode.priors.kinematics
    if fitted is not None:
        qpos = corrected_qpos(robot, qpos, fitted.offsets, fitted.time_offset)
    if _corrupt(qpos):
        return None
    if masks is not None:
        frames = [f for f in sorted(masks) if f in usable_steps(len(qpos))]
        world = forward_kinematics(robot, qpos[frames])
        kept = segmented_frames([masks[f] for f in frames], world, frames, model)
    else:
        frames = candidates(len(qpos), config)
        images = keyframes(root, number, frames, [camera])[camera]
        world = forward_kinematics(robot, qpos[frames])
        kept = episode_frames(images, world, qpos[frames], frames, model, config)
    prior = next(c.prior for c in episode.cameras if c.name == camera)
    if virtual.needs_warp(prior) and prior.focal is not None and kept.masks:
        # A fisheye or distorted lens: masks re-drawn as its centred ideal pinhole
        # (`rago/virtual.py`), which every projection of this module assumes
        import dataclasses

        warp = virtual.pinhole_warp(prior, kept.masks[0].shape[:2])
        kept = dataclasses.replace(kept, masks=[warp.mask(m) for m in kept.masks])
    pose = None
    if prior.position is not None and prior.orientation is not None:
        rotation = se3.quaternion_to_matrix(torch.tensor(prior.orientation, dtype=torch.float64))
        pose = se3.from_rotation_translation(
            rotation, torch.tensor(prior.position, dtype=torch.float64)
        )
    free_world = free_prior = None
    if config.free_body:
        import dataclasses

        free_points = torch.isin(model[0], torch.tensor(subtree, dtype=model[0].dtype))
        kept = dataclasses.replace(kept, free=free_points, free_bodies=tuple(subtree))
        first = usable_steps(len(qpos)).start
        free_world = forward_kinematics(robot, qpos[first : first + 1])[0, subtree[0]]
        mount = next((b for b in bodies if b.name == config.free_body), None)
        free_prior = (
            torch.eye(4, dtype=torch.float64)
            if mount is None or mount.correction is None
            else torch.tensor(mount.correction, dtype=torch.float64)
        )
    tool_prior = None
    if config.free_tool:
        import dataclasses

        tool_points = torch.isin(model[0], torch.tensor(tool_tree, dtype=model[0].dtype))
        kept = dataclasses.replace(kept, tool=tool_points, tool_bodies=tuple(tool_tree))
        mount = next((b for b in bodies if b.name == config.free_tool), None)
        tool_prior = (
            torch.eye(4, dtype=torch.float64)
            if mount is None or mount.correction is None
            else torch.tensor(mount.correction, dtype=torch.float64)
        )
    return Loaded(
        kept, (pose, prior.focal, prior.focal_range), geoms, arm, free_world, free_prior,
        tool_prior,
    )  # fmt: skip


def candidates(steps: int, config: SilhouetteConfig) -> list[int]:
    """The `frames` evenly spaced frame indices of an episode of `steps` frames, never its first
    or last (`spread_steps`)."""

    return spread_steps(steps, config.frames)


def _corrupt(qpos: Tensor[[int, int]]) -> bool:
    """Whether the state holds corrupt values (|q| > `CORRUPT`) on a usable frame."""

    usable = usable_steps(len(qpos))
    return bool((qpos[usable.start : usable.stop].abs() > CORRUPT).any())


def segment_frames(root: Path, number: int, config: SilhouetteConfig) -> list[int] | None:
    """The frame indices of episode `number` a segmentation model masks for `load`: `kept` of
    the `candidates` spread in joint space (`spread_frames`). None for a corrupt state."""

    from r4r.data.lerobot import load_episode

    from .kinematics import corrected_qpos
    from .robot import CameraMount, body_mounts, qpos_from_state

    episode = load_episode(root, number, decode=())
    mounts = tuple(
        CameraMount.from_prior(c.name, c.prior, c.mount, c.moving) for c in episode.cameras
    )
    robot, *_ = _model(episode.robot, mounts, body_mounts(episode.priors), config.points)
    qpos = qpos_from_state(robot, episode.state.to(torch.float64), episode.joints)
    fitted = episode.priors.kinematics
    if fitted is not None:
        qpos = corrected_qpos(robot, qpos, fitted.offsets, fitted.time_offset)
    if _corrupt(qpos):
        return None
    frames = candidates(len(qpos), config)
    return [frames[i] for i in spread_frames(qpos[frames], config.kept)]


@functools.cache
def _model(
    path: Path,
    mounts: tuple[CameraMount, ...],
    bodies: tuple[BodyMount, ...],
    points: int,
    exclude: str = "",
    free_body: str = "",
) -> tuple[
    Robot[int, int, int],
    tuple[Tensor[[int]], Tensor[[int, *XYZ]], Tensor[[int]], Tensor[[int]]],
    list,
    Tensor[[int]],
    list[int],
]:
    """A description's kinematics, surface points, drawn surfaces, each point's arm and the
    `free_body`'s subtree (body ids, the body first; empty without one), once per process."""

    from r4r.viz.overlay import surfaces

    from .robot import compile_model, load_robot

    robot = load_robot(path, cameras=mounts, bodies=bodies).to("cpu", torch.float64)
    model = compile_model(path, None, mounts, bodies, visual=True)
    sampled = surface_points(model, points, exclude=exclude)
    arm = torch.tensor(arm_of_bodies(model))[sampled[0]]
    subtree: list[int] = []
    if free_body:
        root = model.body(free_body).id
        parent = [int(p) for p in model.body_parentid]
        for b in range(model.nbody):
            chain = b
            while chain not in (0, root):
                chain = parent[chain]
            if chain == root:
                subtree.append(b)
        subtree.sort(key=lambda b: b != root)
    return robot, sampled, surfaces(model), arm, subtree


def arm_of_bodies(model: mujoco.MjModel) -> list[int]:
    """Per body, its arm: which child subtree of the branching body holds it. The branching
    body is the deepest one whose children lead to fingers (`FINGERS`) along more than one
    branch, e.g. a bimanual robot's rig base. Bodies above it get -1. With one arm, all 0."""

    import re

    parent = [int(p) for p in model.body_parentid]

    def chain(body: int) -> list[int]:  # root first
        out = [body]
        while out[-1] != 0:
            out.append(parent[out[-1]])
        return out[::-1]

    fingers = [chain(b) for b in range(model.nbody) if re.search(FINGERS, model.body(b).name)]
    depth = 0
    while fingers and all(len(c) > depth + 1 for c in fingers):
        heads = sorted({c[depth + 1] for c in fingers})
        if len(heads) > 1:
            return [
                next((heads.index(h) for h in heads if h in chain(b)), -1)
                for b in range(model.nbody)
            ]
        depth += 1
    return [0] * model.nbody


def arms_seen(
    episodes: Sequence[EpisodeFrames],
    arm: Tensor[[int]],
    pose: Tensor[[*Mat4x4]],
    focal: float,
    config: SilhouetteConfig,
    body: Tensor[[*Mat4x4]] | None = None,
) -> tuple[int, float]:
    """Which arms the frames show, under a camera: an arm counts in a frame when at least
    `arm_visible` of its finger points project inside the image onto the mask. Returns the
    number of arms seen in any frame, and the spread of the seen fingers' pixel centroids
    (largest distance between two, / image diagonal). One arm in one place pins a camera
    poorly: a camera that puts the other arm off-image fits as well."""

    episodes = [with_body(e, body) for e in episodes]
    seen: set[int] = set()
    centroids = []
    camera = pose.to(episodes[0].now)
    focal_t = torch.tensor([focal]).to(camera)
    for episode in episodes:
        for k, mask in enumerate(episode.masks):
            height, width = mask.shape[:2]
            uv, front = project(
                camera[None, :3, :3],
                camera[None, :3, 3],
                focal_t,
                (height, width),
                episode.now[k : k + 1],
            )
            u, v = uv[0, 0, :, 0].round().long(), uv[0, 0, :, 1].round().long()
            inside = front[0, 0] & (u >= 0) & (u < width) & (v >= 0) & (v < height)
            on = torch.zeros_like(inside)
            on[inside] = torch.from_numpy(mask[v[inside].numpy(), u[inside].numpy()] > ROBOT)
            for a in arm.unique().tolist():
                tips = episode.finger & (arm == a)
                if a < 0 or not bool(tips.any()):
                    continue
                if float((on & tips).sum() / tips.sum()) >= config.arm_visible:
                    seen.add(a)
                    centroids.append(uv[0, 0, tips & on].mean(0))
    if len(centroids) < 2:
        return len(seen), 0.0
    points = torch.stack(centroids)
    height, width = episodes[0].masks[0].shape[:2]
    return len(seen), float(torch.cdist(points, points).max()) / math.hypot(width, height)
