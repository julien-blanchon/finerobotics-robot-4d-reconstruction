"""A camera's images re-drawn as an ideal, centred pinhole would see them (for `r4r silhouette`).

The silhouette fit (`rago/silhouette.py`) projects through an ideal pinhole with its principal
point at the image centre. A fisheye, a distorted lens, an off-centre principal point or
non-square pixels break that model: a fisheye static camera's robot is drawn too far out
towards the rim, and the fit trades the error into the pose. Instead of a lens in every
projection of the fit, its masks are warped once into a virtual pinhole image:

- same focal `f` (fx), principal point at the virtual image's centre, square pixels;
- a virtual pixel `p` looks along the ray `((p − c_v) / f, 1)`, which the real lens maps to
  `π(K, d, ray)` (`r4r.geometry.camera.project`), sampled from the real mask;
- the virtual image covers the real image's field up to `max_angle` from the axis (a pinhole
  cannot show 90°): `size_v = 2 f tan(min(θ_edge, max_angle))` per axis, `θ_edge` the ray angle
  of the real image's farthest edge pixel along that axis.

The pose fitted on virtual masks is the real camera's pose (the warp turns no ray). Its
focal is the virtual pinhole's: a fitted change `f'/f` is the same relative change of the real
focal near the axis, where `d(θ) ≈ θ ≈ tan θ`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch

from r4r.geometry import camera

if TYPE_CHECKING:
    from r4r.data.priors import CameraPrior

# A pinhole image of a wide lens grows as tan θ: 65° keeps it under ~2.2 f from the centre
MAX_ANGLE = math.radians(65.0)


@dataclass(frozen=True, slots=True)
class PinholeWarp:
    """Maps a real image `size` (h, w) into its virtual pinhole of focal `focal` (`map_x`,
    `map_y`: per virtual pixel, the real pixel it shows; NaN-free, outside marked -1)."""

    focal: float
    size: tuple[int, int]
    virtual: tuple[int, int]
    map_x: np.ndarray
    map_y: np.ndarray

    def mask(self, mask: np.ndarray) -> np.ndarray:
        """A uint8 mask in the virtual image: nearest neighbour for a binary mask (it stays
        binary), linear for a soft one; outside the real image: 0."""

        soft = bool(((mask > 0) & (mask < 255)).any())
        method = cv2.INTER_LINEAR if soft else cv2.INTER_NEAREST
        return cv2.remap(mask, self.map_x, self.map_y, method, borderValue=0)


def needs_warp(prior: CameraPrior) -> bool:
    """Whether the camera departs from the silhouette fit's centred ideal pinhole through its
    lens: a fisheye, or any distortion coefficient. (A pinhole's off-centre principal point or
    aspect alone is left as is: those cameras were fitted centred so far.)"""

    return prior.lens == "fisheye" or any(prior.distortion or ())


def pinhole_warp(
    prior: CameraPrior, size: tuple[int, int], max_angle: float = MAX_ANGLE
) -> PinholeWarp:
    """The warp of a camera with these priors (`focal`, `aspect`, `principal`, `lens`,
    `distortion`) at image `size` (h, w) into its virtual pinhole (module doc)."""

    assert prior.focal is not None, "a virtual pinhole needs the camera's focal"
    height, width = size
    focal = float(prior.focal)
    cx, cy = prior.principal or ((width - 1) / 2, (height - 1) / 2)
    k = torch.tensor(
        [[focal, 0.0, cx], [0.0, focal * prior.aspect, cy], [0.0, 0.0, 1.0]], dtype=torch.float64
    )
    distortion = torch.zeros(4, dtype=torch.float64)
    given = tuple(prior.distortion or ())
    distortion[: len(given)] = torch.tensor(given, dtype=torch.float64)
    fisheye = torch.tensor(prior.lens == "fisheye")
    # The angle of the farthest edge pixel along each axis (through the lens)
    edges = torch.tensor(
        [[0.0, cy], [width - 1.0, cy], [cx, 0.0], [cx, height - 1.0]], dtype=torch.float64
    )
    rays = camera.rays(k, edges, distortion, fisheye)
    angle = torch.atan2(rays[:, :2].norm(dim=-1), rays[:, 2]).clamp(max=max_angle)
    half_w = focal * math.tan(float(angle[:2].max()))
    half_h = focal * math.tan(float(angle[2:].max()))
    virtual = (2 * math.ceil(half_h) + 1, 2 * math.ceil(half_w) + 1)
    vh, vw = virtual
    ys, xs = np.mgrid[0:vh, 0:vw].astype(np.float64)
    local = np.stack(
        [(xs - (vw - 1) / 2) / focal, (ys - (vh - 1) / 2) / focal, np.ones_like(xs)], -1
    )
    pixels = camera.project(k, torch.from_numpy(local.reshape(-1, 3)), distortion, fisheye).numpy()
    pixels = pixels.reshape(vh, vw, 2)
    # A polynomial lens folds back far outside its field: keep rays within the edge angle
    off_axis = np.arctan(np.hypot(local[..., 0], local[..., 1]))
    outside = off_axis > float(angle.max()) + 1e-6
    pixels[outside] = -1.0
    return PinholeWarp(
        focal, size, virtual, pixels[..., 0].astype(np.float32), pixels[..., 1].astype(np.float32)
    )
