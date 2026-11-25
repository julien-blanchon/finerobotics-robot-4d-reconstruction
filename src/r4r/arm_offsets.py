"""Per-episode arm joint offsets from the robot's parts in a head camera (Kuavo lane01 / lane100).

The Kuavo arms read their first two joints (shoulder pitch and roll) a few degrees off, by a
different amount in every episode. The offsets are fitted per episode from the episode's own
images, no clicks:

1. **Crops.** On `frames` frames spread over the episode where a hand is in view (the drawn hand
   points in front of and inside the camera; first and last frames left out), a `crop` px square
   around the drawn hand, resized to `size` px (JPEG round trip, as the classifier was trained).
2. **Part maps.** DINOv2 patch features of the crops, the classifier's PCA, upsampled ×2, then a
   linear softmax over the robot bodies (trained once on the session units of both lanes; an
   episode of a training unit is scored with the fold that left its unit out): per body a
   probability map.
3. **Score maps.** Per frame and body, the drawn silhouette (the description at the held head
   camera, without the episode's own offsets) shifted against the probability map:
   `S(δ) = Σ P(x) M(x − δ) / Σ M`, for shifts up to `radius` cells, minus its median.
4. **Fit.** The joint offsets θ (j1, j2 of each arm) maximise the area-weighted score of every
   body's drawn centroid moved by θ (bilinear on S; the lane's vertical silhouette bias added),
   with a Gaussian prior of `prior_deg`: L-BFGS `steps` iterations from zero, then again on the
   even and on the odd frames apart (`warm_steps`, from θ). **Gate:** the two halves agree within
   `gate` degrees (largest joint difference), else the offsets are not applied (`gated`). A fit
   whose line search accepts no step returns its start, θ = 0 exactly: `no_step`, not applied
   either (hiw-500: 18 of 120 pilot episodes, their arms 150-250 px off in the head view).
   With `not_applied_invalid`, an episode whose offsets are not applied is written not valid.
5. **As a camera rotation** (`camera_rotation`): the applied offsets are not written as joint
   offsets; the head camera's rotation (about its centre) that draws the hand points of the fit
   frames where the offsets draw them is written instead, as the camera's recorded mount on its
   link (`x, y, z, qw, qx, qy, qz` on the episode's `camera` row). On hiw-500 (2026-11-21) the
   offsets are the head's error, not the arms': the wrist cameras see the other arm better with
   no offsets (dev clicks 38.2 -> 22.8 px), and the head rotation draws the head-view jaw clicks
   as the offsets do (8.7 vs 8.6 px at 512, n 45).

`r4r produce` runs it as the setup stage `arm_offsets` (`priors/production.json`): every
standing episode of this worker without a recorded attempt is fitted and written into the
episodes table under a lock: `offset.<joint>` (rad) when it passes the gate, and per episode
`offset_fit` (`applied`, `gated`, `no_step`, `no view`, `failed: ...`), `offset_spread`
(degrees) and, with `not_applied_invalid`, `offset_invalid` (the reason), so a
later run tries it no more. Ported from the lane01 HF refit (2026-11-18,
`/e/project1/reformo/blanchon1/archives/kuavo-lane01-hf-refit-2026-11-18.tar`: `hfroll.py`,
`kroll2.py`, `kgather.py`, `kopt.py`): same crops, classifier, score maps and fit.

    python -m r4r.arm_offsets DATASET EPISODE... [--option name=json]   # fit, print, write nothing
                                                # (the dataset's production options by default)
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from r4r.produce import SetupContext

STATUS = "offset_fit"
SPREAD = "offset_spread"
CHECK_PX = "offset_check_px"  # with `retry_check_px`: the camera check limit of a refit (px)
INVALID = "offset_invalid"  # with `not_applied_invalid`: why the episode is not valid


@dataclass(frozen=True, slots=True)
class OffsetConfig:
    """The fit's settings (`setup` options of `priors/production.json`)."""

    # The part classifier (under `priors/`) and this dataset's key in its tables
    classifier: str = "robocoin/kuavo-arm-parts.pt"
    camera: str = "camera_head_rgb"
    # The description the classifier was trained on (under `priors/`; None: the dataset's):
    # body indices and silhouettes must be the classifier's
    description: str | None = "descriptions/leju__kuavo-4/biped_s45.urdf"
    sides: tuple[str, ...] = ("l", "r")
    hand: str = "zarm_{side}7_link"
    # Points on the hand body (m) that must be in view, and whose mean centres the crop
    points: tuple[tuple[float, float, float], ...] = (
        (0.0, 0.0, 0.0),
        (0.008, 0.0, -0.12),
        (0.008, 0.0, -0.249),
    )
    bodies: str = "zarm_{side}{n}_link"
    # Filled into `bodies` / `joints` as `n`: numbers (Kuavo's zarm_l4_link) or names (AgiBot
    # X2W's left_elbow_pitch_link from "{side}_{n}_link" and "elbow_pitch")
    body_numbers: tuple[int | str, ...] = (4, 5, 6, 7)
    joints: str = "zarm_{side}{n}_joint"
    joint_numbers: tuple[int | str, ...] = (1, 2)
    # Per side (in `sides` order), filled into `joints` as `p`: a side-dependent part of the
    # joint names (AgiBot G2's idx21_arm_l_joint1 / idx61_arm_r_joint1 from
    # "idx{p}{n}_arm_{side}_joint{n}" and ("2", "6"))
    joint_prefix: tuple[str, ...] = ()
    frames: int = 12
    crop: int = 192
    size: int = 448
    margin: int = 8
    min_depth: float = 0.15
    radius: int = 16
    min_area: float = 3.0
    prior_deg: float = 5.0
    steps: int = 20
    warm_steps: int = 10
    # Retry a fit that takes no step from small offsets around zero (`_optimise`, `JITTER`)
    restarts: bool = False
    # Recorded statuses fitted again by `r4r produce` (a run whose fits predate a fix, e.g.
    # `no_step` before `restarts`); a refitted episode that is still not applied is written
    # `<status> (retried)`, which is not retried again
    retry: tuple[str, ...] = ()
    # With `retry` and `camera_rotation`: a refitted episode is valid only when the camera's
    # `r4r produce` pixel check is at most this (px at 512 wide; `offset_check_px` on its camera
    # row, `r4r.merge.check_limits_fail`), so a refit that still draws the arms off stays
    # invalid instead of turning valid unseen (None: no such guard)
    retry_check_px: float | None = None
    gate: float = 4.0
    # Episodes table stations that are fitted (others: not tried)
    stations: tuple[str, ...] = ("standing",)
    # An episode whose offsets are not applied (gated, no_step, no view, failed) keeps the
    # priors' arm zeros: with this, it is also written not valid (`offset_invalid` in the
    # episodes table, `r4r/valid` false), not published as good (hiw-500: a no_step episode's
    # arms were drawn 150-250 px off in the head view)
    not_applied_invalid: bool = False
    # Write the applied offsets as the camera's per-episode rotation instead (module doc, 5.)
    camera_rotation: bool = False
    # More cameras fitted together with `camera` (one shared set of offsets, each camera's score
    # maps weighted by area within the camera and the cameras equally): a head view and the
    # wrist views that see the other arm, so offsets that only absorb one camera's own error are
    # penalised by the others (rw-rl-hil). Same classifier for all; not with `camera_rotation`.
    cameras: tuple[str, ...] = ()
    device: str = "cpu"

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> OffsetConfig:
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(options) - names
        if unknown:
            raise ValueError(f"arm_offsets: unknown options {sorted(unknown)}")
        values: dict[str, Any] = {}
        for k, v in options.items():
            if k == "points":
                v = tuple(tuple(p) for p in v)
            values[k] = tuple(v) if isinstance(v, list) else v
        return cls(**values)

    def joint_names(self) -> list[str]:
        prefix = self.joint_prefix or ("",) * len(self.sides)
        return [
            self.joints.format(side=s, n=n, p=p)
            for s, p in zip(self.sides, prefix, strict=True)
            for n in self.joint_numbers
        ]


@dataclass(slots=True)
class _Model:
    """What every episode of a dataset shares: the fit-time robot, its surfaces, the classifier."""

    robot: Any
    surfaces: list[tuple[int, np.ndarray, np.ndarray]]
    parts: dict[str, Any]
    camera: int
    focal: float
    distortion: np.ndarray
    width: int
    height: int


_MODELS: dict[tuple[str, OffsetConfig, str], _Model] = {}


def _episode(root: Path, number: int, config: OffsetConfig) -> tuple[Any, Any, torch.Tensor]:
    """The episode (no frames), the fit-time robot and its joint positions with the priors'
    offsets but not the episode's own (a fit starts from the shared priors)."""

    from r4r.data.lerobot import load_episode
    from r4r.data.priors import load_episode_record
    from r4r.rago.kinematics import corrected_qpos
    from r4r.rago.robot import qpos_from_state

    ep = load_episode(root, number, stride=1, decode=())
    model = _model(root, ep, config)
    joints = tuple(j for j in ep.joints if j.name in model.robot.joint_names)
    q = qpos_from_state(model.robot, ep.state, joints)
    kinematics = ep.priors.kinematics
    if kinematics is not None:
        own = load_episode_record(root, number)
        offsets = dict(kinematics.offsets)
        for joint, value in ({} if own is None else own.joint_offsets).items():
            offsets[joint] = offsets.get(joint, 0.0) - value
        q = corrected_qpos(
            model.robot, q, offsets, kinematics.time_offset, kinematics.joint_time_offsets
        )
    return ep, model, q.double()


def _model(root: Path, ep: Any, config: OffsetConfig) -> _Model:
    """The fit-time robot, surfaces and classifier; with `config.classifier` empty (training a
    classifier, `r4r.train_parts`) every body's surfaces and no classifier."""
    import mujoco

    from r4r.data.priors import PRIORS
    from r4r.rago.robot import CameraMount, body_mounts, compile_model, load_robot
    from r4r.viz.overlay import surfaces

    path = ep.robot if config.description is None else PRIORS / config.description
    mounts = tuple(CameraMount.from_prior(c.name, c.prior, c.mount, c.moving) for c in ep.cameras)
    bodies = body_mounts(ep.priors)
    # One model per camera and body mounts: a dataset with per-station heads or arm bases
    # (PrimeBot) fits each episode on its own station's
    key = (str(root), config, repr((mounts, bodies)))
    if key in _MODELS:
        return _MODELS[key]
    robot = load_robot(path, cameras=mounts, bodies=bodies).to("cpu", torch.float64)
    compiled = compile_model(path, None, mounts, bodies, visual=True)
    names = [
        mujoco.mj_id2name(compiled, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        for b in range(compiled.nbody)
    ]
    if config.classifier:
        parts = torch.load(PRIORS / config.classifier, weights_only=False)
        if names != parts["names"]:
            raise ValueError(f"{config.classifier}: trained on other bodies than {path.name}")
        keep = set(parts["surface_bodies"])
    else:
        parts = {"names": names}
        keep = set(range(len(names)))
    found = [
        (int(b), v.astype(np.float32), f.astype(np.int32))
        for b, v, f in surfaces(compiled)
        if int(b) in keep
    ]
    head = next(c for c in ep.cameras if c.name == config.camera)
    height, width = head.size
    distortion = np.zeros(4)
    if head.prior.distortion is not None:
        values = list(head.prior.distortion)[:3]
        distortion[: len(values)] = values
    assert head.prior.focal is not None, f"{config.camera}: the fit needs a held focal"
    _MODELS[key] = _Model(
        robot,
        found,
        parts,
        robot.camera(config.camera),
        float(head.prior.focal),
        distortion,
        int(width),
        int(height),
    )
    return _MODELS[key]


def _project(
    model: _Model, camera_from_world: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pixels and depths of world points through the held head camera (radial k1-k3)."""

    local = points @ camera_from_world[:3, :3].T + camera_from_world[:3, 3]
    z = np.maximum(local[..., 2], 1e-6)
    x, y = local[..., 0] / z, local[..., 1] / z
    r2 = x * x + y * y
    k1, k2, k3 = model.distortion[:3]
    s = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    f = model.focal
    uv = np.stack([f * x * s + (model.width - 1) / 2, f * y * s + (model.height - 1) / 2], -1)
    return uv, local[..., 2]


def _jpeg_round_trip(image: np.ndarray) -> np.ndarray:
    import cv2

    ok, buffer = cv2.imencode(
        ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92]
    )
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    assert ok and decoded is not None
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def gather(root: Path, number: int, config: OffsetConfig) -> tuple[list[dict], _Model, Any]:
    """Per hand in view: the crops and what places the drawn bodies in them (step 1)."""

    import cv2

    from r4r.data.lerobot import keyframes
    from r4r.rago.kinematics import forward_kinematics

    _, model, q = _episode(root, number, config)
    robot = model.robot
    world = forward_kinematics(robot, q).numpy()
    ci = model.camera
    wc = world[:, robot.camera_body[ci]] @ robot.body_from_camera[ci].numpy()
    cw = np.linalg.inv(wc)
    items, w, h, crop, out = [], model.width, model.height, config.crop, config.size
    for side in config.sides:
        hand = world[:, robot.body(config.hand.format(side=side))]
        pts = np.stack([hand[:, :3, :3] @ np.array(p) + hand[:, :3, 3] for p in config.points], 1)
        both = [_project(model, cw[t], pts[t]) for t in range(len(world))]
        uv = np.stack([b[0] for b in both])
        z = np.stack([b[1] for b in both])
        m = config.margin
        ok = (z > config.min_depth).all(1)
        ok &= (uv[..., 0] > m).all(1) & (uv[..., 0] < w - m).all(1)
        ok &= (uv[..., 1] > m).all(1) & (uv[..., 1] < h - m).all(1)
        rows = np.flatnonzero(ok)
        if len(rows) < 2:
            continue
        # `frames` spread over the frames in view, the first and last of them left out
        spread = np.linspace(0, len(rows) - 1, config.frames + 2).round().astype(int)[1:-1]
        pick = sorted(set(rows[spread].tolist()))
        images = keyframes(root, number, pick, [config.camera])[config.camera]
        scale = out / crop
        item = {
            "hand": side,
            "frames": pick,
            "images": [],
            "Ks": [],
            "world_from_camera": wc[pick],
            "world_from_body": world[pick].astype(np.float32),
        }
        for k, t in enumerate(pick):
            c = uv[t].mean(0)
            x0 = int(np.clip(round(c[0] - crop / 2), 0, w - crop))
            y0 = int(np.clip(round(c[1] - crop / 2), 0, h - crop))
            image = images[k].permute(1, 2, 0).numpy()[y0 : y0 + crop, x0 : x0 + crop]
            image = cv2.resize(image, (out, out), interpolation=cv2.INTER_CUBIC)
            item["images"].append(_jpeg_round_trip(image))
            f = model.focal * scale
            item["Ks"].append(
                np.array(
                    [
                        [f, 0, ((w - 1) / 2 - x0 + 0.5) * scale - 0.5],
                        [0, f, ((h - 1) / 2 - y0 + 0.5) * scale - 0.5],
                        [0, 0, 1],
                    ]
                )
            )
        items.append(item)
    return items, model, q


def _labelmap(
    model: _Model, item: dict, i: int, scale: float
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Body-id map (geoms' projected convex hulls, far to near) and camera-frame centroids."""

    import cv2

    from r4r.geometry.camera import project as lens_project

    size = len(item["images"][i])
    k = item["Ks"][i]
    cw = np.linalg.inv(item["world_from_camera"][i])
    wb = item["world_from_body"][i].astype(np.float64)
    corner = np.hypot(size / 2 / k[0, 0], size / 2 / k[1, 1])
    bound = 1.5 * corner if np.any(model.distortion) else np.inf
    found = []
    for body, verts, _ in model.surfaces:
        pose = cw @ wb[body]
        local = verts.astype(np.float64) @ pose[:3, :3].T + pose[:3, 3]
        z = np.maximum(local[:, 2], 1e-6)
        ok = (local[:, 2] > 0.02) & (np.hypot(local[:, 0] / z, local[:, 1] / z) < bound)
        if ok.sum() < 3:
            continue
        px = lens_project(
            torch.from_numpy(np.asarray(k, np.float64)),
            torch.from_numpy(np.ascontiguousarray(local[ok], np.float64)),
            torch.from_numpy(model.distortion.astype(np.float64)),
            torch.tensor(False),
        ).numpy()
        px = px * scale
        if not np.isfinite(px).all() or np.abs(px).max() > 16 * size:
            continue
        hull = cv2.convexHull(np.round(px * 4).astype(np.int32))
        found.append((body, hull, float(local[ok, 2].mean()), local[ok].mean(0)))
    out = np.full((round(size * scale), round(size * scale)), -1, np.int16)
    cents: dict[int, list[np.ndarray]] = {}
    for body, hull, _, c in sorted(found, key=lambda g: -g[2]):
        cv2.fillConvexPoly(out, hull, int(body), cv2.LINE_8, shift=2)
        cents.setdefault(body, []).append(c)
    return out, {b: np.mean(v, 0) for b, v in cents.items()}


def _coverage(
    model: _Model, item: dict, i: int, gh: int, gw: int, sub: int = 4
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Per-body coverage of the fine grid cells, and the bodies' camera-frame centroids."""

    size = len(item["images"][i])
    lab, cents = _labelmap(model, item, i, sub * gw / size)
    full = np.full((sub * gh, sub * gw), -1, np.int16)
    hh, ww = min(lab.shape[0], sub * gh), min(lab.shape[1], sub * gw)
    full[:hh, :ww] = lab[:hh, :ww]
    out = {}
    for b in np.unique(full):
        if b >= 0:
            out[int(b)] = (full == b).astype(np.float32).reshape(gh, sub, gw, sub).mean((1, 3))
    return out, cents


def _align(prob: torch.Tensor, cover: torch.Tensor, radius: int) -> torch.Tensor:
    """S(δ) = Σ P(x)·M(x − δ) / Σ M for integer shifts |δ| ≤ radius (cells)."""

    ys, xs = torch.nonzero(cover > 0, as_tuple=True)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    kernel = cover[y0:y1, x0:x1]
    padded = F.pad(prob[None, None], (radius, radius, radius, radius))
    window = padded[0, 0, y0 : y1 + 2 * radius, x0 : x1 + 2 * radius]
    return F.conv2d(window[None, None], kernel[None, None])[0, 0] / kernel.sum()


def score_maps(
    root: Path, number: int, items: list[dict], model: _Model, config: OffsetConfig
) -> list[tuple]:
    """Steps 2 and 3: per (frame, body) the score map and the body-frame centroid."""

    from r4r.checks.features import extract

    parts = model.parts
    gh, gw = parts["grid"]
    name = f"{root.parent.parent.name}/{root.name}"
    fold = parts["fold_of"].get(f"{name}:{number}", parts["nfold"])
    weights, bias = parts["folds"][fold]
    mean, components = parts["mean"], parts["components"]
    rows = []
    for item in items:
        images = torch.from_numpy(np.stack(item["images"])).permute(0, 3, 1, 2)
        with torch.inference_mode():
            f = extract(images, config.size, config.device).patches.float().cpu()
            f = (F.normalize(f, dim=-1) - mean) @ components
            f = F.interpolate(
                f.permute(0, 3, 1, 2), scale_factor=2, mode="bilinear", align_corners=False
            )
            f = F.normalize(f.permute(0, 2, 3, 1), dim=-1)
            prob = torch.softmax(f @ weights + bias, -1).half()
        cell = config.size / gw / (config.size / config.crop)
        for i in range(len(item["images"])):
            cover, cents = _coverage(model, item, i, gh, gw)
            for b, m in cover.items():
                if b not in parts["classes"] or m.sum() < config.min_area:
                    continue
                s = _align(
                    prob[i, :, :, parts["classes"][b]].float(), torch.from_numpy(m), config.radius
                )
                s = s.numpy()
                wb = item["world_from_body"][i][b].astype(np.float64)
                centre = item["world_from_camera"][i] @ np.append(cents[b], 1.0)
                c_body = (np.linalg.inv(wb) @ centre)[:3]
                rows.append(
                    (
                        item["hand"],
                        item["frames"][i],
                        parts["names"][b],
                        float(m.sum()),
                        c_body,
                        (s - np.median(s)).astype(np.float32),
                        cell,
                    )
                )
    return rows


def _bias(value: float | list[float]) -> list[float]:
    """A body's silhouette bias (px): vertical only (Kuavo) or `[dx, dy]` (AgiBot X2W)."""

    return [float(value[0]), float(value[1])] if isinstance(value, list) else [0.0, float(value)]


class _Scores:
    """Every (frame, body) score map of an episode, with what moves its drawn centroid."""

    def __init__(
        self,
        rows: list[tuple],
        model: _Model,
        q: torch.Tensor,
        config: OffsetConfig,
        vbias: dict[str, float | list[float]],
    ) -> None:
        robot = model.robot
        # each crop scores its own hand's bodies
        rows = [
            r
            for r in rows
            if any(r[2] == config.bodies.format(side=r[0], n=n) for n in config.body_numbers)
        ]
        if not rows:
            raise ValueError("no body in view")
        self.model, self.robot = model, robot
        self.q = torch.stack([q[r[1]] for r in rows])
        self.body = torch.tensor([robot.body(r[2]) for r in rows])
        self.area = torch.tensor([r[3] for r in rows], dtype=torch.float64)
        self.c = torch.tensor(np.array([r[4] for r in rows]), dtype=torch.float64)
        self.S = torch.from_numpy(np.stack([r[5] for r in rows])).double()
        self.cell = torch.tensor([r[6] for r in rows], dtype=torch.float64)
        self.bias = torch.tensor(
            [_bias(vbias.get(r[2].replace(f"zarm_{r[0]}", "z"), 0.0)) for r in rows],
            dtype=torch.float64,
        )
        self.slots = torch.tensor(
            [robot.joint_qpos[robot.joint_names.index(j)] for j in config.joint_names()]
        )
        self.mount = robot.body_from_camera[model.camera].double()
        self.cam_body = robot.camera_body[model.camera]
        with torch.no_grad():
            self.drawn = self.pixels(torch.zeros(len(self.slots), dtype=torch.float64))

    def pixels(self, theta: torch.Tensor) -> torch.Tensor:
        from r4r.rago.kinematics import forward_kinematics

        add = torch.zeros(self.q.shape[1], dtype=self.q.dtype).index_add(0, self.slots, theta)
        world = forward_kinematics(self.robot, self.q + add)
        cam = world[:, self.cam_body] @ self.mount
        wb = world[torch.arange(len(self.q)), self.body]
        p = (wb[:, :3, :3] @ self.c[:, :, None])[:, :, 0] + wb[:, :3, 3]
        local = torch.einsum(
            "nij,nj->ni", torch.linalg.inv(cam), torch.cat([p, torch.ones_like(p[:, :1])], 1)
        )
        x, y = local[:, 0] / local[:, 2], local[:, 1] / local[:, 2]
        r2 = x * x + y * y
        k1, k2, k3 = (float(v) for v in self.model.distortion[:3])
        s = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        f, w, h = self.model.focal, self.model.width, self.model.height
        return torch.stack([f * x * s + (w - 1) / 2, f * y * s + (h - 1) / 2], 1)

    def score(self, theta: torch.Tensor) -> torch.Tensor:
        d = (self.pixels(theta) - self.drawn + self.bias) / self.cell[:, None]
        radius = self.S.shape[-1] // 2
        grid = (d / radius)[:, None, None, :]
        v = F.grid_sample(self.S[:, None], grid, align_corners=True, padding_mode="border")
        w = self.area / self.area.sum()
        return (w * v[:, 0, 0, 0]).sum()


class _Joint:
    """Several cameras' `_Scores` with one set of offsets: the mean of their scores."""

    def __init__(self, parts: list[_Scores]) -> None:
        self.parts = parts
        self.slots = parts[0].slots

    def score(self, theta: torch.Tensor) -> torch.Tensor:
        return torch.stack([p.score(theta) for p in self.parts]).mean()


def _joint_scores(
    views: list[tuple[list[tuple], _Model, torch.Tensor, OffsetConfig]],
    vbias: dict[str, float | list[float]],
    keep: Any = None,
) -> _Scores | _Joint:
    """One camera's scores, or several cameras' together (`keep`: a row filter, the halves)."""

    parts = []
    for rows, model, q, config in views:
        chosen = [r for r in rows if keep is None or keep(r)]
        try:
            parts.append(_Scores(chosen, model, q, config, vbias))
        except ValueError:  # no body of this camera in view (or in this half)
            continue
    if not parts:
        raise ValueError("no body in view")
    return parts[0] if len(parts) == 1 else _Joint(parts)


# Starts tried when L-BFGS from θ = 0 takes no step: θ = 0 sits on the score maps' bilinear grid
# nodes (the drawn centroid exactly on a cell), where the gradient is one-sided and is not a
# descent direction, so the strong-Wolfe line search accepts no step (hiw-500: 2,017 of 24,093
# episodes `no_step`, while a small step off the node lowers the loss). Radians, per joint:
# alternating signs, scaled by `JITTER`.
JITTER = math.radians(0.25)


def _loss(scores: _Scores | _Joint, theta: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return -scores.score(theta) * 1000 + 0.5 * ((theta / sigma) ** 2).sum() * 0.05


def _lbfgs(scores: _Scores | _Joint, start: torch.Tensor, sigma: torch.Tensor, steps: int) -> torch.Tensor:
    theta = start.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=steps, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = _loss(scores, theta, sigma)
        loss.backward()
        return loss

    opt.step(closure)
    return theta.detach()


def _optimise(
    scores: _Scores | _Joint,
    config: OffsetConfig,
    start: torch.Tensor | None = None,
    steps: int = 20,
    restarts: bool = False,
) -> torch.Tensor:
    """The offsets (radians) from `start` (default 0). With `restarts`, a fit that takes no step
    is tried again from small offsets around the start (`JITTER`), the lowest loss kept, and
    returned only when it is below the start's: else the start itself (θ = 0: `no_step`)."""

    n = len(scores.slots)
    theta0 = torch.zeros(n, dtype=torch.float64) if start is None else start.clone()
    sigma = torch.full((n,), math.radians(config.prior_deg), dtype=torch.float64)
    theta = _lbfgs(scores, theta0, sigma, steps)
    if not restarts or not torch.equal(theta, theta0):
        return theta
    signs = torch.tensor([(-1.0) ** i for i in range(n)], dtype=torch.float64)
    with torch.no_grad():
        best, best_loss = theta0, float(_loss(scores, theta0, sigma))
    for pattern in (
        signs,
        -signs,
        torch.ones(n, dtype=torch.float64),
        -torch.ones(n, dtype=torch.float64),
    ):
        found = _lbfgs(scores, theta0 + JITTER * pattern, sigma, steps)
        with torch.no_grad():
            value = float(_loss(scores, found, sigma))
        if value < best_loss - 1e-9:
            best, best_loss = found, value
    return best


def fit_episode(root: Path, number: int, config: OffsetConfig) -> dict[str, Any]:
    """One episode's offsets (degrees, `config.joint_names()` order), the halves' spread and
    whether it passes the gate; `status` says why not."""

    began_wall, began_cpu = time.perf_counter(), time.process_time()
    out: dict[str, Any] = {"episode": number}
    views: list[tuple[list[tuple], _Model, torch.Tensor, OffsetConfig]] = []
    try:
        items, model, q = gather(root, number, config)
        gathered = [(items, model, q, config)]
        for camera in config.cameras:
            other = dataclasses.replace(config, camera=camera, cameras=())
            gathered.append((*gather(root, number, other), other))
    except Exception as error:  # an episode that cannot be read is recorded, not fatal
        return out | {"status": f"failed: gather {type(error).__name__} {error}"}
    out["hands"] = sum(len(g[0]) for g in gathered)
    if not out["hands"]:
        return out | {"status": "no view", "seconds": round(time.perf_counter() - began_wall, 2)}
    name = f"{root.parent.parent.name}/{root.name}"
    vbias = model.parts["vbias"].get(name, model.parts["vbias"].get("*", {}))
    try:
        for its, mdl, qq, cfg in gathered:
            if its:
                views.append((score_maps(root, number, its, mdl, cfg), mdl, qq, cfg))
        theta = _optimise(
            _joint_scores(views, vbias), config, None, config.steps, config.restarts
        )
        frames = sorted({(v[3].camera, r[1]) for v in views for r in v[0]})
        half = {fr: i % 2 for i, fr in enumerate(frames)}
        halves = []
        for h in (0, 1):
            per = [
                ([r for r in rows if half[(cfg.camera, r[1])] == h], mdl, qq, cfg)
                for rows, mdl, qq, cfg in views
            ]
            halves.append(
                _optimise(_joint_scores(per, vbias), config, theta, config.warm_steps)
            )
    except Exception as error:  # e.g. no arm body in one half: recorded, not applied
        return out | {"status": f"failed: fit {type(error).__name__} {error}"}
    spread = float(np.degrees((halves[0] - halves[1]).abs().max()))
    # L-BFGS whose line search accepts no step returns its start: no fit, not an offset of 0
    moved = bool(theta.abs().max() > 0)
    status = "no_step" if not moved else "applied" if spread <= config.gate else "gated"
    if status == "applied" and config.camera_rotation:
        out["mount"] = camera_mount(model, items, q, theta, config)
    return out | {
        "status": status,
        "deg": np.degrees(theta.numpy()).round(3).tolist(),
        "spread": round(spread, 2),
        "cpu": round(time.process_time() - began_cpu, 2),
        "seconds": round(time.perf_counter() - began_wall, 2),
    }


def camera_mount(
    model: _Model, items: list[dict], q: torch.Tensor, theta: torch.Tensor, config: OffsetConfig
) -> list[float]:
    """The camera's mount on its link (`x, y, z, qw, qx, qy, qz`) rotated about its centre so
    that the hand points of the fit frames, drawn without the offsets `theta`, land where they
    are drawn with them (Gauss-Newton on the pixel differences; module doc, 5.)."""

    from r4r.rago.kinematics import forward_kinematics
    from r4r.setup_episode_silhouette import pose_of

    robot = model.robot
    slots = torch.tensor(
        [robot.joint_qpos[robot.joint_names.index(j)] for j in config.joint_names()]
    )
    frames = sorted({f for item in items for f in item["frames"]})
    base = q[frames].double()
    moved = base + torch.zeros(base.shape[1], dtype=base.dtype).index_add(0, slots, theta)
    ci = robot.camera_body[model.camera]
    mount = robot.body_from_camera[model.camera].double().numpy()
    before, after = [], []
    for qs, out in ((base, before), (moved, after)):
        world = forward_kinematics(robot, qs).numpy()
        cw = np.linalg.inv(world[:, ci] @ mount)
        for side in config.sides:
            hand = world[:, robot.body(config.hand.format(side=side))]
            for p in config.points:
                w = hand[:, :3, :3] @ np.array(p, float) + hand[:, :3, 3]
                out.append(np.einsum("tij,tj->ti", cw[:, :3, :3], w) + cw[:, :3, 3])
    a, b = np.concatenate(before), np.concatenate(after)  # camera frame, no offsets / offsets
    keep = (a[:, 2] > config.min_depth) & (b[:, 2] > config.min_depth)
    a, b = a[keep], b[keep]
    f = model.focal
    target = f * b[:, :2] / b[:, 2:]

    def residual(v: np.ndarray) -> np.ndarray:
        p = a @ _rodrigues(v).T
        return (f * p[:, :2] / p[:, 2:] - target).ravel()

    v = np.zeros(3)
    for _ in range(20):
        r = residual(v)
        jac = np.stack([(residual(v + e) - r) / 1e-7 for e in np.eye(3) * 1e-7], 1)
        step = np.linalg.solve(jac.T @ jac + 1e-9 * np.eye(3), -jac.T @ r)
        v = v + step
        if np.linalg.norm(step) < 1e-10:
            break
    # camera_from_link' = R camera_from_link: the mount (link_from_camera) is mount R^T
    rotated = mount[:3, :3] @ _rodrigues(v).T
    return pose_of(rotated, mount[:3, 3])


def _rodrigues(v: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def write(table_path: Path, results: list[dict], config: OffsetConfig) -> None:
    """Results into the episodes table (every row of each episode): `offset.<joint>` (rad, null
    unless applied), `offset_fit`, `offset_spread`; other episodes keep their values."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(table_path)
    by = {int(r["episode"]): r for r in results}
    episodes = [int(e) for e in table["episode"].to_pylist()]
    values: dict[str, tuple[pa.DataType, dict[int, object]]] = {
        f"offset.{joint}": (
            pa.float64(),
            {
                e: round(math.radians(r["deg"][j]), 6)
                if r.get("status") == "applied" and not config.camera_rotation
                else None
                for e, r in by.items()
            },
        )
        for j, joint in enumerate(config.joint_names())
    }
    values[STATUS] = (pa.string(), {e: r.get("status") for e, r in by.items()})
    values[SPREAD] = (pa.float64(), {e: r.get("spread") for e, r in by.items()})
    if config.not_applied_invalid:
        values[INVALID] = (
            pa.string(),
            {
                e: None if r.get("status") == "applied" else f"arm offsets {r.get('status')}"
                for e, r in by.items()
            },
        )
    for name, (kind, new) in values.items():
        old = table[name].to_pylist() if name in table.column_names else [None] * len(episodes)
        array = pa.array([new.get(e, v) for e, v in zip(episodes, old, strict=True)], kind)
        if name in table.column_names:
            table = table.set_column(table.column_names.index(name), name, array)
        else:
            table = table.append_column(name, array)
    if config.camera_rotation:
        table = _camera_rows(table, config.camera, {e: r.get("mount") for e, r in by.items()})
        if config.retry_check_px is not None:
            table = _check_limits(table, config.camera, config.retry_check_px, by)
    tmp = table_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    tmp.replace(table_path)


def _check_limits(table: Any, camera: str, limit: float, by: dict[int, dict]) -> Any:
    """`table` with `offset_check_px` = `limit` on the `camera` row of each refitted episode of
    `by` (`retried`), others kept."""

    import pyarrow as pa

    retried = {e for e, r in by.items() if r.get("retried")}
    numbers, cameras = table["episode"].to_pylist(), table["camera"].to_pylist()
    old = table[CHECK_PX].to_pylist() if CHECK_PX in table.column_names else [None] * len(numbers)
    values = [
        limit if c == camera and e in retried else v
        for e, c, v in zip(numbers, cameras, old, strict=True)
    ]
    array = pa.array(values, pa.float64())
    if CHECK_PX in table.column_names:
        return table.set_column(table.column_names.index(CHECK_PX), CHECK_PX, array)
    return table.append_column(CHECK_PX, array)


def _camera_rows(table: Any, camera: str, mounts: dict[int, list[float] | None]) -> Any:
    """`table` with each episode's `camera` row (added where missing) carrying its mount in the
    pose columns (null: none, the priors' mount holds)."""

    import pyarrow as pa

    pose = ("x", "y", "z", "qw", "qx", "qy", "qz")
    have = set(zip(table["episode"].to_pylist(), table["camera"].to_pylist(), strict=True))
    new = [e for e in mounts if (e, camera) not in have]
    if new:
        added = pa.table(
            {
                "episode": pa.array(new, table.schema.field("episode").type),
                "camera": pa.array([camera] * len(new), pa.string()),
            }
        )
        table = pa.concat_tables([table, added], promote_options="default")
    numbers, cameras = table["episode"].to_pylist(), table["camera"].to_pylist()
    for i, key in enumerate(pose):
        old = table[key].to_pylist() if key in table.column_names else [None] * len(numbers)
        values = [
            (None if mounts[e] is None else mounts[e][i]) if c == camera and e in mounts else v
            for e, c, v in zip(numbers, cameras, old, strict=True)
        ]
        array = pa.array(values, pa.float64())
        if key in table.column_names:
            table = table.set_column(table.column_names.index(key), key, array)
        else:
            table = table.append_column(key, array)
    return table.sort_by([("episode", "ascending"), ("camera", "ascending")])


def todo(table_path: Path, episodes: tuple[int, ...], config: OffsetConfig) -> list[int]:
    """The episodes of `episodes` in a fitted station with no recorded attempt."""

    import pyarrow.parquet as pq

    table = pq.read_table(table_path)
    status = table[STATUS].to_pylist() if STATUS in table.column_names else [None] * table.num_rows
    stations = table["station"].to_pylist()
    tried = {
        int(e)
        for e, s in zip(table["episode"].to_pylist(), status, strict=True)
        if s and s not in config.retry
    }
    keep = {
        int(e)
        for e, s in zip(table["episode"].to_pylist(), stations, strict=True)
        if s in config.stations
    }
    return [e for e in episodes if e in keep and e not in tried]


def produce_stage(context: SetupContext, options: dict[str, Any]) -> None:
    """`r4r produce` setup stage `arm_offsets` (module doc): this worker's untried episodes."""

    from r4r.data.priors import episode_table_path
    from r4r.produce import _locked

    config = OffsetConfig.from_options(options)
    path = episode_table_path(context.root)
    torch.set_num_threads(context.threads)
    pending = todo(path, context.episodes, config)
    print(f"arm_offsets: {len(pending)} episodes to fit")
    if config.retry:
        import pyarrow.parquet as pq

        table = pq.read_table(path, columns=["episode", STATUS]) if pending else None
        recorded = (
            {}
            if table is None or STATUS not in table.column_names
            else dict(zip(table["episode"].to_pylist(), table[STATUS].to_pylist(), strict=True))
        )
    # One log per worker, rewritten whole at each flush: workers of a job share `target` (an
    # HF bucket mount, where concurrent appends to one file overwrite each other: hiw-500 w1
    # kept 8 of ~24k rows), and in a job the log is the only record of the fits (the priors
    # table written here is the job's own copy)
    log = context.target / f"arm-offsets-{min(context.episodes, default=0):06d}.jsonl"
    results: list[dict] = []
    logged = [json.loads(x) for x in log.read_text().splitlines() if x] if log.exists() else []
    for number in pending:
        r = fit_episode(context.root, number, config)
        if config.retry and recorded.get(number) in config.retry:
            r["retried"] = True
            if r.get("status") != "applied":
                r["status"] = f"{r.get('status')} (retried)"
        print(f"arm_offsets: {json.dumps(r)}")
        results.append(r)
        if len(results) % 50 == 0 or number == pending[-1]:
            with _locked(context.target / ".arm-offsets.lock"):
                write(path, results, config)
            logged += results
            tmp = log.with_suffix(".jsonl.tmp")
            tmp.write_text("".join(json.dumps(x) + "\n" for x in logged))
            tmp.replace(log)
            results = []


def results_from_export(rows: list[dict], camera: str) -> list[dict]:
    """Stage results recovered from a published export's `meta/episodes` rows (`r4r/record`,
    `r4r/camera/<camera>/link_from_camera`), to seed an episodes table whose run kept no log:
    `arm offsets <status>` invalid → that status; else a `recorded` camera (`camera_rotation`)
    → `applied` with its mount (`x y z qx qy qz qw` → `x y z qw qx qy qz`). Others (held by
    the priors, no stage result) are left out. `rows` carry `r4r/source_episode_index`,
    `r4r/record` and `r4r/camera/<camera>/link_from_camera`."""

    out = []
    for r in rows:
        record = json.loads(r["r4r/record"])
        number, invalid = int(r["r4r/source_episode_index"]), record.get("invalid") or ""
        base = {"episode": number, "deg": [], "spread": None, "seeded": True}
        if invalid.startswith("arm offsets "):
            out.append(base | {"status": invalid.removeprefix("arm offsets ")})
            continue
        mount = r.get(f"r4r/camera/{camera}/link_from_camera")
        if (record.get("cameras") or {}).get(camera) != "recorded":
            continue
        if mount is None or not all(math.isfinite(float(v)) for v in mount):
            continue
        v = [float(x) for x in mount]
        q = np.array([v[6], v[3], v[4], v[5]])
        q /= np.linalg.norm(q)
        out.append(base | {"status": "applied", "mount": v[:3] + q.tolist()})
    return out


def dataset_options(root: Path) -> dict[str, Any]:
    """The dataset's `arm_offsets` stage options from `priors/production.json` (none: {}), so
    that the command line fits as `r4r produce` does (hiw-500's Dex1 bodies and classifier;
    the defaults are Kuavo's)."""

    from r4r.produce import steps_for

    steps = steps_for(f"{root.parent.parent.name}/{root.name}")
    found = next((s for s in steps.setup if s.stage == "arm_offsets"), None)
    return {} if found is None else {k: _plain(v) for k, v in found.options}


def _plain(value: Any) -> Any:
    return [_plain(v) for v in value] if isinstance(value, (list, tuple)) else value


def main(argv: list[str] | None = None) -> None:
    import sys

    from r4r.cli import dataset_root

    args = list(sys.argv[1:] if argv is None else argv)
    options: dict[str, Any] = {}
    while "--option" in args:  # --option name=json
        i = args.index("--option")
        key, raw = args[i + 1].split("=", 1)
        options[key] = json.loads(raw)
        del args[i : i + 2]
    root = dataset_root(args[0])
    config = OffsetConfig.from_options(dataset_options(root) | options)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    for number in (int(a) for a in args[1:]):
        with contextlib.suppress(KeyboardInterrupt):
            print(json.dumps(fit_episode(root, number, config)), flush=True)


if __name__ == "__main__":
    main()
