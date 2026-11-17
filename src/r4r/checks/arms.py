"""A per-episode shift of the other arm seen from a wrist camera (`r4r correct --arms`).

On AgiBot G1 the wrist (hand) cameras see the other arm 1-3.5 cm off, differently in each episode,
while their own jaws sit right (docs/verification.md, "AgiBot G1 hands"): the relative placement
of the two arms varies per episode. As `r4r.checks.parts` does for a camera rotation, the images
say where the other arm is:

1. *Part classifier* per wrist camera (trained once, like the head's), over the bodies the
   reconstruction draws.
2. *Part offsets*: on `frames` frames where the other arm's end effector is in the wrist view,
   each of that arm's bodies' drawn coverage is shifted to best fit its probability map.
3. *Shift*: the translation `D` (episode frame, metres) of the other arm that moves its bodies'
   drawn centroids onto the shifted pixels, the camera and the own arm held; Gauss-Newton,
   Huber loss of one cell, a `prior` (m) on |D|.
4. *Gate*: enough part offsets, the shifts solved on the odd and the even frames apart agreeing
   within `agree` (m), and |D| at most `max_shift` (m). An applied shift moves the other arm's
   end-effector pose column (`observation.ee.<arm>.pose`) of the episode by `D`.

On G1 the shift improves the hand views of the shifted arm but puts the same arm off in the
head view (docs/verification.md): the arm is right in the world, the wrist camera is not. The
default `rotate` mode reads it as the wrist turned slightly (a distal joint error): the camera
rotation `E` (`r4r.checks.parts.refine`, prior `rotation_prior`) that puts the other arm's parts
where the image shows them, gated by odd / even agreement (`agree_deg`) and `max_rotation`. The
own end effector turns with the camera (they are rigid), so the own jaws keep their place in the
wrist view and move only by `angle × distance` (a few mm) elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from r4r.checks.parts import PartModel, PartsConfig, body_maps, body_offsets
from r4r.checks.render import project

if TYPE_CHECKING:
    import pyarrow as pa

    from r4r.checks.scene import Scene, View


@dataclass(frozen=True, slots=True, kw_only=True)
class ArmConfig:
    prior: float = 0.03  # m
    max_shift: float = 0.04  # m: larger shifts are not applied
    agree: float = 0.015  # m: odd / even frame solves must agree within this
    min_parts: int = 12
    min_frames: int = 4
    # `rotate`: the wrist camera turned with its own gripper (module doc) instead of the other
    # arm shifted
    mode: str = "rotate"
    rotation_prior: float = 3.0  # degrees
    max_rotation: float = 6.0  # degrees
    agree_deg: float = 1.0  # odd / even frame solves must agree within this (degrees)


@dataclass(frozen=True, slots=True)
class ArmShift:
    """An episode's shift of `arm` seen from `camera`, and whether the gate passed."""

    camera: str
    arm: str
    shift: np.ndarray  # [3], episode frame, m
    parts: int
    frames: int
    split: float  # m, |D_odd − D_even| (shift), or degrees between the odd / even rotations
    applied: bool
    reason: str
    # `rotate` mode: the camera rotation E (`world_from_camera · E`, camera frame) and the own arm
    matrix: np.ndarray | None = None
    own: str | None = None

    @property
    def degrees(self) -> float:
        if self.matrix is None:
            return 0.0
        return float(np.degrees(np.arccos(np.clip((np.trace(self.matrix[:3, :3]) - 1) / 2, -1, 1))))

    def summary(self) -> str:
        if self.matrix is None:
            size = 100 * np.linalg.norm(self.shift)
            return f"{size:.1f} cm (odd/even {100 * self.split:.1f})"
        return f"{self.degrees:.2f} deg (odd/even {self.split:.1f})"

    def record(self) -> dict[str, object]:
        out: dict[str, object] = {"arm": self.arm, "parts": self.parts, "frames": self.frames}
        if self.matrix is None:
            out |= {"shift_m": np.round(self.shift, 4).tolist(), "split_m": round(self.split, 4)}
        else:
            out |= {
                "degrees": round(self.degrees, 3),
                "split_deg": round(self.split, 3),
                "own": self.own,
            }
        out["applied"] = self.applied
        return out | ({"reason": self.reason} if self.reason else {})


def arm_rows(
    scene: Scene,
    view: View,
    steps: list[int],
    prob: torch.Tensor,
    model: PartModel,
    body_names: tuple[str, ...],
    bodies: set[int],
    config: PartsConfig,
) -> tuple[list[tuple[int, np.ndarray, np.ndarray, float]], float]:
    """(timestep, centroid in the camera frame, target pixel, weight) per aligned body of
    `bodies` on each frame, and the cell size (px)."""

    classes = model.classes(body_names)
    gh, gw = prob.shape[1:3]
    cell = view.size[0] / gw
    radius = round(config.radius * view.size[0] / cell)
    rows = []
    for i, t in enumerate(steps):
        cover, cents = body_maps(scene, view, t, (gh, gw), view.camera_from_world[t])
        mine = {b: m for b, m in cover.items() if b in bodies and b in classes}
        probs = {b: prob[i, :, :, classes[b]] for b in mine}
        for b, (dx, dy, w) in body_offsets(probs, mine, radius, config.min_cells).items():
            uv = project(view, t, cents[b][None], 1.0)[0]
            rows.append((t, cents[b], uv + np.array([dx, dy]) * cell, w))
    return rows, cell


def solve(view: View, rows: list, cell: float, prior: float) -> np.ndarray:
    """The translation D (episode frame, m) moving the rows' centroids onto their targets."""

    if not rows:
        return np.zeros(3)
    w = np.array([r[3] for r in rows], float)
    w = np.repeat(w / w.max(), 2)
    rotations = [view.camera_from_world[r[0]][:3, :3] for r in rows]

    def residual(d: np.ndarray) -> np.ndarray:
        pts = np.stack([c + rot @ d for (t, c, _, _), rot in zip(rows, rotations, strict=True)])
        out = [
            project(view, t, p[None], 1.0)[0] - target
            for (t, _, target, _), p in zip(rows, pts, strict=True)
        ]
        return np.concatenate(out)

    d = np.zeros(3)
    damp = (cell / prior) ** 2
    for _ in range(10):
        r = residual(d)
        jac = np.stack([(residual(d + e) - r) / 1e-5 for e in np.eye(3) * 1e-5], 1)
        huber = np.where(np.abs(r) < cell, 1.0, cell / np.maximum(np.abs(r), 1e-9)) * w
        step = -np.linalg.solve(
            jac.T @ (huber[:, None] * jac) + damp * np.eye(3), jac.T @ (huber * r) + damp * d
        )
        d = d + step
        if np.abs(step).max() < 1e-6:
            break
    return d


def arm_shift(
    scene: Scene,
    camera: str,
    arm: str,
    steps: list[int],
    prob: torch.Tensor,
    model: PartModel,
    body_names: tuple[str, ...],
    bodies: set[int],
    config: PartsConfig,
    arms: ArmConfig,
) -> ArmShift:
    """The episode's shift of `arm` (its bodies `bodies`) in `camera` (module doc, steps 2-4)."""

    view = scene.views[camera]
    rows, cell = arm_rows(scene, view, steps, prob, model, body_names, bodies, config)
    frames = sorted({r[0] for r in rows})
    d = solve(view, rows, cell, arms.prior)
    odd = [r for r in rows if frames.index(r[0]) % 2]
    even = [r for r in rows if not frames.index(r[0]) % 2]
    split = float(
        np.linalg.norm(solve(view, odd, cell, arms.prior) - solve(view, even, cell, arms.prior))
    )
    size = float(np.linalg.norm(d))
    if len(rows) < arms.min_parts or len(frames) < arms.min_frames:
        reason = f"too few parts ({len(rows)} on {len(frames)} frames)"
    elif split > arms.agree:
        reason = f"odd/even frames disagree by {100 * split:.1f} cm"
    elif size > arms.max_shift:
        reason = f"shift {100 * size:.1f} cm > {100 * arms.max_shift:.0f}"
    else:
        reason = ""
    return ArmShift(camera, arm, d, len(rows), len(frames), split, not reason, reason)


def arm_rotation(
    scene: Scene,
    camera: str,
    arm: str,
    own: str,
    steps: list[int],
    prob: torch.Tensor,
    model: PartModel,
    body_names: tuple[str, ...],
    bodies: set[int],
    config: PartsConfig,
    arms: ArmConfig,
) -> ArmShift:
    """The wrist camera's rotation from the other arm's parts (`rotate` mode, module doc)."""

    import math

    from r4r.checks.parts import refine

    view = scene.views[camera]
    rows, cell = arm_rows(scene, view, steps, prob, model, body_names, bodies, config)
    frames = sorted({r[0] for r in rows})
    prior = (math.radians(arms.rotation_prior), 0.0005)

    def fit(sel: list) -> np.ndarray:
        if len(sel) < 3:
            return np.eye(4)
        steps_arr = np.array([r[0] for r in sel])
        wcs = np.linalg.inv(view.camera_from_world[steps_arr])
        pts = np.stack([w[:3, :3] @ r[1] + w[:3, 3] for w, r in zip(wcs, sel, strict=True)])
        px = np.stack([r[2] for r in sel])
        weights = np.array([r[3] for r in sel], float)
        return refine(view, steps_arr, wcs, pts, px, weights / weights.max(), cell, prior)

    def angle(m: np.ndarray) -> float:
        return float(np.degrees(np.arccos(np.clip((np.trace(m[:3, :3]) - 1) / 2, -1, 1))))

    matrix = fit(rows)
    odd = fit([r for r in rows if frames.index(r[0]) % 2])
    even = fit([r for r in rows if not frames.index(r[0]) % 2])
    split = angle(np.linalg.inv(odd) @ even)
    if len(rows) < arms.min_parts or len(frames) < arms.min_frames:
        reason = f"too few parts ({len(rows)} on {len(frames)} frames)"
    elif split > arms.agree_deg:
        reason = f"odd/even frames disagree by {split:.1f} deg"
    elif angle(matrix) > arms.max_rotation:
        reason = f"rotation {angle(matrix):.1f} deg > {arms.max_rotation:.0f}"
    else:
        reason = ""
    return ArmShift(
        camera, arm, np.zeros(3), len(rows), len(frames), split, not reason, reason, matrix, own
    )


def turned_wrists(
    table: pa.Table, camera: str, own: str, matrices: dict[int, np.ndarray]
) -> pa.Table:
    """A shard's frame table with `camera`'s pose moved to `pose · E` and the own arm's
    end-effector pose turned with it (`W · pose`, `W = pose_cam · E · pose_cam⁻¹` per frame):
    the camera and its gripper turn together, so the own jaws stay where they were in the view."""

    import pyarrow as pa

    from r4r.output import _vectors, pose_matrix, pose_vector

    if not matrices:
        return table
    episodes = np.asarray(table.column("episode_index").to_numpy())

    def column(name: str) -> torch.Tensor:
        values = table.column(name).combine_chunks().flatten().to_numpy(zero_copy_only=False)
        return torch.from_numpy(np.asarray(values, np.float64).reshape(-1, 7))

    cam_name, ee_name = f"observation.camera.{camera}.pose", f"observation.ee.{own}.pose"
    cams, ees = column(cam_name), column(ee_name)
    new_cams, new_ees = cams.clone(), ees.clone()
    for episode, matrix in matrices.items():
        rows = torch.from_numpy(np.flatnonzero(episodes == episode))
        if not len(rows):
            continue
        m = pose_matrix(cams[rows])
        turned = m @ torch.from_numpy(matrix)
        new_cams[rows] = pose_vector(turned)
        world = turned @ torch.linalg.inv(m)
        new_ees[rows] = pose_vector(world @ pose_matrix(ees[rows]))
    for name, old, new in ((cam_name, cams, new_cams), (ee_name, ees, new_ees)):
        finite = torch.isfinite(old).all(1)
        new[~finite] = old[~finite]
        out = _vectors(new)
        table = table.set_column(table.schema.get_field_index(name), pa.field(name, out.type), out)
    return table


def shifted_arms(table: pa.Table, shifts: dict[int, dict[str, np.ndarray]]) -> pa.Table:
    """A shard's frame table with `observation.ee.<arm>.pose` moved by each episode's shift
    (episode -> {arm: D}); rows of other episodes unchanged."""

    import pyarrow as pa

    from r4r.output import _vectors

    if not shifts:
        return table
    episodes = np.asarray(table.column("episode_index").to_numpy())
    for arm in sorted({a for s in shifts.values() for a in s}):
        name = f"observation.ee.{arm}.pose"
        column = table.column(name).combine_chunks()
        poses = (
            np.asarray(column.flatten().to_numpy(zero_copy_only=False), np.float64)
            .reshape(-1, 7)
            .copy()
        )
        for episode, by_arm in shifts.items():
            if arm in by_arm:
                rows = np.flatnonzero(episodes == episode)
                poses[rows, :3] += by_arm[arm]
        out = _vectors(torch.from_numpy(poses))
        table = table.set_column(table.schema.get_field_index(name), pa.field(name, out.type), out)
    return table
