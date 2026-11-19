"""Setup stage `episode_silhouette` of `r4r produce`: a static camera placed anew in every
episode, from SAM 3 robot masks of that episode alone, written as the episode's recorded pose.

For a camera re-placed every episode by a few centimetres (Full Folding's base camera: 4-33 cm,
no stations), a per-setup fit (`setup_silhouette`) has no setup to pool. Here, per episode:

1. `frames` frames are chosen, spread in time over the frames where the arms are away from
   their rest pose (any of the `moving` state columns beyond `moving_deg`), never within 30
   frames of the first or last frame;
2. SAM 3 masks them (`r4r segment`, through `r4r produce --gpu-run`);
3. the camera pose is fitted with the focal and lens held at the priors' values: surface points
   of the description's visual meshes (posed by the state), projected through the camera's
   lens model, scored by precision (drawn points on the mask: a capped distance transform)
   plus recall (mask pixels near a drawn point), at a quarter of the image size, from `starts`
   starts jittered (5 cm, 5°) around the dataset's calibration cameras (`seeds`, a JSON list
   of `[R, t]` camera-to-base poses, OpenCV axes, relative to `priors/`), Adam;
4. the gate: the best start's loss at most `gate_loss` (the calibration episodes' 95th
   percentile). A passing episode gets the pose as the camera's recorded pose in the episodes
   table (`x, y, z, qw, qx, qy, qz`, held: the fast route); every tried episode gets
   `sil_loss.<camera>` (the failure flag reads it), so a later run does not try it again. A
   failing episode has no pose: the camera stays uncalibrated (NaN under `--uncalibrated nan`).

Validated on Full Folding (`priors/onboarding/enactic__openarm.md`, 'Base camera, round 9').
`r4r produce --masks DIR` keeps the masks in `DIR/<camera>`.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

    from r4r.produce import SetupContext

LOSS = "sil_loss."
POSE = ("x", "y", "z", "qw", "qx", "qy", "qz")
# Masks and projections at 1 / SCALE of the image at the priors' `resolution` (a copy of the
# dataset at another resolution is reduced to the same size: the loss, `CAP` and `gate_loss`
# keep their meaning)
SCALE = 4
CAP = 6.0  # px at 1 / SCALE: distances above this cost the same
EDGE = 30  # frames kept away from an episode's first and last frame


@dataclass(frozen=True, slots=True)
class Options:
    camera: str = "base"
    seeds: str = ""  # calibration cameras, relative to priors/
    frames: int = 10
    moving: tuple[int, ...] = ()  # state columns that leave the rest pose
    moving_deg: float = 15.0
    starts: int = 96
    steps: int = 150
    points: int = 1600  # surface points over the whole robot
    samples: int = 150  # mask pixels per frame for the recall term
    gate_loss: float = 3.04
    batch: int = 50
    limit: int = 0

    @classmethod
    def parse(cls, raw: dict[str, object]) -> Options:
        values = dict(raw)
        if "moving" in values:
            values["moving"] = tuple(int(v) for v in values["moving"])  # type: ignore[union-attr]
        return cls(**values)  # type: ignore[arg-type]


def produce_stage(context: SetupContext, options: dict[str, object]) -> None:
    """`r4r produce`'s entry (`SETUP_STAGES["episode_silhouette"]`): this worker's episodes with
    no `sil_loss.<camera>` yet, in batches (mask, fit, write)."""

    from r4r.produce import _locked

    o = Options.parse(options)
    todo = untried(context.root, o.camera, context.episodes)[: o.limit or None]
    print(f"setup episode_silhouette {o.camera}: {len(todo)} episodes to fit")
    for start in range(0, len(todo), o.batch):
        rows = run_batch(context, o, todo[start : start + o.batch])
        with _locked(context.target / f".setup-episode-silhouette-{o.camera}.lock"):
            write(context.root, o.camera, rows)
            with (context.target / f"setup-episode-silhouette-{o.camera}.jsonl").open("a") as log:
                for row in rows:
                    log.write(json.dumps(row) + "\n")
        kept = sum(r.get("pose") is not None for r in rows)
        print(f"episode_silhouette {start + len(rows)}/{len(todo)}: {kept} of {len(rows)} kept")


def untried(root: Path, camera: str, episodes: tuple[int, ...] | list[int]) -> list[int]:
    """`episodes` with no `sil_loss.<camera>` value in the episodes table."""

    import pyarrow.parquet as pq

    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    if not path.exists():
        return list(episodes)
    table = pq.read_table(path)
    column = LOSS + camera
    if column not in table.column_names:
        return list(episodes)
    done = {
        int(e)
        for e, c, v in zip(
            table["episode"].to_pylist(),
            table["camera"].to_pylist(),
            table[column].to_pylist(),
            strict=True,
        )
        if c == camera and v is not None
    }
    return [e for e in episodes if e not in done]


def pick_frames(
    state: np.ndarray, count: int, moving: tuple[int, ...], degrees: float
) -> list[int]:
    """`count` frame indices spread in time over the frames whose `moving` columns leave the
    rest pose by more than `degrees` (all interior frames when none is given or none moves),
    never within `EDGE` frames of the ends."""

    n = len(state)
    inner = np.arange(min(EDGE, n // 4) + 1, max(n - min(EDGE, n // 4) - 1, 2))
    inner = inner[(inner > 0) & (inner < n - 1)]
    if len(inner) == 0:
        return []
    pool = inner
    if moving:
        away = inner[np.abs(state[inner][:, list(moving)]).max(1) > degrees]
        pool = away if len(away) else inner
    targets = np.quantile(pool, np.linspace(0.05, 0.95, count))
    return sorted({int(pool[np.argmin(np.abs(pool - x))]) for x in targets})


def run_batch(context: SetupContext, o: Options, episodes: list[int]) -> list[dict]:
    """Mask and fit `episodes`; one row per episode (`pose` None when not kept)."""

    from r4r.data.lerobot import load_episode

    work = context.target / f".setup-episode-silhouette-{o.camera}-{episodes[0]}"
    masks = work / "masks" if context.masks is None else context.masks / o.camera
    masks.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    chosen: dict[str, dict[str, list[int]]] = {}
    errors: dict[int, str] = {}
    for e in episodes:
        try:
            state = load_episode(context.root, e, decode=()).state.numpy()
            frames = pick_frames(state, o.frames, o.moving, o.moving_deg)
        except (FileNotFoundError, OSError, RuntimeError) as error:
            errors[e] = f"{type(error).__name__}: {error}"
            continue
        if frames:
            chosen[f"e{e}"] = {str(e): frames}
    selection = work / "selection.json"
    selection.write_text(json.dumps(chosen))
    began = time.perf_counter()
    sam3 = os.environ.get("R4R_SAM3_PYTHON", "")
    if chosen:
        context.gpu(
            ["segment", context.dataset, o.camera, str(selection), str(masks)]
            + (["--python", sam3] if sam3 else [])
        )
    mask_s = (time.perf_counter() - began) / max(len(chosen), 1)
    rows = []
    if context.masks_only:
        shutil.rmtree(work, ignore_errors=True)
        return rows
    fitter = Fitter.of(context.root, o, context.device)
    for e in episodes:
        if e in errors or f"e{e}" not in chosen:
            continue  # untried: a later run tries it again
        began = time.perf_counter()
        from r4r.rago import segment

        frames_masks = segment.read(masks / f"e{e}.npz")[e]
        fit = fitter.fit(e, frames_masks)
        kept = fit["loss"] <= o.gate_loss
        rows.append(
            {
                "episode": e,
                "camera": o.camera,
                "frames": sorted(frames_masks),
                "loss": round(fit["loss"], 4),
                "precision": round(fit["precision"], 4),
                "recall": round(fit["recall"], 4),
                "pose": fit["pose"] if kept else None,
                "rejected": None if kept else fit["pose"],
                "gate": f"loss <= {o.gate_loss}",
                "fit_s": round(time.perf_counter() - began, 2),
                "mask_s": round(mask_s, 2),
            }
        )
    shutil.rmtree(work, ignore_errors=True)
    return rows


class Fitter:
    """The robot's surface samples, the camera's lens and the seeds, built once per run."""

    def __init__(self, root: Path, o: Options, device: str) -> None:
        import torch

        from r4r.data.lerobot import load_episode
        from r4r.data.priors import PRIORS, pixel_scales
        from r4r.rago.robot import compile_model, load_robot
        from r4r.viz.overlay import surfaces

        first = load_episode(root, 0, decode=())
        self.root, self.o, self.device = root, o, device
        self.joints = first.joints
        self.robot = load_robot(first.robot).to("cpu", torch.float64)
        prior = next(c.prior for c in first.cameras if c.name == o.camera)
        if prior.focal is None:
            raise ValueError(f"episode_silhouette: {o.camera} needs a focal in the priors")
        self.focal = float(prior.focal)
        self.k = tuple(prior.distortion or ()) + (0.0,) * (4 - len(prior.distortion or ()))
        self.fisheye = prior.lens == "fisheye"
        height, width = next(c.size for c in first.cameras if c.name == o.camera)
        self.size = (int(height), int(width))
        # The reduction to the masks' size: SCALE at the priors' resolution
        self.reduce = SCALE * pixel_scales(root).get(o.camera, (1.0, 1.0))[0]
        model = compile_model(first.robot, visual=True)
        self.samples = surface_samples(model, surfaces(model, None), o.points)
        self.seeds = [
            (np.array(r, float), np.array(t, float))
            for r, t in json.loads((PRIORS / o.seeds).read_text())
        ]

    @classmethod
    def of(cls, root: Path, o: Options, device: str) -> Fitter:
        return cls(root, o, device)

    def world(self, episode: int, frames: list[int]) -> torch.Tensor:
        """`[F, P, 3]` surface points in the base frame, posed by the episode's state."""

        import torch

        from r4r.data.lerobot import load_episode
        from r4r.rago.kinematics import forward_kinematics
        from r4r.rago.robot import qpos_from_state

        state = load_episode(self.root, episode, decode=()).state.to(torch.float64)[frames]
        x = forward_kinematics(self.robot, qpos_from_state(self.robot, state, self.joints))
        names = self.robot.body_names
        parts = []
        for name, points in self.samples.items():
            t = x[:, names.index(name)]
            local = torch.as_tensor(points, dtype=torch.float64)
            parts.append(torch.einsum("fij,nj->fni", t[:, :3, :3], local) + t[:, None, :3, 3])
        return torch.cat(parts, 1)

    def fit(self, episode: int, masks: dict[int, np.ndarray]) -> dict:
        import torch

        frames = sorted(masks)
        points = self.world(episode, frames).to(self.device)
        distance, pixels = mask_terms(masks, frames, self.size, self.o.samples, self.reduce)
        distance, pixels = distance.to(self.device), pixels.to(self.device)
        rng = np.random.default_rng(episode)
        starts = jittered(self.seeds, self.o.starts, rng)
        rot0 = torch.tensor(np.array([s[0] for s in starts]), device=self.device)
        t = torch.tensor(np.array([s[1] for s in starts]), device=self.device)
        t.requires_grad_(True)
        w = torch.zeros(len(starts), 3, dtype=torch.float64, device=self.device, requires_grad=True)
        opt = torch.optim.Adam([t, w], lr=0.01)
        for i in range(self.o.steps):
            cap = CAP * (3 if i < self.o.steps // 3 else 1)
            loss = self.loss(points, distance, pixels, rot0 @ rotation(w), t, cap)[0]
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
            if i == self.o.steps * 2 // 3:
                for g in opt.param_groups:
                    g["lr"] = 0.0025
        with torch.no_grad():
            r = rot0 @ rotation(w)
            loss, precision, recall = self.loss(points, distance, pixels, r, t, CAP)
        best = int(torch.argmin(loss))
        return {
            "loss": float(loss[best]),
            "precision": float(precision[best]),
            "recall": float(recall[best]),
            "pose": pose_of(r[best].cpu().numpy(), t[best].detach().cpu().numpy()),
        }

    def loss(
        self,
        points: torch.Tensor,
        distance: torch.Tensor,
        pixels: torch.Tensor,
        rot: torch.Tensor,
        t: torch.Tensor,
        cap: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per start: precision + recall (module doc), precision, recall (px of the masks)."""

        import torch

        local = torch.einsum("bji,bfpj->bfpi", rot, points[None] - t[:, None, None])
        uv, front = self.project(local)
        uv = (uv + 0.5) / self.reduce - 0.5
        frames, h, w = distance.shape
        b = uv.shape[0]
        grid = torch.stack([uv[..., 0] / (w - 1) * 2 - 1, uv[..., 1] / (h - 1) * 2 - 1], -1)
        d = (
            torch.nn.functional.grid_sample(
                distance[None].expand(b, -1, -1, -1).reshape(b * frames, 1, h, w).float(),
                grid.reshape(b * frames, 1, -1, 2).float(),
                align_corners=True,
                padding_mode="border",
            )
            .reshape(b, frames, -1)
            .to(uv.dtype)
        )
        inside = (uv[..., 0] >= 0) & (uv[..., 0] <= w - 1) & (uv[..., 1] >= 0)
        visible = front & inside & (uv[..., 1] <= h - 1)
        precision = (d.clamp(max=cap) * visible).sum((1, 2)) / visible.sum((1, 2)).clamp(min=1)
        drawn = torch.where(visible[..., None], uv, torch.full_like(uv, 1e4))
        near = torch.cdist(pixels[None].expand(b, -1, -1, -1).nan_to_num(-1e4), drawn).amin(-1)
        known = ~pixels[None, ..., 0].isnan()
        recall = (near.clamp(max=cap) * known).sum((1, 2)) / known.sum((1, 2)).clamp(min=1)
        return precision + recall, precision, recall

    def project(self, local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Camera-frame points → pixels (Kannala–Brandt fisheye or radial pinhole), in front."""

        import torch

        h, w = self.size
        centre = torch.tensor([(w - 1) / 2, (h - 1) / 2], dtype=local.dtype, device=local.device)
        r = local[..., :2].norm(dim=-1).clamp(min=1e-9)
        k1, k2, k3, k4 = self.k
        if self.fisheye:
            th = torch.atan2(r, local[..., 2])
            t2 = th * th
            scaled = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) / r
            front = (th < 1.45) & (local[..., 2] > 0.03)
        else:
            z = local[..., 2].clamp(min=1e-6)
            q = (r / z) ** 2
            scaled = (1 + q * (k1 + q * (k2 + q * k3))) / z
            front = local[..., 2] > 0.03
        return self.focal * local[..., :2] * scaled[..., None] + centre, front


def surface_samples(model: object, parts: list, total: int, seed: int = 0) -> dict[str, np.ndarray]:
    """`{body name: [n, 3]}` points on each body's visual surface (body frame), `total` over the
    robot by area (20-250 per body); bodies named `*body_link0` (a vendor torso) left out."""

    rng = np.random.default_rng(seed)
    per: dict[str, list[np.ndarray]] = {}
    for body, vertices, faces in parts:
        name = model.body(body).name  # type: ignore[attr-defined]
        if name == "world" or name.endswith("body_link0"):
            continue
        per.setdefault(name, []).append(vertices[faces])
    tris = {n: np.concatenate(v) for n, v in per.items()}
    areas = {
        n: np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        for n, t in tris.items()
    }
    whole = sum(a.sum() for a in areas.values())
    out = {}
    for name, tri in tris.items():
        a = areas[name]
        if a.sum() <= 0:
            continue
        n = int(np.clip(total * a.sum() / whole, 20, 250))
        k = rng.choice(len(tri), n, p=a / a.sum())
        u = rng.random((n, 2))
        flip = u.sum(1) > 1
        u[flip] = 1 - u[flip]
        t = tri[k]
        out[name] = t[:, 0] + u[:, :1] * (t[:, 1] - t[:, 0]) + u[:, 1:] * (t[:, 2] - t[:, 0])
    return out


def mask_terms(
    masks: dict[int, np.ndarray],
    frames: list[int],
    size: tuple[int, int],
    count: int,
    reduce: float = SCALE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distance transforms to each mask `[F, h, w]` and `count` mask pixels per frame
    `[F, count, 2]` (NaN for an empty mask), at 1 / `reduce` of the image `size`."""

    import cv2
    import torch

    h, w = (math.floor(n / reduce + 1e-6) for n in size)  # as `n // SCALE` at the priors' size
    rng = np.random.default_rng(0)
    distances, pixels = [], []
    for f in frames:
        m = cv2.resize((masks[f] > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
        distances.append(cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3))
        yx = np.argwhere(m)
        if len(yx) == 0:
            pixels.append(np.full((count, 2), np.nan))
            continue
        pick = rng.choice(len(yx), count, replace=len(yx) < count)
        pixels.append(yx[pick][:, ::-1] + 0.5)
    return (
        torch.tensor(np.array(distances), dtype=torch.float64),
        torch.tensor(np.array(pixels), dtype=torch.float64),
    )


def rotation(v: torch.Tensor) -> torch.Tensor:
    """Rotation matrices `[..., 3, 3]` of rotation vectors `[..., 3]`."""

    import torch

    th = v.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    k = v / th
    z = torch.zeros_like(k[..., 0])
    skew = torch.stack(
        [
            torch.stack([z, -k[..., 2], k[..., 1]], -1),
            torch.stack([k[..., 2], z, -k[..., 0]], -1),
            torch.stack([-k[..., 1], k[..., 0], z], -1),
        ],
        -2,
    )
    th = th[..., None]
    eye = torch.eye(3, dtype=v.dtype, device=v.device)
    return eye + torch.sin(th) * skew + (1 - torch.cos(th)) * skew @ skew


def jittered(
    seeds: list[tuple[np.ndarray, np.ndarray]], count: int, rng: np.random.Generator
) -> list[tuple[np.ndarray, np.ndarray]]:
    """`count` starts cycling over `seeds`, each turned ~5° and moved ~5 cm at random."""

    out = []
    for i in range(count):
        r, t = seeds[i % len(seeds)]
        v = rng.normal(size=3) * math.radians(5.0)
        th = float(np.linalg.norm(v))
        k = v / max(th, 1e-12)
        skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        turn = np.eye(3) + math.sin(th) * skew + (1 - math.cos(th)) * skew @ skew
        out.append((r @ turn, t + rng.normal(size=3) * 0.05))
    return out


def pose_of(r: np.ndarray, t: np.ndarray) -> list[float]:
    """`[x, y, z, qw, qx, qy, qz]` of a camera-to-base rotation (OpenCV axes) and position."""

    m = r
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = [0.0] * 4
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    if q[0] < 0:
        q = [-v for v in q]
    return [round(float(v), 6) for v in (*t, *q)]


def write(root: Path, camera: str, rows: list[dict]) -> None:
    """Fitted episodes into the episodes table: a row per (episode, camera) added where
    missing, `sil_loss.<camera>` on it, and the pose columns where kept."""

    if not rows:
        return
    import pyarrow as pa
    import pyarrow.parquet as pq

    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    table = pq.read_table(path) if path.exists() else None
    have = set()
    if table is not None:
        have = set(zip(table["episode"].to_pylist(), table["camera"].to_pylist(), strict=True))
    new = [r["episode"] for r in rows if (r["episode"], camera) not in have]
    if new:
        added = pa.table(
            {
                "episode": pa.array(new, pa.int64()),
                "camera": pa.array([camera] * len(new), pa.string()),
                **{k: pa.array([None] * len(new), pa.float64()) for k in ("fx", "fy", "cx", "cy")},
            }
        )
        table = (
            added if table is None else pa.concat_tables([table, added], promote_options="default")
        )
    assert table is not None
    by_episode = {r["episode"]: r for r in rows}
    numbers, cameras = table["episode"].to_pylist(), table["camera"].to_pylist()

    def column(name: str, value: object) -> None:
        nonlocal table
        assert table is not None
        old = table[name].to_pylist() if name in table.column_names else [None] * len(numbers)
        values = [
            value(by_episode[e]) if c == camera and e in by_episode else v  # type: ignore[operator]
            for e, c, v in zip(numbers, cameras, old, strict=True)
        ]
        array = pa.array(values, pa.float64())
        if name in table.column_names:
            table = table.set_column(table.column_names.index(name), name, array)
        else:
            table = table.append_column(name, array)

    column(LOSS + camera, lambda r: r["loss"])
    for i, key in enumerate(POSE):
        column(key, lambda r, i=i: None if r["pose"] is None else r["pose"][i])
    table = table.sort_by([("episode", "ascending"), ("camera", "ascending")])
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)
