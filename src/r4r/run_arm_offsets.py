"""Per-run arm joint offsets from SAM 3 robot masks of a head camera (DreamDojo GR-1).

The GR-1 teleop record reads its arm joint zeros differently after every power-up: the offset
that puts the drawn arm on the real one is the same for every episode of one recording run
(`source/trajectory_id` without its episode counter) and differs between runs, even runs of one
day (`experiments/shift-fixes/FIXED.md`, 'dreamdojo-gr1 arm runs'). The offsets are fitted per
run from the run's own images, no clicks:

1. **Frames.** `episodes` episodes of the run (at least `min_length` frames, spread over the
   run), `frames` frames each between `span` of the episode (never the first or last frame),
   where both drawn wrists are in view.
2. **Masks.** SAM 3 "robot arm" on those frames (`r4r segment`, on a GPU).
3. **Sides.** Per frame, each mask pixel within `band` px of a drawn arm (priors' joints)
   goes to the nearer drawn arm.
4. **Fit.** Per arm, the offsets of `joints` (shoulder pitch / roll / yaw, elbow) minimise the
   mean symmetric chamfer between the drawn arm (points on the visual meshes of its bodies,
   projected through the route's camera and lens) and that arm's mask, compared by their centre
   lines (skeletons: the description's shells are thinner than the real arm's), each distance clipped
   at `clip` px, plus a Gaussian prior of `prior_deg`; Nelder-Mead from zero.
   Plus the along-the-arm term (`tip_weight`): the arm masks' distal end against the drawn
   arm's along the drawn forearm (outline chamfers barely see an arm drawn slid along itself;
   a real end beyond the drawn one is down-weighted, `tip_back`: often a held object).
5. **Gates** (per arm): an arm whose chamfer at zero is under `min_before` and whose drawn end
   is within `min_tip` of the real one is left at zero, not flagged; else at least
   `min_frames` usable frames; the fitted chamfer at most `max_chamfer` px, the ends within
   `max_tip`, and better than at zero (chamfer + end) by `min_gain` px; every offset within `max_deg`;
   the fits on the even and on the odd episodes alone put the wrist within `agree_px` of
   each other on every frame (median). Per-episode mode (a run with one usable episode):
   `single_frames` frames of it, and the halves are its even and odd frames in time order. An arm that fails keeps zero offsets.

Written into the episodes table for every episode of the run: `offset.<joint>` (rad, on top of
the priors' and station offsets; null unless applied), `offset_fit` (`applied`, `gated: ...`
per arm, `no view`, `failed: ...`) and `offset_flag` (why an arm was not applied, else null),
which `r4r reconstruct` carries as the episode's `arm_flag` (exported `r4r/arm_flag`).

    python -m r4r.run_arm_offsets select DATASET OUT.json [--runs R ...] [--limit N]
    python -m r4r.run_arm_offsets fit DATASET SELECTION.json MASKS/ OUT.jsonl [--write]
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from r4r.produce import SetupContext

STATUS = "offset_fit"
FLAG = "offset_flag"


@dataclass(frozen=True, slots=True)
class RunConfig:
    """The fit's settings (`setup` options of `priors/production.json`)."""

    camera: str = "ego"
    # The run of an episode: this `meta/episodes` column with its last `-<counter>` removed,
    # or (`station...`) a setup key of the priors episodes table, e.g. `station.top_head`
    column: str = "source/trajectory_id"
    sides: tuple[str, ...] = ("left", "right")
    joints: tuple[str, ...] = (
        "{side}_shoulder_pitch_joint",
        "{side}_shoulder_roll_joint",
        "{side}_shoulder_yaw_joint",
        "{side}_elbow_pitch_joint",
    )
    # Bodies drawn for an arm (regex on body names, `{side}` and `{S}` filled)
    bodies: str = r"^({side}_(upper_arm_yaw|lower_arm|hand)|{S}_)"
    wrist: str = "{S}_hand_base_link"
    episodes: int = 4
    frames: int = 3
    # Per-episode mode: a run with a single usable episode (e.g. one episode per run) gets this
    # many frames of it, and its halves' agreement compares the fits on its even and odd frames
    # (in time order) instead of its even and odd episodes
    single_frames: int = 12
    min_length: int = 40
    span: tuple[float, float] = (0.15, 0.85)
    margin: float = 20.0  # px: a wrist this far inside the frame is in view
    band: float = 100.0
    clip: float = 40.0
    prior_deg: float = 10.0
    points: int = 300  # per body
    iterations: int = 160
    min_frames: int = 6
    # An arm whose drawing already matches (chamfer at zero below this, px) is left at zero and
    # not flagged: the description's shells differ from the real arm's, so a fit of a matching
    # arm moves it by that bias (5-15 px) instead of fixing it
    min_before: float = 6.0
    max_chamfer: float = 10.0
    min_gain: float = 0.5
    max_deg: float = 35.0
    agree_px: float = 10.0
    prompt: str = "robot arm"
    # How drawn and real arms are compared: `outline` (silhouette edges) or `skeleton` (centre
    # lines); `inflate`: the drawn bodies scaled across their long axis by this factor (arm
    # links) and isotropically by `inflate_hand` (hand and fingers), for a description whose
    # shells are thinner than the real robot's
    match: str = "outline"
    # A second SAM 3 prompt for the hands (None: arms only): the drawn hand (`hand_bodies`) is
    # matched to that arm's hand mask with weight `hand_weight`, and the trigger (`min_before`)
    # is on the hand's chamfer at zero (the arm masks' outline matches the drawing even when
    # the hand is drawn 30-70 px off, e.g. along a foreshortened arm)
    # Along-the-arm term: the arm's distal end (98th percentile of the arm's mask pixels along
    # the drawn forearm, elbow to wrist) against the drawn arm's; outline chamfers barely see a
    # drawing slid along the arm (the forearm shell is long and straight). `tip_weight` x the
    # mean |difference| is added to the fit's cost; `min_tip` (px, median |difference| at zero)
    # also triggers a fit
    tip_weight: float = 1.0
    # a real end beyond the drawn one is often a held object in the mask: weighted down
    tip_back: float = 0.25
    min_tip: float = 8.0
    max_tip: float = 10.0  # |distal-end difference| after the fit (px)
    elbow: str = "{side}_lower_arm_pitch_link"
    # Runs flagged whatever their fit (validation found them over the bar): "run|reason"
    flag_runs: tuple[str, ...] = ()
    hand_prompt: str | None = None
    hand_bodies: str = r"^{S}_"
    hand_weight: float = 1.0
    min_before_hand: float = 6.0
    inflate: float = 1.7
    inflate_hand: float = 1.25
    note: str = ""  # documentation only

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> RunConfig:
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(options) - names
        if unknown:
            raise ValueError(f"run_arm_offsets: unknown options {sorted(unknown)}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in options.items()})

    def joint_names(self, side: str) -> list[str]:
        return [j.format(side=side) for j in self.joints]


def run_name(value: str) -> str:
    """A recording run's name from an episode's trajectory id (its last `-<counter>` removed),
    made safe as a file name."""

    stem = re.sub(r"-\d+$", "", str(value))
    return re.sub(r"[^A-Za-z0-9_.-]", "_", stem)


def runs(root: Path, config: RunConfig) -> dict[str, list[tuple[int, int]]]:
    """Run name -> its episodes (episode, length), in episode order."""

    import pandas as pd

    files = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
    if config.column.startswith("station"):
        # the priors episodes table's setup key (Kai0: `station.top_head` = c<chunk>-f<file>)
        from r4r.data.priors import episode_table_path

        lengths = pd.concat(
            [pd.read_parquet(f, columns=["episode_index", "length"]) for f in files]
        )
        keys = pd.read_parquet(episode_table_path(root), columns=["episode", config.column])
        keys = keys.dropna().drop_duplicates("episode")
        table = lengths.merge(keys, left_on="episode_index", right_on="episode")
    else:
        table = pd.concat(
            [pd.read_parquet(f, columns=["episode_index", "length", config.column]) for f in files]
        )
    out: dict[str, list[tuple[int, int]]] = {}
    for e, n, tid in zip(table.episode_index, table.length, table[config.column], strict=True):
        out.setdefault(run_name(tid), []).append((int(e), int(n)))
    return {k: sorted(v) for k, v in out.items()}


def spread(items: list[Any], count: int) -> list[Any]:
    """`count` items spread over `items` (all when fewer)."""

    if len(items) <= count:
        return list(items)
    picks = np.linspace(0, len(items) - 1, count + 2)[1:-1] if count > 1 else [len(items) // 2]
    return [items[int(round(i))] for i in picks]


# --- one episode's frames, joints and camera -------------------------------------------------


@dataclass(slots=True)
class _Arms:
    """What the fit shares across a dataset: the robot, its arm surfaces, joint indices."""

    robot: Any
    points: dict[str, list[tuple[int, np.ndarray]]]
    joints: dict[str, list[int]]
    wrist: dict[str, int]


_ARMS: dict[str, _Arms] = {}


def _arms(route: Any, config: RunConfig) -> _Arms:
    import torch

    from r4r.rago.robot import CameraMount, body_mounts, compile_model, load_robot
    from r4r.viz.overlay import surfaces

    rig = route.rig
    key = (f"{rig.loaded[0].robot} {config.bodies} {config.points} {config.inflate} "
           f"{config.inflate_hand} {config.hand_prompt} {config.hand_bodies}")
    if key in _ARMS:
        return _ARMS[key]
    mounts = tuple(CameraMount.from_prior(c.name, c.prior, c.mount, c.moving) for c in rig.streams)
    bodies = body_mounts(rig.loaded[0].priors)
    robot = load_robot(Path(rig.loaded[0].robot), cameras=mounts, bodies=bodies)
    robot = robot.to("cpu", torch.float64)
    model = compile_model(rig.loaded[0].robot, None, mounts, bodies, visual=True)
    rng = np.random.default_rng(0)
    points: dict[str, list[tuple[int, np.ndarray]]] = {s: [] for s in config.sides}
    patterns = {
        s: re.compile(config.bodies.format(side=s, S=s[0].upper())) for s in config.sides
    }
    for b, v, f in surfaces(model, None):
        name = robot.body_names[b]
        for s, pattern in patterns.items():
            if pattern.search(name):
                p = np.r_[v, v[f].mean(1)]
                p = p[rng.choice(len(p), min(len(p), config.points), replace=False)]
                p = _inflated(p, config.inflate_hand if name[0].isupper() else config.inflate,
                              hand=name[0].isupper())  # fmt: skip
                points[s].append((int(b), p))
    if config.hand_prompt:
        for s in config.sides:
            pattern = re.compile(config.hand_bodies.format(side=s, S=s[0].upper()))
            points[f"{s}:hand"] = [(b, p) for b, p in points[s] if pattern.search(robot.body_names[b])]
    joints = {
        s: [robot.joint_qpos[robot.joint_names.index(j)] for j in config.joint_names(s)]
        for s in config.sides
    }
    joints |= {f"{s}:hand": joints[s] for s in config.sides}
    wrist = {s: robot.body(config.wrist.format(S=s[0].upper(), side=s)) for s in config.sides}
    _ARMS[key] = _Arms(robot, points, joints, wrist)
    return _ARMS[key]


def _inflated(p: np.ndarray, factor: float, hand: bool) -> np.ndarray:
    """Body points scaled about their centroid: isotropically (`hand`) or across their long
    axis (the principal direction kept)."""

    if factor == 1.0 or len(p) < 3:
        return p
    c = p.mean(0)
    if hand:
        return c + factor * (p - c)
    d = p - c
    axis = np.linalg.svd(d, full_matrices=False)[2][0]
    along = (d @ axis)[:, None] * axis
    return c + along + factor * (d - along)


def _route(steps: Any, root: Path, episode: int) -> tuple[Any, Any]:
    """The episode's route and its joints without the episode's own (table) offsets: the fit
    starts from the priors and stations, so a refit does not compound."""

    from r4r.data.priors import load_episode_record

    r = steps.route(episode)
    arms = _arms(r, steps_config(steps))
    q = r.qpos.detach().cpu().double().clone()
    own = load_episode_record(root, episode)
    for joint, value in ({} if own is None else own.joint_offsets).items():
        if joint in arms.robot.joint_names:
            q[:, arms.robot.joint_qpos[arms.robot.joint_names.index(joint)]] -= value
    return r, q


_CONFIG: dict[int, RunConfig] = {}


def steps_config(steps: Any) -> RunConfig:
    return _CONFIG.get(id(steps), RunConfig())


def _uv(route: Any, camera: int, t: int, world: np.ndarray, keep: bool = False) -> Any:
    """Pixels of world points [N, 3] in camera `camera` at frame `t` (the route's lens). Points
    behind the camera or past the lens model's fold (radial k1 < 0: the polynomial turns back
    at r = 1 / sqrt(3 |k1|), mapping points outside the view into it) are dropped; `keep`: also
    return the mask of the points kept."""

    import torch

    from r4r.geometry.camera import project

    cam = np.linalg.inv(route.poses[camera, t].detach().cpu().double().numpy())
    local = world @ cam[:3, :3].T + cam[:3, 3]
    ok = local[:, 2] > 0.02
    K = route.intrinsics[camera].detach().cpu().double()
    lens = route.lens
    if lens is not None and not bool(lens.fisheye[camera]):
        k1 = float(lens.distortion[camera][0])
        if k1 < 0:
            z = np.maximum(local[:, 2], 1e-6)
            r = np.hypot(local[:, 0] / z, local[:, 1] / z)
            ok &= r < 0.95 / math.sqrt(3 * -k1)
    local = local[ok]
    if lens is None:
        p = local @ K.numpy().T
        uv = p[:, :2] / p[:, 2:3]
    else:
        uv = project(
            K, torch.tensor(local), lens.distortion[camera].cpu().double(),
            lens.fisheye[camera].cpu(),
        ).numpy()  # fmt: skip
    return (uv, ok) if keep else uv


def _drawn(arms: _Arms, W: np.ndarray, side: str) -> np.ndarray:
    """World points [N, 3] of one arm's surfaces under body poses W [L, 4, 4]."""

    return np.concatenate([p @ W[b, :3, :3].T + W[b, :3, 3] for b, p in arms.points[side]])


def _silhouette(
    arms: _Arms, route: Any, camera: int, t: int, W: np.ndarray, side: str,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """One arm's drawn silhouette (union of each body's projected convex hull, uint8) and its
    projected surface points [N, 2]."""

    import cv2

    h, w = shape
    out = np.zeros((h, w), np.uint8)
    pts = []
    for b, p in arms.points[side]:
        uv = _uv(route, camera, t, p @ W[b, :3, :3].T + W[b, :3, 3])
        if len(uv) < 3:
            continue
        pts.append(uv)
        hull = cv2.convexHull(np.round(np.clip(uv, -4 * w, 4 * w)).astype(np.int32))
        cv2.fillConvexPoly(out, hull, 1)
    return out, (np.concatenate(pts) if pts else np.zeros((0, 2)))


def select(
    root: Path, names: list[str], config: RunConfig
) -> dict[str, dict[str, list[int]]]:
    """Per run: episode -> frames to mask (`r4r segment` selection, the run as its setup)."""

    from r4r.cli import Reconstruct
    from r4r.rago.kinematics import apply_couplings, forward_kinematics

    steps = Reconstruct(str(root), check="off", uncalibrated="nan")
    _CONFIG[id(steps)] = config
    every = runs(root, config)
    out: dict[str, dict[str, list[int]]] = {}
    for name in names:
        candidates = [e for e, n in every.get(name, []) if n >= config.min_length]
        chosen: dict[str, list[int]] = {}
        picked = spread(candidates, config.episodes)
        count = config.frames if len(picked) > 1 else config.single_frames
        for e in picked:
            try:
                r, q = _route(steps, root, e)
            except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
                print(f"{name} {e}: skipped ({type(error).__name__}: {error})")
                continue
            arms = _arms(r, config)
            ci = r.rig.names.index(config.camera)
            W = forward_kinematics(arms.robot, apply_couplings(arms.robot, q)).numpy()
            T = len(q)
            h, w = r.rig.streams[ci].size
            lo, hi = max(1, int(T * config.span[0])), min(T - 2, int(T * config.span[1]))
            ok = []
            for t in range(lo, hi + 1):
                uv = [_uv(r, ci, t, W[t, arms.wrist[s], :3, 3][None]) for s in config.sides]
                m = config.margin
                if all(
                    len(u) and m < u[0, 0] < w - m and m < u[0, 1] < h - m for u in uv
                ):
                    ok.append(t)
            if ok:
                chosen[str(e)] = [int(t) for t in spread(ok, count)]
        if chosen:
            out[name] = chosen
    return out


# --- the fit -------------------------------------------------------------------------------


def thin(mask: np.ndarray) -> np.ndarray:
    """The one-pixel skeleton of a binary mask (Zhang-Suen thinning, within its bounding box)."""

    out = np.zeros_like(mask, dtype=np.uint8)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return out
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    img = np.pad((mask[y0:y1, x0:x1] > 0).astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
            p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
            p8, p9 = img[1:-1, :-2], img[:-2, :-2]
            ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            b = sum(ring[:8])
            a = sum(((ring[k] == 0) & (ring[k + 1] == 1)).astype(np.uint8) for k in range(8))
            if step == 0:
                c, d = p2 * p4 * p6, p4 * p6 * p8
            else:
                c, d = p2 * p4 * p8, p2 * p6 * p8
            drop = (img[1:-1, 1:-1] == 1) & (b >= 2) & (b <= 6) & (a == 1) & (c == 0) & (d == 0)
            if drop.any():
                img[1:-1, 1:-1][drop] = 0
                changed = True
        if not changed:
            break
    out[y0:y1, x0:x1] = img[1:-1, 1:-1]
    return out


@dataclass(slots=True)
class _Frame:
    episode: int
    t: int
    route: Any
    camera: int
    q: Any  # [J] torch
    real: dict[str, np.ndarray]  # side -> its mask (uint8)
    dt: dict[str, np.ndarray]  # side -> distance to its mask (px)
    edge: dict[str, np.ndarray]  # side -> mask edge pixels [N, 2] (x, y)


def _frames(
    root: Path, selection: dict[str, list[int]], masks: dict[int, dict[int, np.ndarray]],
    config: RunConfig, hands: dict[int, dict[int, np.ndarray]] | None = None,
) -> tuple[list[_Frame], _Arms | None]:  # fmt: skip
    """The run's usable frames, each mask split into its arms at the priors' joints."""

    import cv2

    from r4r.cli import Reconstruct
    from r4r.rago.kinematics import apply_couplings, forward_kinematics

    steps = Reconstruct(str(root), check="off", uncalibrated="nan")
    _CONFIG[id(steps)] = config
    out, arms = [], None
    for key, frames in selection.items():
        e = int(key)
        if e not in masks:
            continue
        r, q = _route(steps, root, e)
        arms = _arms(r, config)
        ci = r.rig.names.index(config.camera)
        W = forward_kinematics(arms.robot, apply_couplings(arms.robot, q)).numpy()
        for t in frames:
            if t not in masks[e] or t <= 0 or t >= len(q) - 1:
                continue
            mask = (masks[e][t] > 127).astype(np.uint8)
            shape = mask.shape
            near = {}
            for s in config.sides:
                drawn, _ = _silhouette(arms, r, ci, t, W[t], s, shape)
                near[s] = cv2.distanceTransform(1 - drawn, cv2.DIST_L2, 3)
            real, dt, edge = {}, {}, {}
            for s in config.sides:
                others = [near[o] for o in config.sides if o != s]
                mine = (near[s] < config.band) & np.all([near[s] <= o for o in others], 0)
                part = (mask & mine).astype(np.uint8)
                # the arm's centre line: the drawn arms are thinner than the real ones
                # (description shells), so outlines would pull the fit; skeletons do not
                part = cv2.morphologyEx(part, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                line = thin(part) if config.match == "skeleton" else part
                real[s] = part
                dt[s] = cv2.distanceTransform(1 - line, cv2.DIST_L2, 3)
                if config.match == "skeleton":
                    edge[s] = np.argwhere(line > 0)[:, ::-1]
                else:
                    edge[s] = np.argwhere(cv2.Canny(part * 255, 50, 150) > 0)[:, ::-1]
            if hands is not None and config.hand_prompt:
                hmask = (hands.get(e, {}).get(t, np.zeros_like(mask)) > 127).astype(np.uint8)
                hnear = {}
                for s in config.sides:
                    drawn, _ = _silhouette(arms, r, ci, t, W[t], f"{s}:hand", shape)
                    hnear[s] = cv2.distanceTransform(1 - drawn, cv2.DIST_L2, 3)
                for s in config.sides:
                    others = [hnear[o] for o in config.sides if o != s]
                    mine = (hnear[s] < config.band) & np.all([hnear[s] <= o for o in others], 0)
                    part = cv2.morphologyEx((hmask & mine).astype(np.uint8), cv2.MORPH_OPEN,
                                            np.ones((5, 5), np.uint8))  # fmt: skip
                    k = f"{s}:hand"
                    real[k] = part
                    dt[k] = cv2.distanceTransform(1 - part, cv2.DIST_L2, 3)
                    edge[k] = np.argwhere(cv2.Canny(part * 255, 50, 150) > 0)[:, ::-1]
            out.append(_Frame(e, int(t), r, ci, q[t], real, dt, edge))
    return out, arms


def _scores(
    frames: list[_Frame], arms: _Arms, side: str, x: np.ndarray, clip: float | None,
    skeleton: bool = False,
) -> list[float | None]:  # fmt: skip
    """Per frame, the symmetric chamfer (px; mean of both directions, distances clipped at
    `clip`) of one arm with offsets `x`; None where the arm or its mask is not in view."""

    import cv2
    import torch

    from r4r.rago.kinematics import apply_couplings, forward_kinematics

    q = torch.stack([f.q for f in frames]).clone()
    for i, v in zip(arms.joints[side], x, strict=True):
        q[:, i] += float(v)
    W = forward_kinematics(arms.robot, apply_couplings(arms.robot, q)).numpy()
    out: list[float | None] = []
    for k, f in enumerate(frames):
        real = f.real[side]
        h, w = real.shape
        if real.sum() < (80 if side.endswith(":hand") else 200):
            out.append(None)
            continue
        drawn, uv = _silhouette(arms, f.route, f.camera, f.t, W[k], side, (h, w))
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        if inside.sum() < 50:
            out.append(None)
            continue
        # the drawn centre line against the mask's, and the mask's against the drawing's
        line = thin(drawn) if skeleton else drawn
        ring = np.argwhere((line if skeleton else cv2.Canny(drawn * 255, 50, 150)) > 0)
        a = f.dt[side][ring[:, 0], ring[:, 1]] if len(ring) else np.zeros(1)
        dd = cv2.distanceTransform(1 - line, cv2.DIST_L2, 3)
        eg = f.edge[side]
        b = dd[eg[:, 1], eg[:, 0]] if len(eg) else np.zeros(1)
        if clip is not None:
            a, b = np.minimum(a, clip), np.minimum(b, clip)
        out.append(0.5 * (float(a.mean()) + float(b.mean())))
    return out


def _tips(
    frames: list[_Frame], arms: _Arms, side: str, x: np.ndarray, elbow: int, border: float = 12.0
) -> list[float | None]:  # fmt: skip
    """Per frame, the drawn arm's distal end minus the real one's (px, along the drawn forearm
    direction); None where the arm or its mask is not in view."""

    import torch

    from r4r.rago.kinematics import apply_couplings, forward_kinematics

    q = torch.stack([f.q for f in frames]).clone()
    for i, v in zip(arms.joints[side], x, strict=True):
        q[:, i] += float(v)
    W = forward_kinematics(arms.robot, apply_couplings(arms.robot, q)).numpy()
    out: list[float | None] = []
    for k, f in enumerate(frames):
        real = f.real[side]
        if real.sum() < 200:
            out.append(None)
            continue
        ends = _uv(f.route, f.camera, f.t, np.stack([W[k, elbow, :3, 3], W[k, arms.wrist[side], :3, 3]]))
        if len(ends) < 2 or np.linalg.norm(ends[1] - ends[0]) < 5:
            out.append(None)
            continue
        axis = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
        drawn, _ = _silhouette(arms, f.route, f.camera, f.t, W[k], side, real.shape)
        pa = np.argwhere(drawn > 0)[:, ::-1]
        a = pa @ axis
        b = np.argwhere(real > 0)[:, ::-1] @ axis
        if len(a) < 50:
            out.append(None)
            continue
        # the end must be inside the frame: a mask cut by the border reads as a short arm
        end = pa[a >= np.percentile(a, 98)].mean(0)
        h, w = real.shape
        if not (border < end[0] < w - border and border < end[1] < h - border):
            out.append(None)
            continue
        out.append(float(np.percentile(a, 98) - np.percentile(b, 98)))
    return out


def _wrists(frames: list[_Frame], arms: _Arms, side: str, x: np.ndarray) -> np.ndarray:
    """Per frame, the drawn wrist pixel [F, 2] with offsets `x`."""

    import torch

    from r4r.rago.kinematics import apply_couplings, forward_kinematics

    q = torch.stack([f.q for f in frames]).clone()
    for i, v in zip(arms.joints[side], x, strict=True):
        q[:, i] += float(v)
    W = forward_kinematics(arms.robot, apply_couplings(arms.robot, q)).numpy()
    out = []
    for k, f in enumerate(frames):
        uv = _uv(f.route, f.camera, f.t, W[k, arms.wrist[side], :3, 3][None])
        out.append(uv[0] if len(uv) else np.full(2, np.nan))
    return np.array(out)


def nelder_mead(f: Any, x: np.ndarray, step: float, iterations: int) -> np.ndarray:
    """Minimise `f` from `x` (simplex of side `step`)."""

    n = len(x)
    S = [x] + [x + step * e for e in np.eye(n)]
    F = [f(p) for p in S]
    for _ in range(iterations):
        o = np.argsort(F)
        S, F = [S[i] for i in o], [F[i] for i in o]
        if abs(F[-1] - F[0]) < 1e-3 and np.abs(np.array(S) - S[0]).max() < 2e-4:
            break
        c = np.mean(S[:-1], 0)
        xr = c + (c - S[-1])
        fr = f(xr)
        if fr < F[0]:
            xe = c + 2 * (c - S[-1])
            fe = f(xe)
            S[-1], F[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[-2]:
            S[-1], F[-1] = xr, fr
        else:
            xc = c + 0.5 * (S[-1] - c)
            fc = f(xc)
            if fc < F[-1]:
                S[-1], F[-1] = xc, fc
            else:
                S = [S[0]] + [S[0] + 0.5 * (p - S[0]) for p in S[1:]]
                F = [F[0]] + [f(p) for p in S[1:]]
    return S[int(np.argmin(F))]


def _combined(
    frames: list[_Frame], arms: _Arms, side: str, x: np.ndarray, config: RunConfig,
    clip: float | None,
) -> float:  # fmt: skip
    """The mean arm chamfer plus `hand_weight` x the mean hand chamfer (with a hand prompt)."""

    sk = config.match == "skeleton"
    a = [v for v in _scores(frames, arms, side, x, clip, sk) if v is not None]
    total = float(np.mean(a)) if a else (clip or 40.0)
    if config.tip_weight:
        elbow = arms.robot.body(config.elbow.format(side=side))
        t = np.array([v for v in _tips(frames, arms, side, x, elbow) if v is not None])
        if len(t):
            c = clip or 1e9
            one = np.minimum(np.maximum(t, 0), c) + config.tip_back * np.minimum(np.maximum(-t, 0), c)
            total += config.tip_weight * float(one.mean())
    if config.hand_prompt and f"{side}:hand" in frames[0].real:
        h = [v for v in _scores(frames, arms, f"{side}:hand", x, clip, False) if v is not None]
        total += config.hand_weight * (float(np.mean(h)) if h else (clip or 40.0))
    return total


def halves(frames: list[Any]) -> list[list[Any]]:
    """The two halves for the agreement gate: the even and the odd episodes of the run, or, with
    a single episode (per-episode mode), its even and odd frames in time order."""

    eps = sorted({f.episode for f in frames})
    if len(eps) > 1:
        return [[f for f in frames if eps.index(f.episode) % 2 == p] for p in (0, 1)]
    order = sorted(range(len(frames)), key=lambda k: frames[k].t)
    rank = {k: i for i, k in enumerate(order)}
    return [[f for k, f in enumerate(frames) if rank[k] % 2 == p] for p in (0, 1)]


def _fit_side(
    frames: list[_Frame], arms: _Arms, side: str, config: RunConfig, start: np.ndarray
) -> np.ndarray:
    prior = math.radians(config.prior_deg)

    def cost(x: np.ndarray) -> float:
        return _combined(frames, arms, side, x, config, config.clip) + float(((x / prior) ** 2).sum())

    return nelder_mead(cost, start, 0.05, config.iterations)


def fit_run(
    root: Path, name: str, selection: dict[str, list[int]],
    masks: dict[int, dict[int, np.ndarray]], config: RunConfig,
    hands: dict[int, dict[int, np.ndarray]] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """One run's fit and gates (module doc): per arm `deg` (offsets, degrees), `status`,
    chamfer before / after, halves' wrist agreement."""

    began, began_cpu = time.perf_counter(), time.process_time()
    frames, arms = _frames(root, selection, masks, config, hands)
    record: dict[str, Any] = {"run": name, "episodes": sorted(int(e) for e in selection)}
    if arms is None or not frames:
        return record | {"status": "no view", "arms": {}}
    sides: dict[str, Any] = {}
    for side in config.sides:
        zero = np.zeros(len(config.joints))
        before = [v for v in _scores(frames, arms, side, zero, None, config.match == "skeleton")]
        usable = [k for k, v in enumerate(before) if v is not None]
        entry: dict[str, Any] = {"frames": len(usable)}
        if len(usable) < config.min_frames:
            sides[side] = entry | {"status": f"gated: {len(usable)} frames"}
            continue
        use = [frames[k] for k in usable]
        b0 = float(np.median([before[k] for k in usable]))
        use_hand = bool(config.hand_prompt) and f"{side}:hand" in use[0].real
        if use_hand:
            hb = [v for v in _scores(use, arms, f"{side}:hand", zero, None) if v is not None]
            h0 = float(np.median(hb)) if hb else float("inf")
            entry |= {"hand_before_px": round(h0, 2), "hand_frames": len(hb)}
            quiet = b0 < config.min_before and h0 < config.min_before_hand
        else:
            quiet = b0 < config.min_before
        elbow = arms.robot.body(config.elbow.format(side=side))
        tb = [v for v in _tips(use, arms, side, zero, elbow) if v is not None]
        t0 = float(np.median(tb)) if tb else 0.0  # signed: drawn beyond the real end
        entry |= {"tip_before_px": round(t0, 2), "tip_signed_px": round(float(np.median(tb)), 2) if tb else None}
        quiet = quiet and t0 < config.min_tip
        if quiet:
            sides[side] = entry | {"before_px": round(b0, 2), "status": "zero"}
            continue
        x = _fit_side(use, arms, side, config, zero)
        after = [v for v in _scores(use, arms, side, x, None, config.match == "skeleton") if v is not None]
        a0 = float(np.median(after)) if after else float("inf")
        ta = [v for v in _tips(use, arms, side, x, elbow) if v is not None]
        entry["tip_after_px"] = round(float(np.median(ta)), 2) if ta else None
        if use_hand:
            ha = [v for v in _scores(use, arms, f"{side}:hand", x, None) if v is not None]
            entry["hand_after_px"] = round(float(np.median(ha)), 2) if ha else None
        half = halves(use)
        if all(len(h) >= 2 for h in half):
            xa, xb = (_fit_side(h, arms, side, config, x) for h in half)
            agree = float(np.nanmedian(np.linalg.norm(
                _wrists(use, arms, side, xa) - _wrists(use, arms, side, xb), axis=1)))  # fmt: skip
        else:
            agree = float("inf")
        deg = [round(math.degrees(v), 2) for v in x]
        reasons = []
        if a0 > config.max_chamfer:
            reasons.append(f"chamfer {a0:.1f} px")
        tip_after = entry.get("tip_after_px")
        gain_tip = (max(t0, 0.0) - abs(tip_after)) if tip_after is not None else 0.0
        if tip_after is not None and abs(tip_after) > config.max_tip:
            reasons.append(f"end {tip_after:.1f} px")
        gain = b0 - a0 + max(gain_tip, 0.0) + ((entry["hand_before_px"] - (entry.get("hand_after_px") or 0))
                          if use_hand and entry.get("hand_after_px") is not None else 0.0)  # fmt: skip
        if gain < config.min_gain:
            reasons.append(f"gain {gain:.1f} px")
        if use_hand and (entry.get("hand_after_px") or 1e9) > config.max_chamfer:
            reasons.append(f"hand chamfer {entry.get('hand_after_px')} px")
        if max(abs(d) for d in deg) > config.max_deg:
            reasons.append(f"offset {max(abs(d) for d in deg):.0f} deg")
        if not agree <= config.agree_px:
            reasons.append(f"halves {agree:.1f} px")
        shift = float(np.nanmedian(np.linalg.norm(
            _wrists(use, arms, side, x) - _wrists(use, arms, side, zero), axis=1)))  # fmt: skip
        sides[side] = entry | {
            "deg": deg, "before_px": round(b0, 2), "after_px": round(a0, 2),
            "halves_px": round(agree, 2), "wrist_shift_px": round(shift, 2),
            "status": "applied" if not reasons else "gated: " + ", ".join(reasons),
        }  # fmt: skip
    status = "; ".join(f"{s} {v['status']}" for s, v in sides.items())
    return record | {
        "status": status, "arms": sides, "frames": len(frames),
        "cpu": round(time.process_time() - began_cpu, 1),
        "seconds": round(time.perf_counter() - began, 1),
    }  # fmt: skip


# --- the episodes table --------------------------------------------------------------------


def write(table_path: Path, root: Path, results: list[dict], config: RunConfig) -> None:
    """Results into the episodes table, for every episode of each run (rows added for episodes
    without one): `offset.<joint>` of the applied arms, `offset_fit`, `offset_flag`; other
    episodes and columns keep their values."""

    import pandas as pd

    every = runs(root, config)
    table = pd.read_parquet(table_path) if table_path.exists() else pd.DataFrame({"episode": []})
    by_episode: dict[int, dict[str, Any]] = {}
    for r in results:
        values: dict[str, Any] = {STATUS: r["status"], FLAG: None}
        flags = []
        for side in config.sides:
            arm = r.get("arms", {}).get(side, {})
            ok = arm.get("status") == "applied"
            for joint, d in zip(config.joint_names(side), arm.get("deg") or [None] * len(config.joints), strict=True):
                values[f"offset.{joint}"] = round(math.radians(d), 6) if ok and d is not None else None
            if not ok and arm.get("status") != "zero":
                flags.append(f"{side} arm offsets not applied ({arm.get('status', r['status'])})")
        extra = {k: v for k, _, v in (x.partition("|") for x in config.flag_runs)}
        if r["run"] in extra:
            flags.append(extra[r["run"]] or "run flagged")
        values[FLAG] = "; ".join(flags) or None
        for e, _ in every.get(r["run"], []):
            by_episode[e] = values
    missing = sorted(set(by_episode) - set(int(e) for e in table["episode"]))
    if missing:
        extra = pd.DataFrame({"episode": missing})
        if "camera" in table.columns:
            extra["camera"] = config.camera
        table = pd.concat([table, extra], ignore_index=True)
    columns = sorted({k for v in by_episode.values() for k in v})
    for c in columns:
        if c not in table.columns:
            table[c] = pd.Series([None] * len(table), dtype="object")
        new = [by_episode.get(int(e), {}).get(c, old) if int(e) in by_episode else old
               for e, old in zip(table["episode"], table[c], strict=True)]  # fmt: skip
        if c.startswith("offset."):
            table[c] = pd.array(new, dtype="Float64")
        else:
            table[c] = pd.Series(new, dtype="object")
    table["episode"] = table["episode"].astype("int64")
    table = table.sort_values("episode", kind="stable").reset_index(drop=True)
    tmp = table_path.with_suffix(".parquet.tmp")
    table.to_parquet(tmp, index=False)
    tmp.replace(table_path)


def tried(table_path: Path) -> set[int]:
    """Episodes with a recorded attempt (`offset_fit` set)."""

    import pandas as pd

    if not table_path.exists():
        return set()
    table = pd.read_parquet(table_path)
    if STATUS not in table.columns:
        return set()
    return {int(e) for e, s in zip(table.episode, table[STATUS], strict=True) if s is not None}


def produce_stage(context: SetupContext, options: dict[str, Any]) -> None:
    """`r4r produce` setup stage `run_arm_offsets`: the runs of this worker's episodes without
    a recorded attempt (select, SAM 3 masks through `--gpu-run`, fit, gate, write)."""

    import os
    import shutil

    from r4r.data.priors import episode_table_path
    from r4r.produce import _locked
    from r4r.rago.segment import read

    config = RunConfig.from_options(options)
    root, path = context.root, episode_table_path(context.root)
    every = runs(root, config)
    of = {e: name for name, eps in every.items() for e, _ in eps}
    done = tried(path)
    names = sorted({of[e] for e in context.episodes if e in of and e not in done})
    print(f"run_arm_offsets: {len(names)} runs to fit")
    if not names:
        return
    work = context.target / f".run-arm-offsets-{names[0]}"
    masks = work / "masks" if context.masks is None else context.masks / config.camera
    masks.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)  # also with `--masks` elsewhere: the selection goes here
    chosen = select(root, names, config)
    selection = work / "selection.json"
    selection.write_text(json.dumps(chosen))
    began = time.perf_counter()
    if chosen:
        sam3 = os.environ.get("R4R_SAM3_PYTHON", "")
        context.gpu(
            ["segment", context.dataset, config.camera, str(selection), str(masks)]
            + (["--prompt", config.prompt] if config.prompt != "robot arm" else [])
            + (["--python", sam3] if sam3 else [])
        )
    gpu_s = time.perf_counter() - began
    if context.masks_only:
        return
    results = []
    for name in names:
        file = masks / f"{name}.npz"
        if name not in chosen or not file.exists():
            results.append({"run": name, "status": "no view", "arms": {}})
            continue
        try:
            r = fit_run(root, name, chosen[name], read(file), config)
        except (RuntimeError, ValueError, OSError) as error:
            r = {"run": name, "status": f"failed: {type(error).__name__}: {error}", "arms": {}}
        r["gpu_wall_s"] = round(gpu_s / len(names), 2)
        print(f"run_arm_offsets: {json.dumps(r)}")
        results.append(r)
    with _locked(context.target / ".run-arm-offsets.lock"):
        write(path, root, results, config)
        with (context.target / "run-arm-offsets.jsonl").open("a") as log:
            log.writelines(json.dumps(x) + "\n" for x in results)
    if context.masks is None:
        shutil.rmtree(work, ignore_errors=True)


def dataset_options(root: Path) -> dict[str, Any]:
    """The dataset's `run_arm_offsets` options from `priors/production.json` (none: {})."""

    from r4r.produce import steps_for

    steps = steps_for(f"{root.parent.parent.name}/{root.name}")
    found = next((s for s in steps.setup if s.stage == "run_arm_offsets"), None)
    return {} if found is None else {k: list(v) if isinstance(v, tuple) else v for k, v in found.options}


def main(argv: list[str] | None = None) -> None:
    import sys

    from r4r.cli import dataset_root
    from r4r.data.priors import episode_table_path
    from r4r.rago.segment import read

    args = list(sys.argv[1:] if argv is None else argv)
    command, dataset = args[0], args[1]
    root = dataset_root(dataset)
    config = RunConfig.from_options(dataset_options(root))
    if command == "select":
        out = Path(args[2])
        names = args[args.index("--runs") + 1 :] if "--runs" in args else sorted(runs(root, config))
        names = [n for n in names if not n.startswith("--")]
        if "--limit" in args:
            names = names[: int(args[args.index("--limit") + 1])]
        out.write_text(json.dumps(select(root, names, config)))
        return
    if command == "fit":
        selection, folder, out = json.loads(Path(args[2]).read_text()), Path(args[3]), Path(args[4])
        results = []
        for name, chosen in selection.items():
            file = folder / f"{name}.npz"
            if not file.exists():
                continue
            r = fit_run(root, name, chosen, read(file), config)
            print(json.dumps(r), flush=True)
            results.append(r)
            with out.open("a") as handle:
                handle.write(json.dumps(r) + "\n")
        if "--write" in args:
            write(episode_table_path(root), root, results, config)
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
