"""Setup stage `scene_register` of `r4r produce`: a static camera placed from the scene it shares
with the calibrated cameras riding on the robot (wrists), not from the robot it sees.

A static camera that sees little of the arm (a low front view where only the grippers poke in
at the edge, an exterior looking past the robot) has too few robot pixels for a silhouette fit
(`setup_episode_silhouette`), but it sees the same table, objects and walls as the wrist
cameras, whose poses forward kinematics gives in every frame. Per episode:

1. `frames` frames of the static camera and `wrist_frames` frames of each calibrated moving
   camera (role `wrist`), spread over the episode away from its ends, are encoded together by
   ARROW (`r4r.arrow`, a feed-forward multi-view correspondence model: `ifradlin/arrow`);
2. a grid of the static camera's pixels (every `stride` model pixels) is asked where it lies in
   every wrist frame (ARROW's `uv` and visibility at the wrist frame's time: the scene is taken
   as static, so a moved object or the arm itself are outliers left to step 4);
3. each pixel seen (visibility > `visible`) in at least `min_views` wrist frames is triangulated
   from those frames' known poses and lenses (linear, then kept when it reprojects within
   `tri_px` in its wrist frames and lies in front of them): a metric 3D point in the
   reconstruction's world frame (the base for a fixed-base robot);
4. the static camera's pose is the RANSAC PnP of those 2D-3D pairs (`pnp_px`), its focal and lens
   held at the priors' values.

Per setup (`setup_key`: the episodes table's `station`, or `station.<camera>`), up to `probes`
episodes are registered alone; the setup is placed when at least `agree` of them pass
(`min_inliers` inliers, median reprojection <= `max_px`) and their camera positions and
orientations lie within `agree_m` / `agree_deg` of their median. The pose then is one PnP over
every passing probe's inlier pairs, written to every episode of the setup that the route leaves
uncalibrated (`uncovered`) as its recorded pose (`x, y, z, qw, qx, qy, qz`, held: fast route). A
setup of one episode needs `single_inliers` inliers. A refused setup's episodes get the attempt
(`sil_loss.<camera>` = NaN) so a later run does not try them again.

Not in `priors/production.json`: it has placed no setup yet (2026-11-22). RoboMIND 2.0
agilex-5b28 front cameras (12 setups x 4 probes): Piper start-only stations agree to 4-9 cm /
4-9 deg, ARX low views scatter 15-45 cm (the ARX wrist mounts are unvalidated). Kai0 task_a
top_head (12 refused files x 4 probes, frames 8 / 16, stride 8): with `triangulate` 1 of 48
probes has a pose, with `arrow` 17 of 48 but they scatter by tens of centimetres. The wrists see
the cloth they fold, which moves and folds between frames, at a few centimetres: little of the
static scene the top camera sees. FIXED.md, '5b28 ARX front camera, scene registration' and
'kai0 task_a top_head, scene registration'.
"""

from __future__ import annotations

import itertools
import math
import shutil
import time
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from r4r.checks.scene import Scene
    from r4r.produce import SetupContext


@dataclass(frozen=True, slots=True)
class Options:
    camera: str
    # The moving cameras used (empty: every calibrated camera of role `wrist`)
    wrists: tuple[str, ...] = ()
    setup_key: str = "station"
    uncovered: bool = True
    probes: int = 4
    agree: int = 2
    agree_m: float = 0.05
    agree_deg: float = 3.0
    frames: int = 4
    wrist_frames: int = 8
    edge: int = 30  # frames kept away from either end
    stride: int = 12
    visible: float = 0.5
    min_views: int = 3
    tri_px: float = 4.0
    pnp_px: float = 6.0
    min_inliers: int = 40
    single_inliers: int = 150
    max_px: float = 4.0
    # World points from: `triangulate` (the pixel's wrist observations, the wrists' poses) or
    # `arrow` (ARROW's 3D point in each wrist camera, one scale fitted per episode from the
    # wrists' agreement, kept within `agree_point` m of each other)
    points: str = "triangulate"
    agree_point: float = 0.03
    limit: int = 0  # setups per run at most (0: all)
    note: str = ""

    @classmethod
    def parse(cls, options: dict[str, object]) -> Options:
        known = {f.name for f in fields(cls)}
        unknown = set(options) - known - {"stage"}
        if unknown:
            raise ValueError(f"scene_register: unknown options {sorted(unknown)}")
        values = {k: v for k, v in options.items() if k in known}
        if "wrists" in values:
            values["wrists"] = tuple(values["wrists"])  # type: ignore[arg-type]
        return cls(**values)  # type: ignore[arg-type]


# -- geometry (no model) -------------------------------------------------------------------------


def undistort(
    k: np.ndarray, distortion: np.ndarray | None, fisheye: bool, px: np.ndarray
) -> np.ndarray:
    """Normalised image coordinates `[N, 2]` of pixels `[N, 2]` (OpenCV radial k1 k2 k3, or
    Kannala–Brandt k1..k4)."""

    import cv2

    p = np.asarray(px, np.float64).reshape(-1, 1, 2)
    if distortion is None or not np.any(distortion):
        out = cv2.undistortPoints(p, k, None)
    elif fisheye:
        out = cv2.fisheye.undistortPoints(p, k, np.asarray(distortion[:4], np.float64))
    else:
        d = np.asarray(distortion, np.float64)
        out = cv2.undistortPoints(p, k, np.array([d[0], d[1], 0.0, 0.0, d[2]]))
    return out.reshape(-1, 2)


def triangulate(rays: list[tuple[np.ndarray, np.ndarray]], tri: float) -> np.ndarray | None:
    """One world point from `(camera_from_world [3, 4], normalised xy [2])` observations: linear
    least squares, kept when in front of every camera and reprojecting within `tri` (normalised
    units) in each; else None."""

    rows = []
    for m, uv in rays:
        rows += [uv[0] * m[2] - m[0], uv[1] * m[2] - m[1]]
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1]
    if abs(h[3]) < 1e-12:
        return None
    x = h[:3] / h[3]
    for m, uv in rays:
        c = m[:, :3] @ x + m[:, 3]
        if c[2] <= 0.05 or np.linalg.norm(c[:2] / c[2] - uv) > tri:
            return None
    return x


def arrow_points(
    seen: list[list[tuple[int, np.ndarray, np.ndarray]]], poses: list[np.ndarray], agree: float
) -> list[np.ndarray | None]:
    """World points from ARROW's per-wrist-camera 3D points: `X = R_j^T (s P_j - t_j)` with one
    scale `s` fitted by least squares on the wrists' agreement over every pair of observations
    of a point; a point is the mean of its estimates, kept when they lie within `agree` m of it
    (None otherwise)."""

    num = den = 0.0
    for obs in seen:
        for (a, _, pa), (b, _, pb) in itertools.pairwise(obs):
            ra, ta = poses[a][:3, :3], poses[a][:3, 3]
            rb, tb = poses[b][:3, :3], poses[b][:3, 3]
            u = ra.T @ pa - rb.T @ pb
            v = ra.T @ ta - rb.T @ tb
            num += float(u @ v)
            den += float(u @ u)
    if den <= 0:
        return [None] * len(seen)
    scale = num / den
    out: list[np.ndarray | None] = []
    for obs in seen:
        estimates = np.array(
            [poses[j][:3, :3].T @ (scale * p - poses[j][:3, 3]) for j, _, p in obs]
        )
        centre = np.median(estimates, axis=0)
        close = np.linalg.norm(estimates - centre, axis=1) <= agree
        out.append(estimates[close].mean(0) if close.sum() >= 2 else None)
    return out


def solve_pose(
    points: np.ndarray, pixels: np.ndarray, k: np.ndarray, px: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """RANSAC PnP of world points `[N, 3]` seen at pixels `[N, 2]` (undistorted) by a camera
    with intrinsics `k`: `(camera_from_world [4, 4], inlier indices, their reprojection px)`."""

    import cv2

    if len(points) < 6:
        return None
    ok, rv, tv, inliers = cv2.solvePnPRansac(
        points.astype(np.float64), pixels.astype(np.float64), k, None,
        reprojectionError=px, iterationsCount=5000, confidence=0.999,
    )  # fmt: skip
    if not ok or inliers is None or len(inliers) < 6:
        return None
    inliers = inliers.ravel()
    ok, rv, tv = cv2.solvePnP(
        points[inliers].astype(np.float64), pixels[inliers].astype(np.float64), k, None, rv, tv,
        useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
    )  # fmt: skip
    r, _ = cv2.Rodrigues(rv)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, tv.ravel()
    projected, _ = cv2.projectPoints(points[inliers], rv, tv, k, None)
    errors = np.linalg.norm(projected.reshape(-1, 2) - pixels[inliers], axis=1)
    return m, inliers, errors


def spread_of(poses: list[np.ndarray]) -> tuple[float, float]:
    """The farthest camera position (m) and orientation (deg) from the poses' median
    (`camera_from_world` matrices); the median orientation is the chordal mean's."""

    centres = np.array([np.linalg.inv(p)[:3, 3] for p in poses])
    median = np.median(centres, axis=0)
    rotations = np.array([p[:3, :3] for p in poses])
    u, _, vt = np.linalg.svd(rotations.sum(0))
    mean = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    angles = [
        math.degrees(math.acos(np.clip((np.trace(r @ mean.T) - 1) / 2, -1, 1))) for r in rotations
    ]
    return float(np.linalg.norm(centres - median, axis=1).max()), float(max(angles))


# -- one episode (ARROW) -------------------------------------------------------------------------


def correspondences(
    model: object, front: list[np.ndarray], wrists: list[np.ndarray], o: Options
) -> tuple[np.ndarray, list[list[tuple[int, np.ndarray, np.ndarray]]]]:
    """Per static-camera query (`[Q, 3]`: frame, native x, y), its wrist observations
    `(wrist image index, native pixel, 3D point in that wrist camera at ARROW's scale)` where
    ARROW finds it visible."""

    import torch
    import torch.nn.functional as F

    from r4r.arrow.images import Resize
    from r4r.arrow.queries import Queries, pixel_grid

    w, h = Resize.for_size(front[0].shape[1], front[0].shape[0]).model
    images = [*front, *wrists]
    batch = torch.stack(
        [
            F.interpolate(
                torch.from_numpy(i).permute(2, 0, 1)[None].float() / 255, (h, w),
                mode="bilinear", antialias=True, align_corners=False,
            )[0]
            for i in images
        ]
    )[None].to(next(model.parameters()).device)  # type: ignore[attr-defined]  # fmt: skip
    encoding = model.encode(batch)  # type: ignore[attr-defined]
    grid = pixel_grid(h, w, o.stride, batch.device)
    count, nf = len(grid), len(front)
    queries: list[np.ndarray] = []
    seen: list[list[tuple[int, np.ndarray, np.ndarray]]] = []
    for f, image in enumerate(front):
        fh, fw = image.shape[:2]
        targets = torch.arange(nf, len(images), device=batch.device)
        q = Queries(
            grid.repeat(len(targets), 1)[None],
            torch.full((1, count * len(targets)), f, device=batch.device),
            targets.repeat_interleave(count)[None],
            targets.repeat_interleave(count)[None],
        )
        out = model.decode(encoding, q)  # type: ignore[attr-defined]
        uv = out.uv[0].float().cpu().numpy().reshape(len(targets), count, 2)
        xyz = out.points[0].float().cpu().numpy().reshape(len(targets), count, 3)
        vis = (
            torch.sigmoid(out.visibility_logits[0].float())
            .cpu()
            .numpy()
            .reshape(len(targets), count)
        )
        native = (grid.cpu().numpy() + 0.5) * [fw / w, fh / h] - 0.5
        for qi in range(count):
            obs = []
            for j in range(len(targets)):
                if vis[j, qi] > o.visible:
                    wh, ww = wrists[j].shape[:2]
                    obs.append((j, uv[j, qi] * [ww, wh] - 0.5, xyz[j, qi]))
            if len(obs) >= o.min_views:
                queries.append(np.array([f, *native[qi]]))
                seen.append(obs)
    return np.array(queries).reshape(-1, 3), seen


def register_episode(  # noqa: C901
    model: object,
    scene: Scene,
    root: Path,
    camera: str,
    lens: tuple[np.ndarray, np.ndarray | None, bool],
    o: Options,
) -> dict:
    """The static camera's pose from one episode (module doc, steps 1-4): `camera_from_world`,
    the inlier pairs (world points, undistorted pixels) and counts; `pose` None on failure."""

    from r4r.data.lerobot import keyframes

    began = time.process_time()
    n = len(scene.frames)
    lo, hi = min(o.edge, n // 4), max(n - 1 - o.edge, 3 * n // 4)
    front_t = np.linspace(lo, hi, o.frames).round().astype(int)
    wrist_t = np.linspace(lo, hi, o.wrist_frames).round().astype(int)
    wrists = [
        c
        for c, v in scene.views.items()
        if c != camera and (c in o.wrists if o.wrists else v.role == "wrist")
    ]
    picks = sorted({int(scene.frames[t]) for t in np.r_[front_t, wrist_t]})
    at = {f: i for i, f in enumerate(picks)}
    decoded = keyframes(root, scene.episode, picks, [camera, *wrists])

    def image(c: str, t: int) -> np.ndarray:
        return decoded[c][at[int(scene.frames[t])]].permute(1, 2, 0).numpy()

    front = [image(camera, t) for t in front_t]
    wrist_images, wrist_of = [], []
    for c in wrists:
        view = scene.views[c]
        for t in wrist_t:
            if view.calibrated(t):
                wrist_images.append(image(c, t))
                wrist_of.append((view, int(t)))
    row: dict = {"episode": scene.episode, "pose": None, "points": 0, "inliers": 0}
    if not wrist_images:
        return row | {"why": "no calibrated wrist frame"}
    queries, seen = correspondences(model, front, wrist_images, o)
    k, distortion, fisheye = lens
    points, pixels = [], []
    if o.points == "arrow":
        world = arrow_points(seen, [(v.camera_from_world[t]) for v, t in wrist_of], o.agree_point)
        for (_, x, y), x3 in zip(queries, world, strict=True):
            if x3 is not None:
                points.append(x3)
                u = undistort(k, distortion, fisheye, np.array([[x, y]]))[0]
                pixels.append(u * [k[0, 0], k[1, 1]] + k[:2, 2])
        seen = []
    for (_, x, y), obs in zip(queries, seen, strict=False):
        rays = []
        for j, px, _ in obs:
            view, t = wrist_of[j]
            uv = undistort(view.intrinsics[t], view.distortion[t], view.fisheye, px[None])[0]
            rays.append((view.camera_from_world[t][:3], uv))
        f0 = float(wrist_of[obs[0][0]][0].intrinsics[wrist_of[obs[0][0]][1]][0, 0])
        x3 = triangulate(rays, o.tri_px / f0)
        if x3 is not None:
            points.append(x3)
            pixels.append(
                undistort(k, distortion, fisheye, np.array([[x, y]]))[0] * [k[0, 0], k[1, 1]]
                + k[:2, 2]
            )
    row |= {"points": len(points), "cpu_s": round(time.process_time() - began, 1)}
    found = solve_pose(
        np.array(points).reshape(-1, 3), np.array(pixels).reshape(-1, 2), k, o.pnp_px
    )
    if found is None:
        return row | {"why": "no pose"}
    pose, inliers, errors = found
    return row | {
        "pose": pose,
        "inliers": len(inliers),
        "px": float(np.median(errors)),
        "pairs": (np.array(points)[inliers], np.array(pixels)[inliers]),
    }


# -- the stage -----------------------------------------------------------------------------------


def lens_of(root: Path, episode: int, camera: str) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """The static camera's intrinsics (priors focal, centred principal point unless given), lens
    and model, at its stream's native size."""

    from r4r.data.lerobot import load_episode

    loaded = load_episode(root, episode, decode=())
    prior = loaded.priors.cameras[camera]
    stream = next(c for c in loaded.cameras if c.name == camera)
    height, width = stream.size
    if prior.focal is None:
        raise ValueError(f"scene_register: {camera} has no focal in the priors")
    cx, cy = prior.principal or ((width - 1) / 2, (height - 1) / 2)
    fx = float(prior.focal)
    k = np.array([[fx, 0, cx], [0, fx * float(prior.aspect or 1.0), cy], [0, 0, 1]])
    distortion = None if prior.distortion is None else np.asarray(prior.distortion, np.float64)
    return k, distortion, prior.lens == "fisheye"


def produce_stage(context: SetupContext, options: dict[str, object]) -> None:
    """`r4r produce`'s entry (`SETUP_STAGES["scene_register"]`)."""

    from r4r.setup_episode_silhouette import setup_keys, spread, uncovered, untried

    o = Options.parse(options)
    todo = untried(context.root, o.camera, context.episodes)
    if o.uncovered:
        todo = uncovered(context.root, o.camera, todo)
    if not todo:
        print(f"setup scene_register {o.camera}: nothing to place")
        return
    keys = setup_keys(context.root, o.setup_key)
    setups: dict[str, list[int]] = {}
    for e in todo:
        setups.setdefault(keys.get(e, (f"e{e}", ""))[0], []).append(e)
    names = sorted(setups, key=lambda s: -len(setups[s]))[: o.limit or None]
    print(f"setup scene_register {o.camera}: {len(todo)} episodes in {len(names)} setups")
    model = _model(context.device)
    for name in names:
        members = sorted(setups[name])
        probes = spread(members, o.probes)
        results = _register(context, o, model, probes)
        rows = judge(name, members, results, o)
        _record(context, o, name, rows, results)


def judge(name: str, members: list[int], results: list[dict], o: Options) -> list[dict]:
    """The setup's rows (module doc): every member with the pooled pose, or none."""

    passing = [
        r for r in results
        if r["pose"] is not None and r["px"] <= o.max_px
        and r["inliers"] >= (o.single_inliers if len(members) == 1 else o.min_inliers)
    ]  # fmt: skip
    need = 1 if len(members) == 1 else min(o.agree, len(results))
    pose, why = None, f"{len(passing)} of {len(results)} probes pass"
    if len(passing) >= need:
        position, angle = spread_of([r["pose"] for r in passing])
        why += f", spread {position:.3f} m / {angle:.1f} deg"
        if position <= o.agree_m and angle <= o.agree_deg:
            points = np.concatenate([r["pairs"][0] for r in passing])
            pixels = np.concatenate([r["pairs"][1] for r in passing])
            k = passing[0]["k"]
            found = solve_pose(points, pixels, k, o.pnp_px)
            if found is not None:
                pose = found[0]
    print(
        f"scene_register setup {name}: {why}, {'placed' if pose is not None else 'refused'}",
        flush=True,
    )
    from r4r.setup_episode_silhouette import pose_of

    value = None
    if pose is not None:
        world_from_camera = np.linalg.inv(pose)
        value = pose_of(world_from_camera[:3, :3], world_from_camera[:3, 3])
    loss = float(np.median([r["px"] for r in passing])) if pose is not None else float("nan")
    return [{"episode": e, "loss": loss, "pose": value, "setup": name} for e in members]


def _model(device: str) -> object:
    from r4r.arrow.models.arrow import ARROW

    return ARROW.from_pretrained(device=device if device.startswith("cuda") else "cpu")


def _register(context: SetupContext, o: Options, model: object, probes: list[int]) -> list[dict]:
    """Each probe episode reconstructed (its cameras on the robot posed by the route) and
    registered."""

    from r4r.checks.scene import scenes_from_shard
    from r4r.cli import Reconstruct
    from r4r.reconstruction import shard_path

    work = context.target / f".scene-register-{o.camera}-{probes[0]}"
    Reconstruct(
        context.dataset, work, episodes=tuple(probes), shard_size=len(probes), uncalibrated="nan"
    ).run()
    shard = shard_path(work / context.root.parent.parent.name / context.root.name, 0)
    out = []
    try:
        scenes = list(scenes_from_shard(shard, None, context.dataset)) if shard.exists() else []
    except Exception as error:  # every probe failed to reconstruct: an empty shard
        print(f"scene_register probes {probes}: no scenes ({type(error).__name__}: {error})")
        scenes = []
    for scene in scenes:
        lens = lens_of(context.root, scene.episode, o.camera)
        try:
            found = register_episode(model, scene, context.root, o.camera, lens, o)
        except Exception as error:  # one bad episode must not stop the setup
            found = {
                "episode": scene.episode,
                "pose": None,
                "why": f"{type(error).__name__}: {error}",
            }
        found["k"] = lens[0]
        out.append(found)
    shutil.rmtree(work, ignore_errors=True)
    return out


def _record(
    context: SetupContext, o: Options, name: str, rows: list[dict], results: list[dict]
) -> None:
    import json

    from r4r.produce import _locked
    from r4r.setup_episode_silhouette import write

    with _locked(context.target / f".setup-scene-register-{o.camera}.lock"):
        write(context.root, o.camera, rows)
        from r4r.produce import stage_log

        log = stage_log(context.target, f"setup-scene-register-{o.camera}")
        with log.open("a") as fh:
            probes = [
                {k: (v if k != "pose" or v is None else np.round(v, 6).tolist())
                 for k, v in r.items() if k not in ("pairs", "k")}
                for r in results
            ]  # fmt: skip
            fh.write(json.dumps({"setup": name, "members": len(rows), "pose": rows[0]["pose"],
                                 "probes": probes}) + "\n")  # fmt: skip
