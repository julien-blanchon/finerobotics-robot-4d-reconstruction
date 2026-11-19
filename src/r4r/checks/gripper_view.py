"""Per-episode gripper check: does the drawn jaw opening agree with the jaws in the wrist views?

The published `gripper` is the recorded gripper value through the dataset's map (sign, range,
lag: `docs/output-spec.md`, 'Gripper opening'). An episode whose channel does not follow its
jaws (frozen, inverted, late) or whose value is a command the jaws cannot reach (closed on an
object) draws the jaws where they are not. A wrist camera rigid on the gripper's own arm sees
the jaws at image positions that depend only on the opening, so a few frames tell.

Per episode and parallel gripper with a calibrated wrist view (mount known in the priors, at
most two joints between the camera's body and the gripper's), `frames` inner frames spread
over the gripper value's range (never the first or last frame):

1. `crops` (CPU, r4r env): the crop around the jaws and, per sweep value of the recorded
   column (its map without `clip`, over the joint's limits ± 20 %), the drawn jaw mask (the
   convex hull of each jaw link's vertices) and opening, plus the published opening;
2. `segment` (GPU, SAM 3 env): the jaw mask, "gripper finger" (else "robotic claw");
3. `decide` (CPU): per frame the observed opening, the sweep value whose drawn jaws best
   overlap the mask (IoU only where the drawn jaws move over the sweep), readable when the
   best IoU is ≥ `min_iou` and the curve has a peak (best − worst ≥ `min_peak`); a frame
   disagrees when `|published − observed| > max(tolerance_m, tolerance_share × stroke)`.
   Per (episode, arm): `unreadable` (fewer than `min_readable` readable frames), `mismatch`
   (at least `min_bad` disagreeing frames and `bad_share` of the readable ones), else `ok`.

The export writes the verdict in `r4r/ee/<arm>/gripper_view` (null: not checked, no wrist
view) when the reconstruction holds `gripper_view.parquet` or `gripper_view-*.parquet` (one per
HF job: `r4r.checks.gripper_run`, which runs the three stages over many episodes). Precision on
a labelled sample: `experiments/gripper-audit/README.md`.

    python -m r4r.checks.gripper_view crops DATASET OUT.npz --episodes 0 5 9 [--frames 8]
    python -m r4r.checks.gripper_view segment CROPS.npz MASKS.npz          # SAM 3 env
    python -m r4r.checks.gripper_view decide CROPS.npz MASKS.npz OUT.parquet
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from r4r.data.episode import Episode
    from r4r.sam3_engine import Sam3Engine

SIDE = 192  # crop side (px)
SWEEP = 33  # sweep values
BEYOND = 0.2  # sweep past each joint limit, share of the range
PROMPTS = ("gripper finger", "robotic claw")
_MODELS: dict[tuple, tuple] = {}  # per robot, mounts and effectors: kept across `crops` calls


@dataclass(frozen=True, slots=True, kw_only=True)
class ViewConfig:
    frames: int = 8
    min_iou: float = 0.25
    min_peak: float = 0.08
    tolerance_m: float = 0.015
    tolerance_share: float = 0.2
    min_readable: int = 4
    min_bad: int = 3
    bad_share: float = 0.4


def pick_frames(values: np.ndarray, count: int, seed: int = 0) -> list[int]:
    """`count` inner frames (5-95 % of the episode, never the first or last) spread over the
    gripper value's range: a third among the lowest values, a third among the highest, the
    rest at evenly spaced ranks; at least 3 frames apart where possible."""

    n = len(values)
    lo, hi = max(1, int(0.05 * n) + 1), min(n - 1, int(0.95 * n) - 1)
    inner = np.arange(lo, max(lo + 1, hi))
    if len(inner) <= count:
        return [int(t) for t in inner if 0 < t < n - 1]
    order = inner[np.argsort(values[inner], kind="stable")]
    rng = np.random.default_rng(seed)
    quarter = max(1, len(order) // 4)
    third = max(1, count // 3)
    chosen: list[int] = []

    def take(candidates: np.ndarray, m: int) -> None:
        got = 0
        for c in rng.permutation(candidates):
            if got == m:
                return
            if all(abs(int(c) - g) > 3 for g in chosen):
                chosen.append(int(c))
                got += 1

    take(order[:quarter], third)
    take(order[-quarter:], third)
    for c in order[np.linspace(0, len(order) - 1, count).round().astype(int)]:
        if len(chosen) >= count:
            break
        if int(c) not in chosen:
            chosen.append(int(c))
    return sorted(chosen[:count])


def observed(drawn: np.ndarray, seen: np.ndarray, region: np.ndarray) -> tuple[float, float, float]:
    """The sweep position (fractional index) whose drawn jaws `[K, S, S]` best overlap the
    mask `seen`, its IoU and the IoU curve's peak − minimum; IoU only inside `region` (the
    image) where the drawn jaws move over the sweep. NaN when the mask is nearly empty there."""

    moving = region & drawn.any(0) & ~drawn.all(0)
    seen = seen & moving
    if seen.sum() < 20:
        return float("nan"), 0.0, 0.0
    d = drawn & moving[None]
    iou = (d & seen[None]).sum((1, 2)) / np.maximum((d | seen[None]).sum((1, 2)), 1)
    k = int(np.argmax(iou))
    ref = float(k)
    if 0 < k < len(iou) - 1:
        a, b, c = iou[k - 1], iou[k], iou[k + 1]
        if (den := a - 2 * b + c) < 0:
            ref = k + 0.5 * float(a - c) / float(den)
    return ref, float(iou[k]), float(iou[k] - iou.min())


def verdict(
    published: np.ndarray, seen: np.ndarray, readable: np.ndarray, stroke: float, config: ViewConfig
) -> tuple[str, int, int]:
    """(`ok` | `mismatch` | `unreadable`, readable frames, disagreeing frames) from per-frame
    published and observed openings (m)."""

    tolerance = max(config.tolerance_m, config.tolerance_share * stroke)
    good = np.asarray(readable, bool)
    bad = good & (np.abs(np.asarray(published) - np.asarray(seen)) > tolerance)
    n, k = int(good.sum()), int(bad.sum())
    if n < config.min_readable:
        return "unreadable", n, k
    if k >= config.min_bad and k >= config.bad_share * n:
        return "mismatch", n, k
    return "ok", n, k


def _project(points: np.ndarray, k: np.ndarray, lens: tuple[np.ndarray, bool] | None) -> np.ndarray:
    if lens is None:
        return (points @ k.T)[:, :2] / np.maximum(points[:, 2:3], 1e-6)
    import torch

    from r4r.geometry.camera import project

    return project(
        torch.from_numpy(k),
        torch.from_numpy(np.ascontiguousarray(points, dtype=np.float64)),
        torch.from_numpy(np.asarray(lens[0], dtype=np.float64)),
        torch.tensor(bool(lens[1])),
    ).numpy()


def jaw_mask(
    camera_from_world: np.ndarray,
    world: np.ndarray,
    geoms: list[tuple[int, np.ndarray]],
    k: np.ndarray,
    lens: tuple[np.ndarray, bool] | None,
    box: tuple[float, float, float, float],
    side: int = SIDE,
) -> np.ndarray:
    """The jaw links' silhouette (convex hull of each link's projected vertices) in the crop
    `box` (x0 y0 x1 y1, image px) resized to `side`."""

    import cv2

    x0, y0, x1, _ = box
    scale = side / (x1 - x0)
    mask = np.zeros((side, side), np.uint8)
    for body, vertices in geoms:
        pose = camera_from_world @ world[body]
        local = vertices @ pose[:3, :3].T + pose[:3, 3]
        local = local[local[:, 2] > 0.01]
        if len(local) < 3:
            continue
        pixel = (_project(local, k, lens) - [x0, y0]) * scale
        pixel = pixel[np.isfinite(pixel).all(1) & (np.abs(pixel) < 16 * side).all(1)]
        if len(pixel) >= 3:
            hull = cv2.convexHull(np.round(pixel * 4).astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 1, cv2.LINE_8, shift=2)
    return mask.astype(bool)


def crops(root: Path, numbers: list[int], config: ViewConfig = ViewConfig()) -> dict[str, np.ndarray]:
    """Stage 1 (module doc) for the episodes `numbers` of the dataset at `root`: arrays of one
    row per (episode, arm, frame)."""

    import torch

    from r4r.data.lerobot import load_episode
    from r4r.effectors import effectors
    from r4r.rago.robot import CameraMount, body_mounts, compile_model, load_robot
    from r4r.viz.overlay import surfaces

    rows: dict[str, list] = {
        k: []
        for k in ("episode", "arm", "frame", "camera", "image", "drawn", "region", "sweep_m", "published_m")
    }
    models = _MODELS
    for number in numbers:
        episode = load_episode(root, number, decode=())
        streams = [
            c for c in episode.cameras
            if c.moving and c.prior.position is not None and c.prior.orientation is not None
        ]  # fmt: skip
        if not streams:
            continue
        mounts = tuple(CameraMount.from_prior(c.name, c.prior, c.mount, c.moving) for c in streams)
        bodies = body_mounts(episode.priors)
        key = (str(episode.robot), repr(mounts), json.dumps(episode.priors.raw.get("ee"), sort_keys=True))
        if key not in models:
            robot = load_robot(episode.robot, cameras=mounts, bodies=bodies).to("cpu", torch.float64)
            model = compile_model(episode.robot, None, mounts, bodies, visual=True)
            models[key] = (robot, model, surfaces(model, None), effectors(robot, episode.priors))
        robot, model, geoms_all, found = models[key]
        rows_ = _episode_rows(root, episode, number, streams, robot, model, geoms_all, found, config)
        for row in rows_:
            for k, v in row.items():
                rows[k].append(v)
    if not rows["episode"]:
        return {}
    out = {k: np.asarray(v) for k, v in rows.items() if k not in ("image", "drawn", "region")}
    out["image"] = np.stack(rows["image"])
    out["drawn"] = np.packbits(np.stack(rows["drawn"]), axis=-1)
    out["region"] = np.packbits(np.stack(rows["region"]), axis=-1)
    return out


def _lineage(robot, body: int) -> list[int]:
    out = []
    while body > 0:
        out.append(body)
        body = robot.body_parent[body]
    return out


def _episode_rows(root: Path, episode: Episode, number, streams, robot, model, geoms_all, found, config):
    """Stage 1 rows of one episode (see `crops`)."""

    import cv2
    import torch

    from r4r.data.lerobot import keyframes
    from r4r.effectors import opening
    from r4r.rago.kinematics import corrected_qpos, forward_kinematics
    from r4r.rago.lens import lens_from_priors
    from r4r.rago.robot import qpos_from_state

    priors = episode.priors
    state = episode.state.double()
    fitted = priors.kinematics
    offsets = dict(fitted.offsets) if fitted is not None and fitted.offsets else {}
    qpos = qpos_from_state(robot, state, episode.joints)
    if fitted is not None:
        qpos = corrected_qpos(
            robot, qpos, fitted.offsets, fitted.time_offset, dict(fitted.joint_time_offsets)
        )
    pairs = []
    for e in found:
        if e.type != "parallel" or len(e.pads) != 2:
            continue
        maps = [m for m in episode.joints if m.name in e.joints]
        if not maps or any(m.index != maps[0].index for m in maps):
            continue
        moved = {b for n, b in zip(robot.joint_names, robot.joint_body, strict=True) if n in e.joints}
        jaws = {b for b in range(len(robot.body_names)) if moved & set(_lineage(robot, b))}
        geoms = [(g[0], g[1][:: max(1, len(g[1]) // 400)]) for g in geoms_all if g[0] in jaws]
        if not geoms:
            continue
        for c, s in enumerate(streams):
            cb = robot.camera_body[robot.camera(s.name)]
            between = set(_lineage(robot, cb)) ^ set(_lineage(robot, e.body))
            joints = [b for b in robot.joint_body if b in between]
            if cb and len(joints) <= 2:
                pairs.append((e, maps, geoms, c, s))
                break  # one wrist view per arm
    if not pairs:
        return
    ks = []
    for s in streams:
        if s.intrinsics is not None:
            ks.append(s.intrinsics.double().numpy())
        else:
            h, w = s.size
            f = s.prior.focal or 0.7 * w
            cx, cy = s.prior.principal or (w / 2, h / 2)
            ks.append(np.array([[f, 0, cx], [0, f * s.prior.aspect, cy], [0, 0, 1.0]]))
    lens = lens_from_priors([s.prior for s in streams], torch.tensor(np.stack(ks)))
    chosen = {
        (e.arm, s.name): pick_frames(state[:, maps[0].index].numpy(), config.frames, number)
        for e, maps, _, _, s in pairs
    }
    images: dict[str, dict[int, np.ndarray]] = {}
    for name in {s.name for *_, s in pairs}:
        frames = sorted({t for (_, cam), ts in chosen.items() if cam == name for t in ts})
        decoded = keyframes(root, number, frames, [name])[name]
        images[name] = {t: decoded[i].permute(1, 2, 0).numpy() for i, t in enumerate(frames)}
    for e, maps, geoms, c, s in pairs:
        j0 = maps[0]
        joint = model.joint(j0.name).id
        column = j0.index
        qi = robot.joint_qpos[robot.joint_names.index(j0.name)]

        def q_at(value: float) -> float:
            row = state[:1].clone()
            row[0, column] = value
            free = (replace(j0, clip=None, play=None),)
            return float(qpos_from_state(robot, row, free)[0, qi])

        qa, qb = q_at(0.0), q_at(1.0)
        if not model.jnt_limited[joint] or abs(qb - qa) < 1e-12:
            continue
        limits = model.jnt_range[joint]
        ends = sorted([(limits[0] - qa) / (qb - qa), (limits[1] - qa) / (qb - qa)])
        span = ends[1] - ends[0]
        sweep = np.linspace(ends[0] - BEYOND * span, ends[1] + BEYOND * span, SWEEP)
        free = tuple(replace(m, clip=None, play=None) for m in maps)
        cam = robot.camera(s.name)
        mount = robot.body_from_camera[cam].numpy()
        cb = robot.camera_body[cam]
        lens_c = None
        if lens is not None:
            lens_c = (lens.distortion[c].double().numpy(), bool(lens.fisheye[c]))
        for t in chosen[(e.arm, s.name)]:
            image = images[s.name][t]
            h, w = image.shape[:2]
            q = qpos[t : t + 1].repeat(SWEEP, 1)
            rows_ = state[t : t + 1].repeat(SWEEP, 1)
            rows_[:, column] = torch.from_numpy(sweep)
            swept = qpos_from_state(robot, rows_, free)
            for m in maps:
                i = robot.joint_qpos[robot.joint_names.index(m.name)]
                q[:, i] = swept[:, i] + offsets.get(m.name, 0.0)
            world_t = forward_kinematics(robot, torch.cat([q, qpos[t : t + 1]]))
            widths = opening_raw(e, world_t)
            world = world_t.numpy()
            views = [np.linalg.inv(world[i, cb] @ mount) for i in range(SWEEP)]
            # the crop: every sweep value's jaws, padded (from a coarse full-image pass)
            full = (0.0, 0.0, float(w), float(w))
            xs, ys = [], []
            for i in (0, SWEEP // 2, SWEEP - 1):
                m = jaw_mask(views[i], world[i], geoms, ks[c], lens_c, full, side=w)
                yy, xx = np.nonzero(m[:h])
                if len(xx):
                    xs += [xx.min(), xx.max()]
                    ys += [yy.min(), yy.max()]
            if not xs:
                continue
            size = max(max(xs) - min(xs), max(ys) - min(ys)) * 1.3 + 8
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            box = (cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2)
            affine = np.array(
                [[SIDE / size, 0, -box[0] * SIDE / size], [0, SIDE / size, -box[1] * SIDE / size]]
            )
            crop = cv2.warpAffine(image, affine, (SIDE, SIDE), flags=cv2.INTER_AREA)
            centres = box[0] + (np.arange(SIDE) + 0.5) * size / SIDE
            middle = box[1] + (np.arange(SIDE) + 0.5) * size / SIDE
            region = ((middle >= 0) & (middle < h))[:, None] & ((centres >= 0) & (centres < w))[None]
            drawn = np.stack([jaw_mask(views[i], world[i], geoms, ks[c], lens_c, box) for i in range(SWEEP)])
            published = opening(e, world_t[-1:])
            yield {
                "episode": number,
                "arm": e.arm,
                "frame": t,
                "camera": s.name,
                "image": crop,
                "drawn": drawn,
                "region": region,
                "sweep_m": widths[:-1],
                "published_m": float(published[0]) if published is not None else np.nan,
            }


def opening_raw(effector, world) -> np.ndarray:
    """The unclamped opening `(p_a − p_b) · y − closed` (m) per row of `world`."""

    from r4r.effectors import ee_pose
    from r4r.geometry import se3

    (a, oa), (b, ob) = effector.pads
    pa = se3.transform_points(world[:, a], world.new_tensor(oa).expand(len(world), 1, 3))[:, 0]
    pb = se3.transform_points(world[:, b], world.new_tensor(ob).expand(len(world), 1, 3))[:, 0]
    y = ee_pose(effector, world)[:, :3, 1]
    return (((pa - pb) * y).sum(-1) - effector.closed).numpy()


def segment(crops_path: Path, out: Path, size: int = 672) -> None:
    """Stage 2 (SAM 3 environment): the jaw masks of every crop."""

    from r4r.sam3_engine import Sam3Engine, defaults

    images = np.load(crops_path)["image"]
    options = defaults() | {"compile": False}
    engine = Sam3Engine(list(PROMPTS), size=size, want="masks", **options)
    parts = [masks_of(engine, images[start : start + 256]) for start in range(0, len(images), 256)]
    np.savez_compressed(out, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})


def masks_of(engine: Sam3Engine, images: np.ndarray) -> dict[str, np.ndarray]:
    """Per prompt (`finger`, `claw`), the crops' masks bit-packed along x."""

    found = engine(list(images))
    return {
        p.split()[-1]: np.stack([np.packbits(m.astype(bool), axis=-1) for m in found[p].masks])
        for p in PROMPTS
    }


def decide(crops_path: Path, masks_path: Path, config: ViewConfig = ViewConfig()) -> list[dict]:
    """Stage 3: one row per (episode, arm)."""

    data, masks = np.load(crops_path), np.load(masks_path)
    unpack = lambda a: np.unpackbits(a, axis=-1)[..., :SIDE].astype(bool)  # noqa: E731
    seen_opening, readable = [], []
    for i in range(len(data["episode"])):
        seen = unpack(masks["finger"][i])
        region = unpack(data["region"][i])
        if (seen & region).sum() < 20:
            seen = unpack(masks["claw"][i])
        ref, iou, peak = observed(unpack(data["drawn"][i]), seen, region)
        ok = np.isfinite(ref) and iou >= config.min_iou and peak >= config.min_peak
        readable.append(bool(ok))
        sweep = data["sweep_m"][i]
        seen_opening.append(max(float(np.interp(ref, np.arange(len(sweep)), sweep)), 0.0) if ok else np.nan)
    rows = []
    keys = sorted({(int(e), str(a)) for e, a in zip(data["episode"], data["arm"], strict=True)})
    for number, arm in keys:
        sel = (data["episode"] == number) & (data["arm"] == arm)
        sweep = data["sweep_m"][sel]
        stroke = float(np.nanmax(sweep) - max(np.nanmin(sweep), 0.0)) / (1 + 2 * BEYOND)
        published = np.maximum(data["published_m"][sel], 0.0)
        seen = np.asarray(seen_opening)[sel]
        ok = np.asarray(readable)[sel]
        kind, n, k = verdict(published, np.nan_to_num(seen), ok, stroke, config)
        err = np.abs(published - seen)[ok]
        rows.append(
            {
                "episode": number,
                "arm": arm,
                "verdict": kind,
                "frames": int(sel.sum()),
                "readable": n,
                "disagree": k,
                "median_error_m": float(np.median(err)) if len(err) else None,
            }
        )
    return rows


def view_files(directory: Path) -> list[Path]:
    """The check's tables in a reconstruction directory: `gripper_view.parquet` (one run) and
    `gripper_view-<job>.parquet` (one per HF job, `r4r.checks.gripper_run`)."""

    return sorted([*directory.glob("gripper_view.parquet"), *directory.glob("gripper_view-*.parquet")])


def views_of(rows: list[dict]) -> dict[int, dict[str, str]]:
    """Per episode, per arm, the verdict (the export's `r4r/ee/<arm>/gripper_view`)."""

    out: dict[int, dict[str, str]] = {}
    for r in rows:
        out.setdefault(int(r["episode"]), {})[str(r["arm"])] = str(r["verdict"])
    return out


def main() -> None:
    import argparse

    import pyarrow as pa
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["crops", "segment", "decide"])
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--episodes", type=int, nargs="*", default=[])
    parser.add_argument("--frames", type=int, default=ViewConfig().frames)
    args = parser.parse_args()
    if args.stage == "crops":
        from r4r.cli import dataset_root

        dataset, out = args.paths
        family, name = dataset.split("/", 1)
        found = crops(dataset_root(f"{family}/datasets/{name}"), args.episodes, ViewConfig(frames=args.frames))
        np.savez_compressed(out, **found)
        print(f"{dataset}: {len(found.get('episode', []))} crops", file=sys.stderr)
    elif args.stage == "segment":
        segment(Path(args.paths[0]), Path(args.paths[1]))
    else:
        rows = decide(Path(args.paths[0]), Path(args.paths[1]))
        pq.write_table(pa.Table.from_pylist(rows), args.paths[2])
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
        print(json.dumps(counts), file=sys.stderr)


if __name__ == "__main__":
    main()
