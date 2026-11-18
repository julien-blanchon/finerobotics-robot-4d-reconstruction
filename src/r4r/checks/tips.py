"""Per-frame end-effector check: does the drawn gripper sit on the real one, in a window around
it? The robot-wide mask scores of `r4r.checks.masks` dilute a fingertip error over the whole
arm; here the comparison is restricted to a disk around each drawn TCP.

Per frame, scene camera and arm whose TCP is drawn in view, at 512 px wide (`WIDTH`):

- `ee_m2r`: the `Q`-th percentile of the distance from the mask's pixels inside the window to
  the drawn robot (capped at `CAP`): real robot (a fingertip, the gripper) with nothing drawn
  on it, e.g. a gripper drawn short or beside the real one;
- `ee_d2m`: the same percentile of the distance from the drawn arm's distal bodies inside the
  window to the mask: a drawn gripper where the image has no robot;
- `ee_shift`: the 2D shift (px) of the drawn distal bodies that best matches the mask inside
  the window (overlap minus spill, ± `REACH`);
- `ee_tip`: the distance between the drawn gripper's extremity and the mask's along the drawn
  approach direction (drawn distal centroid -> drawn TCP): the farthest pixel of each along it
  (the mask's within the components that come within `NEAR` px of the drawn gripper), and
  the across offset of their ends (pixels within `END` px of each extremity): a fingertip
  drawn short, long or beside the real one, which the silhouette scores dilute;
- `ee_score`: the per-frame verdict's input, `ee_m2r` (the best of the four against checked
  clicks, docs/verification.md; the others stay as diagnostics: the drawn distal bodies and
  the mask's extremity disagree on many good frames, cables, covers, held objects).

A window where the mask finds no robot (fewer than `MIN_PIXELS` pixels) gives NaN: SAM 3 misses
the gripper alone in some crops, which is no evidence of an error.

The mask is SAM 3's "robot arm" (or any robot mask) of the frame at any size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from r4r.checks.scene import Scene, View

WIDTH = 512  # working width (px), as the click bar
RADIUS = 96  # window radius around the drawn TCP (px at 512)
CAP = 64.0  # distances capped here (px at 512)
Q = 90  # percentile of the window's distances
REACH = 48  # shift search (px at 512)
DISTAL = 0.12  # m: bodies within this of an arm's TCP (median over the episode) are its gripper
MIN_PIXELS = 20  # window pixels needed for a percentile
END = 6.0  # px at 512: pixels this close to an extremity (along the approach) are its end
NEAR = 40.0  # px at 512: mask components this close to the drawn gripper are its candidates
# A wrist view judges the other arms only: TCPs at least this far in front of it (m), as the
# wrist click targets (`r4r.viz.clicks.OTHER_ARM`); its own gripper is drawn where it is mounted
WRIST_DEPTH = 0.25


def arm_bodies(scene: Scene, distance: float = DISTAL) -> list[set[int]]:
    """Per end effector (the order of `scene.effectors`): bodies whose origin lies within
    `distance` of its TCP (median over the episode)."""

    if scene.effectors is None:
        return []
    origins = scene.world_from_body[:, :, :3, 3]  # [T, L, 3]
    out = []
    for a in range(scene.effectors.shape[1]):
        gap = np.linalg.norm(origins - scene.effectors[:, a][:, None], axis=-1)  # [T, L]
        near = np.nanmedian(gap, axis=0)
        out.append({int(b) for b in np.flatnonzero(near < distance)})
    return out


def tcp_pixels(scene: Scene, view: View, t: int, scale: float) -> np.ndarray:
    """Pixels [A, 2] at `scale` of every TCP at timestep `t` (NaN behind the camera, or nearer
    than `WRIST_DEPTH` in a wrist view)."""

    from r4r.checks.render import project

    out = np.full((0 if scene.effectors is None else scene.effectors.shape[1], 2), np.nan)
    if scene.effectors is None or not view.calibrated(t):
        return out
    pose = view.camera_from_world[t]
    for a, p in enumerate(scene.effectors[t]):
        if not np.isfinite(p).all():
            continue
        local = pose[:3, :3] @ p + pose[:3, 3]
        if local[2] > (WRIST_DEPTH if view.role == "wrist" else 0.02):
            out[a] = project(view, t, local[None], scale)[0]
    return out


def _tip(mask: np.ndarray, drawn: np.ndarray, tip: np.ndarray, window: np.ndarray) -> float:
    """`ee_tip` (module doc) of one arm: `mask`, `drawn` (its distal bodies) and `window` bool
    [H, W], `tip` its drawn TCP pixel."""

    import cv2

    d = drawn & window
    if d.sum() < MIN_PIXELS:
        return float("nan")
    ys, xs = np.nonzero(d)
    axis = tip - np.array([xs.mean(), ys.mean()])
    if np.linalg.norm(axis) < 2.0:
        return float("nan")
    axis /= np.linalg.norm(axis)
    across = np.array([-axis[1], axis[0]])
    # the mask's components inside the window within `NEAR` px of the drawn gripper
    _, labels = cv2.connectedComponents((mask & window).astype(np.uint8))
    near = cv2.distanceTransform((~d).astype(np.uint8), cv2.DIST_L2, 5) <= NEAR
    keep = np.unique(labels[near & (labels > 0)])
    if not len(keep):
        return CAP
    my, mx = np.nonzero(np.isin(labels, keep))

    def end(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        along = x * axis[0] + y * axis[1]
        top = along >= along.max() - END
        return np.array([along.max(), float(np.mean(x[top] * across[0] + y[top] * across[1]))])

    a, b = end(xs.astype(float), ys.astype(float)), end(mx.astype(float), my.astype(float))
    return float(min(np.hypot(*(a - b)), CAP))


def _shift(field: np.ndarray, drawn: np.ndarray, reach: int) -> float:
    import cv2

    if drawn.sum() == 0:
        return float("nan")
    padded = cv2.copyMakeBorder(field, reach, reach, reach, reach, cv2.BORDER_CONSTANT, value=-1.0)
    score = cv2.matchTemplate(padded, drawn.astype(np.float32), cv2.TM_CCORR)
    row, col = np.unravel_index(int(np.argmax(score)), score.shape)
    return float(np.hypot(row - reach, col - reach))


def frame_scores(
    scene: Scene,
    view: View,
    t: int,
    mask: np.ndarray,
    bodies: list[set[int]] | None = None,
    radius: float = RADIUS,
) -> dict[str, list[float]] | None:
    """Per arm (the order of `scene.effectors`), the window scores of one frame (module doc);
    NaN for an arm whose TCP is not drawn inside the image. None when no arm is in view."""

    import cv2

    from r4r.checks.render import silhouette

    if scene.effectors is None or not view.calibrated(t):
        return None
    scale = WIDTH / view.size[0]
    h = round(view.size[1] * scale)
    tips = tcp_pixels(scene, view, t, scale)
    inside = np.isfinite(tips).all(1) & (tips[:, 0] >= 0) & (tips[:, 0] < WIDTH)
    inside &= (tips[:, 1] >= 0) & (tips[:, 1] < h)
    if not inside.any():
        return None
    small = cv2.resize(mask.astype(np.uint8), (WIDTH, h), interpolation=cv2.INTER_NEAREST) > 0
    robot = silhouette(scene, view, t, scale, (h, WIDTH)) > 0
    to_robot = np.minimum(cv2.distanceTransform((~robot).astype(np.uint8), cv2.DIST_L2, 5), CAP)
    to_mask = np.minimum(cv2.distanceTransform((~small).astype(np.uint8), cv2.DIST_L2, 5), CAP)
    field = np.where(small, 1.0, -1.0).astype(np.float32)
    bodies = bodies if bodies is not None else arm_bodies(scene)
    yy, xx = np.mgrid[0:h, 0:WIDTH]
    nan = float("nan")
    keys = ("ee_m2r", "ee_d2m", "ee_shift", "ee_tip", "ee_score")
    out: dict[str, list[float]] = {k: [] for k in keys}
    for a, (u, v) in enumerate(tips):
        if not inside[a]:
            for k in out:
                out[k].append(nan)
            continue
        window = (xx - u) ** 2 + (yy - v) ** 2 <= radius * radius
        part = silhouette(scene, view, t, scale, (h, WIDTH), bodies[a]) > 0 if bodies[a] else robot
        m = small & window
        d = part & window
        if m.sum() < MIN_PIXELS:  # no robot found around the drawn TCP: no evidence either way
            for k in out:
                out[k].append(nan)
            continue
        m2r = float(np.percentile(to_robot[m], Q))
        d2m = float(np.percentile(to_mask[d], Q)) if d.sum() >= MIN_PIXELS else nan
        x0, x1 = int(max(u - radius, 0)), int(min(u + radius + 1, WIDTH))
        y0, y1 = int(max(v - radius, 0)), int(min(v + radius + 1, h))
        shift = _shift(field[y0:y1, x0:x1], d[y0:y1, x0:x1], REACH) if d.any() else nan
        tip = _tip(small, part, np.array([u, v]), window)
        out["ee_m2r"].append(m2r)
        out["ee_d2m"].append(d2m)
        out["ee_shift"].append(shift)
        out["ee_tip"].append(tip)
        out["ee_score"].append(m2r)
    return out


def choose(scene: Scene, view: View, frames: int, margin: float = 0.03) -> list[int]:
    """Timesteps (indices into the scene) for the end-effector check of one camera: never the
    first or last frame, a TCP drawn inside the image (`margin` of its size from the border).
    The risky moments first, as the click targets pick them (`r4r.viz.clicks`): per arm its
    farthest reach from the start and its nearest approach to the camera, then frames spread
    over the episode, `frames` in all."""

    from r4r.data.episode import usable_steps

    if scene.effectors is None:
        return []
    usable = [t for t in usable_steps(len(scene.frames)) if view.calibrated(t)]
    if not usable:
        return []
    w, h = view.size
    pixels = np.stack([tcp_pixels(scene, view, t, 1.0) for t in usable])  # [U, A, 2]
    seen = np.isfinite(pixels).all(-1)
    seen &= (pixels[..., 0] >= margin * w) & (pixels[..., 0] < (1 - margin) * w)
    seen &= (pixels[..., 1] >= margin * h) & (pixels[..., 1] < (1 - margin) * h)
    steps = np.array(usable)
    if not seen.any():
        return []
    tcp = scene.effectors[steps]  # [U, A, 3]
    start = tcp[0]
    picks: list[int] = []
    for a in range(tcp.shape[1]):
        ok = seen[:, a]
        if not ok.any():
            continue
        reach = np.where(ok, np.linalg.norm(tcp[:, a] - start[a], axis=-1), -np.inf)
        reach = np.nan_to_num(reach, nan=-np.inf)
        poses = view.camera_from_world[steps]
        depth = np.einsum("tij,tj->ti", poses[:, :3, :3], tcp[:, a])[:, 2] + poses[:, 2, 3]
        depth = np.where(ok & np.isfinite(depth), depth, np.inf)
        for i in (int(np.argmax(reach)), int(np.argmin(depth))):
            if np.isfinite(reach[i]) and int(steps[i]) not in picks:
                picks.append(int(steps[i]))
    spread = steps[seen.any(1)]
    for i in np.linspace(0, len(spread) - 1, frames + 2).round().astype(int)[1:-1]:
        if len(picks) >= frames:
            break
        if int(spread[i]) not in picks:
            picks.append(int(spread[i]))
    return sorted(picks[:frames])


def arm_names(shard: Path) -> list[str]:
    """The end effectors' names in `Scene.effectors` order (`r4r.checks.scene.effector_points`:
    the sorted `observation.ee.<arm>.pose` features of the shard's layout)."""

    import json

    import pyarrow.parquet as pq

    from r4r.output import LAYOUT_KEY

    layout = json.loads(pq.read_schema(shard).metadata[LAYOUT_KEY])
    names = sorted(
        k for k in layout["features"] if k.startswith("observation.ee.") and k.endswith(".pose")
    )
    return [k.split(".")[2] for k in names]


FRAME_COLUMNS = ("ee_m2r", "ee_d2m", "ee_shift", "ee_tip", "ee_score")


def frame_table(rows: list[dict]):  # noqa: ANN201 (pyarrow Table)
    """The per-frame rows of a shard (`tips-<k>.parquet`): episode (int32), camera, frame
    (int32), arm, and the scores as float16 (px at 512, ±0.03 at 30 px): compact, ~20 bytes
    per frame and arm."""

    import pyarrow as pa

    return pa.table(
        {
            "episode": pa.array([r["episode"] for r in rows], pa.int32()),
            "camera": pa.array([r["camera"] for r in rows], pa.string()).dictionary_encode(),
            "frame": pa.array([r["frame"] for r in rows], pa.int32()),
            "arm": pa.array([r["arm"] for r in rows], pa.string()).dictionary_encode(),
        }
        | {
            k: pa.array(np.array([r.get(k, np.nan) for r in rows], np.float16), pa.float16())
            for k in FRAME_COLUMNS
        }
    )


def crop_boxes(scene: Scene, view: View, t: int, radius: float = RADIUS) -> list[list[int]]:
    """Square crops `[x0, y0, side]` (video px) around each TCP drawn inside the image at
    timestep `t`: the check's window (`radius` px at 512) and as much again, so a gripper drawn
    up to `radius` off still has the real one in its crop; kept inside the image when it fits."""

    w, h = view.size
    side = round(4 * radius * w / WIDTH)
    out = []
    for u, v in tcp_pixels(scene, view, t, 1.0):
        if not (np.isfinite(u) and np.isfinite(v) and 0 <= u < w and 0 <= v < h):
            continue
        x0 = int(np.clip(round(u - side / 2), 0, max(w - side, 0)))
        y0 = int(np.clip(round(v - side / 2), 0, max(h - side, 0)))
        out.append([x0, y0, side])
    return out


def crop_segmenter(prompt: str, size: int) -> Callable[[np.ndarray], np.ndarray]:
    """Masks [N, S, S] of square crops [N, S, S, 3]: the shared SAM 3 engine at `size` px
    (`r4r.sam3_engine`, where it exists: a crop needs no more than 336 to keep the gripper's
    detail of a 1,008 px frame), else `r4r.rago.segment.segmenter` (SAM 3's own input size)."""

    try:
        from r4r.sam3_engine import Sam3Engine, defaults  # type: ignore[import-not-found]
    except ImportError:
        from r4r.rago.segment import segmenter

        return segmenter(prompt)
    engine = Sam3Engine([prompt], size=size, want="masks", **defaults())

    def masks(images: np.ndarray) -> np.ndarray:
        return np.stack(engine(list(images))[prompt].masks)

    return masks


def segment_crops(
    dataset: str,
    selection: dict,
    out: Path,
    prompt: str = "robot arm",
    size: int = 336,
    batch: int = 64,
) -> dict[str, float]:
    """SAM 3 masks of the crops of `selection` (`{episode: {camera: {frame: [[x0, y0, side],
    ...]}}}`, `crop_boxes`), each crop resized to `size`, masked, and pasted back into a
    frame-size mask (the union of the frame's crops); one bit-packed `.npz` in the layout of
    `r4r.checks.masks.segment`, which `r4r.checks.masks.read_masks` reads."""

    import time

    import cv2

    from r4r.cli import dataset_root
    from r4r.data.lerobot import keyframes

    began = time.perf_counter()
    root = dataset_root(dataset)
    masks_of = crop_segmenter(prompt, size)
    stats = {"load_s": time.perf_counter() - began, "crops": 0, "frames": 0, "mask_s": 0.0}
    arrays: dict[str, np.ndarray] = {}
    pending: list[tuple[str, int, list[int], np.ndarray]] = []  # key, frame index, box, crop
    full: dict[str, np.ndarray] = {}

    def flush() -> None:
        if not pending:
            return
        start = time.perf_counter()
        found = masks_of(np.stack([p[3] for p in pending]))
        stats["mask_s"] += time.perf_counter() - start
        for (key, i, (x0, y0, side), _), mask in zip(pending, found, strict=True):
            target = full[key][i]
            h, w = target.shape
            small = cv2.resize(mask.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST)
            x1, y1 = min(x0 + side, w), min(y0 + side, h)
            target[y0:y1, x0:x1] |= small[: y1 - y0, : x1 - x0] > 0
        stats["crops"] += len(pending)
        pending.clear()

    for episode, cams in selection.items():
        for camera, frames in cams.items():
            wanted = sorted(int(f) for f in frames)
            images = keyframes(root, int(episode), wanted, [camera])[camera]
            images = images.permute(0, 2, 3, 1).numpy()
            key = f"e{episode}_{camera}"
            full[key] = np.zeros(images.shape[:3], bool)
            arrays[f"{key}_frames"] = np.array(wanted)
            arrays[f"{key}_width"] = np.array(images.shape[2])
            for i, f in enumerate(wanted):
                for x0, y0, side in frames[str(f)] if isinstance(frames, dict) else []:
                    crop = np.zeros((side, side, 3), np.uint8)
                    part = images[i, y0 : y0 + side, x0 : x0 + side]
                    crop[: part.shape[0], : part.shape[1]] = part
                    small = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
                    pending.append((key, i, [x0, y0, side], small))
                    if len(pending) >= batch:
                        flush()
            stats["frames"] += len(wanted)
    flush()
    for key, masks in full.items():
        arrays[key] = np.packbits(masks, axis=-1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    return stats


def select_crops(
    shard: Path, dataset: str | None, frames: int, wrists: bool = True, margin: float = 0.03
) -> dict:
    """`{episode: {camera: {frame: [[x0, y0, side], ...]}}}` for every episode of a shard: the
    frames `choose` picks per camera (scene views, and wrist views when `wrists`) and the crops
    around their TCPs (`crop_boxes`)."""

    from r4r.checks.scene import scenes_from_shard

    out: dict[str, dict[str, dict[str, list]]] = {}
    for scene in scenes_from_shard(shard, dataset=dataset):
        for name, view in scene.views.items():
            if view.role != "scene" and not wrists:
                continue
            for t in choose(scene, view, frames, margin):
                boxes = crop_boxes(scene, view, t)
                if boxes:
                    cams = out.setdefault(str(scene.episode), {}).setdefault(name, {})
                    cams[str(int(scene.frames[t]))] = boxes
    return out


def main() -> None:
    import json
    import sys
    from pathlib import Path

    args = sys.argv[1:]
    if not args or args[0] != "segment":
        raise SystemExit(
            "python -m r4r.checks.tips segment DATASET CROPS.json OUT.npz [--size 336] "
            '[--prompt "robot arm"]'
        )
    size = int(args[args.index("--size") + 1]) if "--size" in args else 336
    prompt = args[args.index("--prompt") + 1] if "--prompt" in args else "robot arm"
    took = segment_crops(
        args[1], json.loads(Path(args[2]).read_text()), Path(args[3]), prompt, size
    )
    print(json.dumps(took))


if __name__ == "__main__":
    main()


def max_reach(scene: Scene, view: View, margin: float = 0.03) -> float:
    """The farthest any TCP gets from its position at the first usable frame (m, over the usable
    frames where it is drawn inside the image): the per-camera risk's pose input (the error
    tail grows with reach, docs/verification.md); NaN when no TCP is in view."""

    from r4r.data.episode import usable_steps

    if scene.effectors is None:
        return float("nan")
    steps = [t for t in usable_steps(len(scene.frames)) if view.calibrated(t)]
    if not steps:
        return float("nan")
    w, h = view.size
    tcp = scene.effectors[steps]
    best = float("nan")
    for i, t in enumerate(steps):
        pixels = tcp_pixels(scene, view, t, 1.0)
        for a, (u, v) in enumerate(pixels):
            inside = np.isfinite(u) and margin * w <= u < (1 - margin) * w
            if not (inside and margin * h <= v < (1 - margin) * h):
                continue
            gap = float(np.linalg.norm(tcp[i, a] - tcp[0, a]))
            if np.isfinite(gap) and not gap <= best:
                best = gap
    return best


def reach_rows(shard: Path, dataset: str | None = None) -> list[dict]:
    """`reach` rows (`r4r.checks.eval` columns, metres) of every scene camera of a shard's
    episodes (`max_reach`): CPU only."""

    from r4r.checks.scene import scenes_from_shard

    rows = []
    for scene in scenes_from_shard(shard, dataset=dataset):
        for name, view in scene.views.items():
            if view.role != "scene":
                continue
            value = max_reach(scene, view)
            if np.isfinite(value):
                rows.append(
                    {"dataset": scene.dataset, "episode": scene.episode, "camera": name}
                    | {"role": "scene", "perturbation": "", "confidence": 1.0}
                    | {"method": "reach", "score": value, "estimate_px": float("nan")}
                )
    return rows


def risk(
    estimate: float | None, reach: float | None, prior: float, coef: dict[str, float]
) -> float:
    """p(click error > 30 px at 512) of a scene camera (`priors/qa-risk.json`): a logistic of
    log1p(the CPU estimate, px at 512), the TCP's farthest reach (m, capped at 1.5) and the
    logit of the dataset's calibrated tail share. A missing input takes 0 (estimate, reach)."""

    e = 0.0 if estimate is None or not np.isfinite(estimate) else float(np.log1p(max(estimate, 0)))
    r = 0.0 if reach is None or not np.isfinite(reach) else float(min(reach, 1.5))
    p = min(max(prior, 1e-4), 1 - 1e-4)
    z = coef["bias"] + coef["cam_est_l"] * e + coef["reach_m"] * r
    z += coef["prior_logit"] * float(np.log(p / (1 - p)))
    return float(1 / (1 + np.exp(-z)))
