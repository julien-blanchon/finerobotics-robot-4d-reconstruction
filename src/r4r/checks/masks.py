"""Per-episode QA from robot masks: does the drawn robot lie on the robot a segmentation model
(SAM 3, "robot arm") finds in the frames, and how far is the drawn gripper from it?

A cheap automatic stand-in for clicked fingertips, run on every episode (`r4r produce`, step
`qa`) or on a random sample. Three stages, so the GPU part runs in the SAM 3 environment:

1. `select` (CPU, r4r env): per episode of a shard and per calibrated camera, `QaConfig.frames`
   timesteps spread over the episode (never its first or last frame) where an end effector's
   TCP is drawn inside the image, as source frame indices (JSON).
2. `segment` (GPU, SAM 3 env, `python -m r4r.checks.masks segment`): those frames decoded and
   masked by `r4r.rago.segment.segmenter`, one bit-packed `.npz` per shard.
3. `score` (CPU, r4r env): the robot drawn from the reconstruction (`r4r.checks.render`, the
   lens as written) at a working width of 512 px, against the masks:

   - `mask_tip`: median over frames and effectors of the distance (px at 512) from the drawn
     TCP to the nearest mask pixel, capped at `cap`: 0 when the drawn gripper sits on a robot;
   - `mask_distal`: the mean distance (px at 512, capped) from the drawn distal bodies (bodies
     within `distal` m of a TCP) to the mask: how far the drawn gripper is off the real one;
   - `mask_iou` (score 1 − IoU), `mask_precision` (score 1 − share of drawn pixels on the
     mask), medians over frames;
   - `mask_m2d`: the mean distance (px at 512, capped) from the mask's pixels to the drawn
     robot: real robot parts with nothing drawn on them (an arm drawn elsewhere or not at all);
   - `mask_chamfer`: the mean of the two directions, drawn robot → mask and mask → drawn
     robot (median over frames);
   - `mask_shift`: the 2D shift of the drawn robot that best matches the mask (pooled over
     frames, ±`reach` of the width), its norm in px at 512.

   Rows in the table of `r4r.checks.eval` (`score` higher = worse, `estimate_px` where the
   method is a pixel estimate). `docs/verification.md` ('Automatic per-episode error
   detector') calibrates them against checked clicks and fixes the flags: `mask_m2d` over
   `QaConfig.flag_px` (3 px), and the CPU rule, `r4r check`'s camera estimate over `check_px`
   (20 px), which judges a camera without masks; SAM 3 runs only where that estimate is
   missing (`QaConfig.masks`). `camera_verdicts` turns them, with the episode's own flags, into
   the per-camera verdict of the output.

    python -m r4r.checks.masks select SHARD OUT.json [--dataset NAME]
    python -m r4r.checks.masks segment DATASET SELECTION.json OUT.npz [--prompt "robot arm"]
    python -m r4r.checks.masks score SHARD MASKS.npz OUT.parquet [--dataset NAME]
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from r4r.checks.scene import Scene, View

WIDTH = 512  # working width: every pixel figure is at 512 px wide, as the click bar


@dataclass(frozen=True, slots=True, kw_only=True)
class QaConfig:
    # Frames per camera and episode (masked on the GPU), and candidates they are chosen from
    frames: int = 6
    candidates: int = 24
    # A TCP counts as in view this share of the image size inside its border
    margin: float = 0.03
    # Distances are capped here (px at 512): beyond it the drawn gripper is simply "off"
    cap: float = 64.0
    # Bodies whose origin is within this distance (m) of a TCP (median over the episode) are
    # the distal bodies (gripper, fingers, wrist)
    distal: float = 0.12
    # Shift search: ± this share of the working width
    reach: float = 0.2
    # Frames whose mask covers less than this share of the image say nothing (no robot found)
    min_mask: float = 0.002
    # Wrist views too (off: their drawn gripper stays put and the scores do not follow their
    # click error, docs/verification.md; on: diagnostics)
    wrists: bool = False
    # The episode flag: its worst scene camera's `flag_method` above `flag_px`
    # (calibration 2026-11-18, docs/verification.md: mask → drawn distance; at 3 px it flags 88 %
    # of the episodes whose clicks are > 100 px off, 70 % of those > 50 px, 57 % of > 30 px)
    flag_method: str = "mask_m2d"
    flag_px: float = 3.0
    # The CPU rule, on every scene camera with no GPU: `r4r check`'s camera error estimate
    # (motion, else edge shift; `checks.parquet` `camera` rows) over `check_px` at 512 px wide
    # (calibration 2026-11-18, docs/verification.md 'Automatic per-episode error detector': as
    # good as the masks at a lower flag rate)
    check_px: float = 20.0
    # Which scene cameras get SAM 3 masks: `none`, `nocam` (only those without a CPU estimate:
    # the masks add little where the estimate exists) or `all`
    masks: str = "nocam"
    # The end-effector check (`r4r.checks.tips`): `tips` frames per camera (0: off), the risky
    # moments first (`tips.choose`: each arm's farthest reach and nearest approach to the
    # camera, then spread), a crop around each drawn TCP masked at `tip_size` px by the SAM 3
    # engine (`tips.segment_crops`); per frame and arm in view the window
    # scores, `tips-<k>.parquet`; a camera is flagged (`tips`) when its worst frame's
    # `ee_score` is over `tip_px` (px at 512). Wrist views judge the other arms
    # (`tip_wrists`). Calibration: docs/verification.md, 'Error tail and the end-effector check'
    tips: int = 0
    tip_size: int = 336
    tip_px: float = 30.0
    tip_wrists: bool = True
    # The per-camera risk (`r4r.checks.tips.risk`, `priors/qa-risk.json`): p(error > 30 px)
    # from the CPU estimate, the TCP's farthest reach and the dataset's calibrated tail; a scene
    # camera is flagged (`risk`) above `risk_p` (calibration 2026-11-18: 0.109 reaches 80 % of
    # the > 30 px cameras with the CPU rule, 0.053 90 %, 0.042 95 %; docs/verification.md,
    # 'Error tail and per-camera risk'); None: the risk is reported, not used to flag
    risk: bool = True
    risk_p: float | None = 0.109


def _effectors_in_view(scene: Scene, view: View, t: int, margin: float) -> np.ndarray:
    """Pixels [A, 2] (video px) of the TCPs drawn inside the image at timestep `t`."""

    from r4r.checks.render import project

    if scene.effectors is None or not view.calibrated(t):
        return np.zeros((0, 2))
    points = scene.effectors[t]
    points = points[np.isfinite(points).all(1)]
    if not len(points):
        return np.zeros((0, 2))
    pose = view.camera_from_world[t]
    local = points @ pose[:3, :3].T + pose[:3, 3]
    ahead = local[:, 2] > 0.02
    pixel = project(view, t, local, 1.0)
    w, h = view.size
    inside = (
        ahead
        & (pixel[:, 0] >= margin * w)
        & (pixel[:, 0] < (1 - margin) * w)
        & (pixel[:, 1] >= margin * h)
        & (pixel[:, 1] < (1 - margin) * h)
    )
    return pixel[inside]


def choose(scene: Scene, view: View, config: QaConfig) -> list[int]:
    """Timesteps (indices into the scene) for one camera: `frames` of `candidates` spread over
    the usable steps, those with a TCP in view first (wrist views: any calibrated step)."""

    from r4r.data.episode import usable_steps

    usable = list(usable_steps(len(scene.frames)))
    if not usable:
        return []
    picks = np.unique(np.linspace(0, len(usable) - 1, config.candidates).round().astype(int))
    steps = [usable[i] for i in picks if view.calibrated(usable[i])]
    if view.role == "scene":
        steps = [t for t in steps if len(_effectors_in_view(scene, view, t, config.margin))]
    if len(steps) > config.frames:
        steps = [
            steps[i] for i in np.linspace(0, len(steps) - 1, config.frames).round().astype(int)
        ]
    return steps


def select(
    shard: Path,
    dataset: str | None = None,
    config: QaConfig | None = None,
    skip: set[tuple[int, str]] | None = None,
) -> dict:
    """`{episode: {camera: [source frame indices]}}` for every episode of a shard, without the
    (episode, camera) pairs in `skip` (those a CPU estimate already judges)."""

    from r4r.checks.scene import scenes_from_shard

    config = config or QaConfig()
    out: dict[str, dict[str, list[int]]] = {}
    for scene in scenes_from_shard(shard, dataset=dataset):
        cams = {}
        for name, view in scene.views.items():
            steps: list[int] = []
            if (
                config.masks != "none"
                and (view.role == "scene" or config.wrists)
                and not (skip and (int(scene.episode), name) in skip)
            ):
                steps = choose(scene, view, config)
            if steps:
                cams[name] = [int(scene.frames[t]) for t in steps]
        if cams:
            out[str(scene.episode)] = cams
    return out


def _robust(masks_of: Callable[[np.ndarray], np.ndarray], images: np.ndarray) -> np.ndarray:
    """`masks_of(images)`, split in halves while the GPU runs out of memory (a shared GPU)."""

    try:
        return masks_of(images)
    except RuntimeError as error:  # torch.OutOfMemoryError is a RuntimeError
        if "out of memory" not in str(error).lower() or len(images) == 1:
            raise
        import torch

        torch.cuda.empty_cache()
        half = len(images) // 2
        return np.concatenate([_robust(masks_of, images[:half]), _robust(masks_of, images[half:])])


def segment(
    dataset: str,
    selection: dict,
    out: Path,
    prompt: str = "robot arm",
    device: str = "cuda",
    batch: int = 32,
) -> dict[str, float]:
    """Masks of every selected frame into one `.npz` (keys `e<episode>_<camera>` bit-packed
    [F, H, ⌈W/8⌉], `..._frames`, `..._width`); returns seconds (load, decode wait, masks) and
    frames. Frames are batched across episodes and cameras (`batch` frames of one size per
    call; the model's own forward batch is `R4R_SAM3_BATCH`), and decoded by two threads
    ahead of the GPU."""

    from concurrent.futures import ThreadPoolExecutor

    from r4r.cli import dataset_root
    from r4r.data.lerobot import keyframes
    from r4r.rago.segment import segmenter

    began = time.perf_counter()
    root = dataset_root(dataset)
    masks_of = segmenter(prompt, device=device)
    loaded = time.perf_counter()
    arrays: dict[str, np.ndarray] = {}
    stats = {"frames": 0, "mask_s": 0.0, "decode_wait_s": 0.0, "calls": 0}
    jobs = [(int(e), c, list(w)) for e, cams in selection.items() for c, w in cams.items()]
    pending: dict[tuple[int, ...], list[tuple[str, list[int], np.ndarray]]] = {}

    def decode(job: tuple[int, str, list[int]]) -> tuple[str, list[int], np.ndarray]:
        episode, camera, wanted = job
        frames = keyframes(root, episode, wanted, [camera])[camera]
        return f"e{episode}_{camera}", wanted, frames.permute(0, 2, 3, 1).numpy()

    def flush(shape: tuple[int, ...]) -> None:
        group = pending.pop(shape, [])
        if not group:
            return
        start = time.perf_counter()
        found = _robust(masks_of, np.concatenate([g[2] for g in group]))
        stats["mask_s"] += time.perf_counter() - start
        stats["calls"] += 1
        at = 0
        for key, wanted, images in group:
            part = found[at : at + len(images)]
            at += len(images)
            arrays[key] = np.packbits(part, axis=-1)
            arrays[f"{key}_frames"] = np.array(wanted)
            arrays[f"{key}_width"] = np.array(part.shape[-1])
            stats["frames"] += len(images)

    with ThreadPoolExecutor(2) as pool:
        decoded = pool.map(decode, jobs)
        while True:
            wait = time.perf_counter()
            item = next(decoded, None)
            stats["decode_wait_s"] += time.perf_counter() - wait
            if item is None:
                break
            shape = item[2].shape[1:]
            pending.setdefault(shape, []).append(item)
            if sum(len(g[2]) for g in pending[shape]) >= batch:
                flush(shape)
    for shape in list(pending):
        flush(shape)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    return {"load_s": loaded - began} | stats


def read_masks(path: Path) -> dict[tuple[int, str], dict[int, np.ndarray]]:
    """(episode, camera) -> source frame -> bool mask [H, W]."""

    stored = np.load(path)
    out: dict[tuple[int, str], dict[int, np.ndarray]] = {}
    for key in stored.files:
        if key.endswith(("_frames", "_width")):
            continue
        episode, camera = key[1:].split("_", 1)
        width = int(stored[f"{key}_width"])
        bits = np.unpackbits(stored[key], axis=-1)[..., :width].astype(bool)
        frames = stored[f"{key}_frames"].tolist()
        out[int(episode), camera] = dict(zip(frames, bits, strict=True))
    return out


def distal_bodies(scene: Scene, distance: float) -> set[int]:
    """Bodies whose origin lies within `distance` (m) of a TCP, median over the episode."""

    if scene.effectors is None:
        return set()
    origins = scene.world_from_body[:, :, :3, 3]  # [T, L, 3]
    tcp = scene.effectors  # [T, A, 3]
    gap = np.linalg.norm(origins[:, :, None] - tcp[:, None], axis=-1)  # [T, L, A]
    near = np.nanmedian(np.nanmin(gap, axis=2), axis=0)
    return {int(b) for b in np.flatnonzero(near < distance)}


def _shift(masks: list[np.ndarray], drawn: list[np.ndarray], reach: int) -> float:
    """Norm of the 2D shift (px) of the drawn silhouettes that best matches the masks, pooled:
    maximises Σ drawn(p) · (2 · mask(p + d) − 1) (overlap minus spill)."""

    import cv2

    total = None
    for mask, robot in zip(masks, drawn, strict=True):
        if robot.sum() == 0:
            continue
        field = np.where(mask, 1.0, -1.0).astype(np.float32)
        padded = cv2.copyMakeBorder(
            field, reach, reach, reach, reach, cv2.BORDER_CONSTANT, value=-1.0
        )
        score = cv2.matchTemplate(padded, (robot > 0).astype(np.float32), cv2.TM_CCORR)
        score /= max(float((robot > 0).sum()), 1.0)
        total = score if total is None else total + score
    if total is None:
        return float("nan")
    row, col = np.unravel_index(int(np.argmax(total)), total.shape)
    return float(np.hypot(row - reach, col - reach))


def score_camera(
    scene: Scene, view: View, masks: dict[int, np.ndarray], distal: set[int], config: QaConfig
) -> dict[str, float] | None:
    """The mask scores of one camera (px at 512), or None when no frame has a mask."""

    import cv2

    from r4r.checks.render import silhouette

    lookup = {int(f): t for t, f in enumerate(scene.frames)}
    scale = WIDTH / view.size[0]
    tips, dists, ious, precs, kept_masks, kept_drawn = [], [], [], [], [], []
    m2d, chamfer = [], []
    for frame, mask in sorted(masks.items()):
        t = lookup.get(int(frame))
        if t is None or not view.calibrated(t):
            continue
        h = round(mask.shape[0] * WIDTH / mask.shape[1])
        small = cv2.resize(mask.astype(np.uint8), (WIDTH, h), interpolation=cv2.INTER_NEAREST) > 0
        if small.mean() < config.min_mask:
            continue
        robot = silhouette(scene, view, t, scale, (h, WIDTH)) > 0
        far = np.minimum(
            cv2.distanceTransform((~small).astype(np.uint8), cv2.DIST_L2, 5), config.cap
        )
        if robot.any():
            back = np.minimum(
                cv2.distanceTransform((~robot).astype(np.uint8), cv2.DIST_L2, 5), config.cap
            )
            m2d.append(float(back[small].mean()))
            chamfer.append(0.5 * (float(far[robot].mean()) + m2d[-1]))
            union = (robot | small).sum()
            ious.append(float((robot & small).sum() / max(union, 1)))
            precs.append(float((robot & small).sum() / robot.sum()))
            kept_masks.append(small)
            kept_drawn.append(robot.astype(np.uint8))
        if distal:
            part = silhouette(scene, view, t, scale, (h, WIDTH), distal) > 0
            if part.any():
                dists.append(float(far[part].mean()))
        for u, v in _effectors_in_view(scene, view, t, 0.0) * scale:
            tips.append(float(far[min(int(v), h - 1), min(int(u), WIDTH - 1)]))
    if not ious and not tips and not dists:
        return None
    nan = float("nan")
    return {
        "mask_tip": float(np.median(tips)) if tips else nan,
        "mask_distal": float(np.median(dists)) if dists else nan,
        "mask_iou": 1.0 - float(np.median(ious)) if ious else nan,
        "mask_precision": 1.0 - float(np.median(precs)) if precs else nan,
        "mask_shift": _shift(kept_masks, kept_drawn, round(config.reach * WIDTH))
        if kept_masks
        else nan,
        "mask_m2d": float(np.median(m2d)) if m2d else nan,
        "mask_chamfer": float(np.median(chamfer)) if chamfer else nan,
        "frames": float(len(ious)),
    }


METHODS = (
    "mask_tip",
    "mask_distal",
    "mask_iou",
    "mask_precision",
    "mask_shift",
    "mask_m2d",
    "mask_chamfer",
)
PIXELS = {"mask_tip", "mask_distal", "mask_shift", "mask_m2d", "mask_chamfer"}


def score(
    shard: Path,
    masks: Path,
    dataset: str | None = None,
    config: QaConfig | None = None,
    skip: set[tuple[int, str]] | None = None,
    frames: list[dict] | None = None,
    tip_masks: Path | None = None,
) -> list[dict]:
    """Rows (`r4r.checks.eval` columns) of every masked camera of a shard's episodes: the mask
    scores (`METHODS`) of the cameras the mask QA chose (not in `skip`: a CPU estimate judges
    those), and with `config.tips` the end-effector check's per-camera rows (`TIP_METHODS`:
    the worst frame's `ee_score`, the frames judged); its per-frame rows (episode, camera,
    frame, arm, `ee_*`) are appended to `frames` when given. `tip_masks`: the end-effector
    check's own masks (crops pasted into frames, `r4r.checks.tips.segment_crops`); without it
    the check reads `masks`."""

    from r4r.checks import tips
    from r4r.checks.scene import scenes_from_shard

    config = config or QaConfig()
    found = read_masks(masks) if masks.exists() else {}
    tipped = read_masks(tip_masks) if tip_masks is not None and tip_masks.exists() else found
    episodes = {e for e, _ in found} | {e for e, _ in tipped}
    rows = []
    for scene in scenes_from_shard(shard, episodes, dataset=dataset):
        began = time.process_time()
        distal = distal_bodies(scene, config.distal)
        bodies = tips.arm_bodies(scene) if config.tips else []
        arms = tips.arm_names(shard) if config.tips else []
        part = []
        for name, view in scene.views.items():
            base = {"dataset": scene.dataset, "episode": scene.episode, "camera": name}
            chosen = (scene.episode, name) in found and (
                config.masks != "none"
                and (view.role == "scene" or config.wrists)
                and not (skip and (scene.episode, name) in skip)
            )
            result = (
                score_camera(scene, view, found[scene.episode, name], distal, config)
                if chosen
                else None
            )
            if result is not None:
                head = base | {"role": view.role, "perturbation": ""}
                head |= {"confidence": result["frames"]}
                for method in METHODS:
                    value = result[method]
                    pixel = method in PIXELS
                    part.append(
                        head
                        | {
                            "method": method,
                            "score": value,
                            "estimate_px": value if pixel else np.nan,
                        }
                    )
            if (
                config.tips
                and (view.role == "scene" or config.tip_wrists)
                and (scene.episode, name) in tipped
            ):
                masked = tipped[scene.episode, name]
                part += _tip_rows(scene, view, masked, bodies, arms, base, frames)
        seconds = time.process_time() - began
        rows += [r | {"seconds": seconds} for r in part]
    return rows


TIP_METHODS = ("ee_score", "ee_frames")


def _tip_rows(
    scene: Scene,
    view: View,
    masks: dict[int, np.ndarray],
    bodies: list[set[int]],
    arms: list[str],
    base: dict,
    frames: list[dict] | None,
) -> list[dict]:
    """The end-effector check of one camera (`r4r.checks.tips.frame_scores` on each masked
    frame): per-camera rows (worst `ee_score` over frames and arms, frames judged), per-frame
    rows into `frames`."""

    from r4r.checks import tips

    lookup = {int(f): t for t, f in enumerate(scene.frames)}
    worst, judged = float("nan"), 0
    for frame, mask in sorted(masks.items()):
        t = lookup.get(int(frame))
        if t is None:
            continue
        got = tips.frame_scores(scene, view, t, mask, bodies)
        if got is None:
            continue
        judged += 1
        for a, value in enumerate(got["ee_score"]):
            if not np.isfinite(value):
                continue
            worst = value if not np.isfinite(worst) else max(worst, value)
            if frames is not None:
                frames.append(
                    base
                    | {"frame": int(frame), "arm": arms[a] if a < len(arms) else str(a)}
                    | {k: round(float(v[a]), 2) for k, v in got.items()}
                )
    if not judged:
        return []
    head = base | {"role": view.role, "perturbation": "", "confidence": float(judged)}
    return [
        head | {"method": "ee_score", "score": worst, "estimate_px": worst},
        head | {"method": "ee_frames", "score": float(judged), "estimate_px": np.nan},
    ]


def episode_flags(
    rows: list[dict], config: QaConfig | None = None
) -> dict[int, tuple[float, bool]]:
    """Per episode: its worst scene camera's `flag_method` (px at 512) and the flag."""

    config = config or QaConfig()
    worst: dict[int, float] = {}
    for r in rows:
        if r["method"] != config.flag_method or r.get("role") != "scene":
            continue
        value = r["score"]
        if value is None or not np.isfinite(value):
            continue
        worst[int(r["episode"])] = max(worst.get(int(r["episode"]), -1.0), float(value))
    return {e: (v, v > config.flag_px) for e, v in worst.items()}


VERDICTS = ("ok", "flagged", "unchecked", "nan")


def video_widths(root: Path) -> dict[str, float]:
    """Camera -> video width (px) from a LeRobot root's `meta/info.json`."""

    info = json.loads((root / "meta" / "info.json").read_text())
    out = {}
    for key, feature in info["features"].items():
        if feature.get("dtype") != "video":
            continue
        width = (feature.get("info") or {}).get("video.width")
        names = feature.get("names") or []
        if width is None and "width" in names:
            width = feature["shape"][names.index("width")]
        if width:
            out[key.split(".")[-1]] = float(width)
    return out


def check_estimates(rows: list[dict], widths: dict[str, float]) -> dict[tuple[int, str], float]:
    """(episode, camera) -> `r4r check`'s camera error estimate at 512 px wide (`camera` rows of
    `checks.parquet`, in video pixels; `widths`: camera -> video width), finite ones only."""

    out = {}
    for r in rows:
        if r.get("method") != "camera" or r.get("role") != "scene":
            continue
        value, width = r.get("estimate_px"), widths.get(str(r["camera"]))
        if value is not None and width and np.isfinite(value):
            out[int(r["episode"]), str(r["camera"])] = float(value) * WIDTH / width
    return out


def camera_verdicts(
    record: dict,
    flags: dict,
    rows: list[dict],
    config: QaConfig | None = None,
    estimates: dict[str, float] | None = None,
    risk_table: dict | None = None,
    dataset: str = "",
) -> dict[str, dict]:
    """Per camera of one episode, the QA verdict (`docs/output-spec.md`, `qa`):

    - `nan`: the camera is written NaN (not calibrated): no pose;
    - `unchecked`: the camera is posed, but nothing judged it (a wrist view, or a scene view
      with no CPU estimate, no masked frame where a TCP is drawn) and no rule fired;
    - `flagged`: a rule fired, listed in `reasons`: `sync` / `frozen` (the episode is not
      valid), `fit` (the light route's fit check), `fallback` (the camera's setup has no block
      and took the dataset-level values), `correct` (`r4r correct` found a turn past its gate,
      so the camera is off by more than it corrects), `failed` (no reconstruction), `check`
      (`r4r check`'s camera error estimate over `check_px`), `qa` (the camera's mask score
      `flag_method` over `flag_px`), `tips` (the end-effector check's worst frame over
      `tip_px`, `r4r.checks.tips`), `risk` (the scene camera's risk over `risk_p`);
    - `ok`: judged by the CPU estimate, the masks or the end-effector check, and no rule fired.

    `record`: the episode's shard record (`cameras`, `corrections`, `error`); `flags`: its row
    of `flags.parquet` (`sync_flagged`, `frozen`, `fit_flagged`, `fallback`); `rows`: its
    `qa-<k>.parquet` rows; `estimates`: camera -> CPU estimate at 512 px (`check_estimates`).
    `risk_table`: `priors/qa-risk.json` (coefficients, dataset priors), for the scene cameras'
    risk from the CPU estimate and the `reach` rows. Returns `{camera: {"verdict", "reasons",
    "qa_px", "check_px", "tip_px", "risk"}}`."""

    config = config or QaConfig()
    scored, tipped, reach = _camera_scores(rows, config)
    fired = {
        "failed": record.get("error") is not None,
        "sync": flags.get("sync_flagged"),
        "frozen": flags.get("frozen"),
        "fit": flags.get("fit_flagged"),
    }
    episode = [name for name, on in fired.items() if on]
    fallback = str(flags.get("fallback") or "")
    corrections = record.get("corrections") or {}
    out = {}
    for camera, how in (record.get("cameras") or {}).items():
        if how == "not calibrated":
            out[camera] = {
                "verdict": "nan",
                "reasons": "",
                "qa_px": None,
                "check_px": None,
                "tip_px": None,
                "risk": None,
            }
            continue
        reasons = list(episode)
        if "*=" in fallback or f"{camera}=" in fallback:
            reasons.append("fallback")
        fix = corrections.get(camera)
        if isinstance(fix, dict) and not fix.get("applied") and " > " in str(fix.get("reason")):
            reasons.append("correct")  # a turn past the gate: the camera is off by more
        estimate = (estimates or {}).get(camera)
        if estimate is not None and estimate > config.check_px:
            reasons.append("check")
        value = scored.get(camera)
        if value is not None and value > config.flag_px:
            reasons.append("qa")
        tip = tipped.get(camera)
        if tip is not None and tip > config.tip_px:
            reasons.append("tips")
        p = _camera_risk(config, risk_table, dataset, estimate, reach.get(camera))
        if p is not None and config.risk_p is not None and p > config.risk_p:
            reasons.append("risk")
        judged = value is not None or estimate is not None or tip is not None
        verdict = "flagged" if reasons else ("ok" if judged else "unchecked")
        out[camera] = {
            "verdict": verdict,
            "reasons": ",".join(reasons),
            "qa_px": None if value is None else round(value, 2),
            "check_px": None if estimate is None else round(estimate, 2),
            "tip_px": None if tip is None else round(tip, 2),
            "risk": None if p is None else round(p, 3),
        }
    return out


def _camera_scores(
    rows: list[dict], config: QaConfig
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Per camera from an episode's QA rows: the mask score (`flag_method`, scene views), the
    end-effector check's worst frame (`ee_score`) and the TCP's reach (`reach`), finite only."""

    scored: dict[str, float] = {}
    tipped: dict[str, float] = {}
    reach: dict[str, float] = {}
    for r in rows:
        value = r["score"]
        if value is None or not np.isfinite(value):
            continue
        if r["method"] == config.flag_method and r.get("role") == "scene":
            scored[str(r["camera"])] = float(value)
        elif r["method"] == "ee_score":
            tipped[str(r["camera"])] = float(value)
        elif r["method"] == "reach":
            reach[str(r["camera"])] = float(value)
    return scored, tipped, reach


def _camera_risk(
    config: QaConfig,
    table: dict | None,
    dataset: str,
    estimate: float | None,
    reach: float | None,
) -> float | None:
    """The scene camera's risk (`r4r.checks.tips.risk`), None without a table or any input."""

    if not config.risk or not table or (estimate is None and reach is None):
        return None
    from r4r.checks.tips import risk

    prior = table["prior"].get(_family_name(dataset), table["default_prior"])
    return risk(estimate, reach, prior, table["coef"])


def _family_name(dataset: str) -> str:
    """`family/name` of a dataset given as `family/datasets/name` or `family/name`."""

    parts = dataset.split("/")
    return f"{parts[0]}/{parts[-1]}" if len(parts) >= 2 else dataset


def risk_table() -> dict:
    """`priors/qa-risk.json` (the per-camera risk's coefficients and dataset priors)."""

    from r4r.data.priors import PRIORS

    return json.loads((PRIORS / "qa-risk.json").read_text())


def main() -> None:
    args = sys.argv[1:]
    dataset = args[args.index("--dataset") + 1] if "--dataset" in args else None
    if args[0] == "select":
        Path(args[2]).write_text(json.dumps(select(Path(args[1]), dataset)))
    elif args[0] == "segment":
        prompt = args[args.index("--prompt") + 1] if "--prompt" in args else "robot arm"
        took = segment(args[1], json.loads(Path(args[2]).read_text()), Path(args[3]), prompt)
        print(json.dumps(took))
    elif args[0] == "score":
        from r4r.checks.eval import write_rows

        write_rows(score(Path(args[1]), Path(args[2]), dataset), Path(args[3]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
