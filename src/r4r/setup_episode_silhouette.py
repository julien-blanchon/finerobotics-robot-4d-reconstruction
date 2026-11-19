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
   of `[R, t]` camera-to-base poses, OpenCV axes, relative to `priors/`; or `"stations"`: every
   calibrated pose of the camera in the priors, the dataset's, each station block's and the
   episodes table's records, at most `seed_cap`), Adam. With `screen`, the loss is first
   evaluated at every seed as it is and only the `screen` best are jittered and fitted (many
   seeds, e.g. DROID's thousands of recorded exteriors);
4. the gate: the best start's loss at most `gate_loss` (the calibration episodes' 95th
   percentile). A passing episode gets the pose as the camera's recorded pose in the episodes
   table (`x, y, z, qw, qx, qy, qz`, held: the fast route); every tried episode gets
   `sil_loss.<camera>` (the failure flag reads it), so a later run does not try it again. A
   failing episode has no pose: the camera stays uncalibrated (NaN under `--uncalibrated nan`);
5. with `check_px`, a second, independent gate: the passing episodes are reconstructed with
   their new pose and `r4r check`'s camera error estimate (edge and motion shifts of the drawn
   robot on the image, no masks: `r4r.checks.episode`) must be finite and at most `check_px` at
   512 px wide, else the pose is removed again; `sil_check.<camera>` records the estimate.

With `uncovered`, only the episodes whose camera the route leaves uncalibrated are tried (no
station block, a gate-rejected or too-small setup, no record, only a start): a calibrated
setup or record is never replaced.

Validated on Full Folding (`priors/onboarding/enactic__openarm.md`, 'Base camera, round 9').
`r4r produce --masks DIR` keeps the masks in `DIR/<camera>`.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

    from r4r.produce import SetupContext

LOSS = "sil_loss."
CHECK = "sil_check."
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
    seed_cap: int = 400  # `seeds: "stations"`: at most this many calibrated poses
    screen: int = 0  # >0: fit only the starts of the `screen` seeds of lowest loss
    uncovered: bool = False  # only episodes whose camera the route leaves uncalibrated
    check_px: float = 0.0  # >0: `r4r check`'s camera estimate (px at 512) must be below
    # (metres, degrees, count): `count` candidates jittered that far around the seeds, added to
    # them before `screen` (a setup unlike every calibrated one: a camera much nearer the arm)
    wide: tuple[float, float, int] = ()  # type: ignore[assignment]
    # Speed (docs/production.md, 'Why some cameras are uncalibrated', cost): the nearest drawn
    # point of each mask pixel found again every `refresh` Adam steps (kept in between, as ICP
    # does); with `screen`, every seed first ranked on `screen_frames` of the frames and only
    # the best `8 x screen` ranked on all (0: all seeds on all frames)
    refresh: int = 1
    screen_frames: int = 0
    # Per setup (module doc, 'Per setup'): the episodes' setup key (`setup_keys`), the probes
    # fitted alone per setup, the probes' agreement (px at 512) that makes their poses the
    # setup's candidates, the frames masked per other episode and the loss under which it takes
    # its best candidate; `fallback`: a member no candidate fits is fitted alone
    # Seeds from the episode's session: this camera's records in the episodes whose record of
    # the `mates` camera is the same as this episode's (DROID: a session's calibration is shared
    # by its episodes), always fitted, before the screened ones
    mates: str = ""
    # Another root with the same videos (robointer-droid: DROID's), whose episodes table this
    # stage already filled, and the episode map (a parquet relative to priors/: columns
    # <this root's name> and <the other's>, e.g. `robointer`, `droid`): a mapped episode takes
    # the other's outcome (pose or refusal) instead of being fitted; a mapped episode the other
    # has not tried yet is left for a later run; an unmapped one is fitted
    # >0 (with `mates`): a fit is kept only when it lands within `mates_px` (px at 512, the
    # robot drawn on the episode's frames) of one of its session's records, and that record is
    # written instead of the fit (DROID: the per-episode fit alone passes its gates 16 % of the
    # time more than 30 px off; docs/production.md)
    mates_px: float = 0.0
    copy_from: str = ""
    copy_map: str = ""
    setup_key: str = ""
    probes: int = 3
    agree_px: float = 10.0
    verify_frames: int = 3
    verify_loss: float = 0.0  # 0: `gate_loss`
    fallback: bool = False
    note: str = ""  # documentation only

    @classmethod
    def parse(cls, raw: dict[str, object]) -> Options:
        values = dict(raw)
        if "wide" in values:
            values["wide"] = tuple(values["wide"])  # type: ignore[arg-type]
        if "moving" in values:
            values["moving"] = tuple(int(v) for v in values["moving"])  # type: ignore[union-attr]
        return cls(**values)  # type: ignore[arg-type]


def produce_stage(context: SetupContext, options: dict[str, object]) -> None:
    """`r4r produce`'s entry (`SETUP_STAGES["episode_silhouette"]`): this worker's episodes with
    no `sil_loss.<camera>` yet, in batches (mask, fit, write)."""

    o = Options.parse(options)
    todo = untried(context.root, o.camera, context.episodes)
    if o.uncovered:
        todo = uncovered(context.root, o.camera, todo)
    todo = todo[: o.limit or None]
    print(f"setup episode_silhouette {o.camera}: {len(todo)} episodes to fit")
    if o.copy_from:
        todo = copy_rows(context, o, todo)  # what is not mapped goes on alone
    if o.setup_key:
        todo = run_keyed(context, o, todo)  # what has no setup key goes on alone
    step = max(len(todo), 1) if context.masks_only else o.batch  # masks: one SAM 3 load
    for start in range(0, len(todo), step):
        rows = run_batch(context, o, todo[start : start + step])
        record(context, o, rows)
        kept = sum(r.get("pose") is not None for r in rows)
        print(f"episode_silhouette {start + len(rows)}/{len(todo)}: {kept} of {len(rows)} kept")


def record(context: SetupContext, o: Options, rows: list[dict]) -> None:
    """`rows` into the episodes table, through the check gate (`confirm`) when asked, and
    appended to the stage's log, under the stage's lock."""

    from r4r.produce import _locked

    with _locked(context.target / f".setup-episode-silhouette-{o.camera}.lock"):
        write(context.root, o.camera, rows)
        if o.check_px > 0 and not context.masks_only:
            confirm(context, o, rows)
            write(context.root, o.camera, rows)
        with log_path(context, o.camera).open("a") as log:
            for row in rows:
                log.write(json.dumps(row) + "\n")


def copy_rows(context: SetupContext, o: Options, todo: list[int]) -> list[int]:
    """`copy_from`: `todo`'s mapped episodes take the other root's outcome (written as this
    stage's rows); returns the unmapped episodes (fitted by the caller)."""

    import pyarrow.parquet as pq

    from r4r.cli import dataset_root
    from r4r.data.priors import PRIORS, episode_table_path

    other = dataset_root(o.copy_from)
    mine, theirs = pq.read_table(PRIORS / o.copy_map).column_names[:2]
    table = pq.read_table(PRIORS / o.copy_map).to_pandas().dropna().astype(int)
    to_other = dict(zip(table[mine], table[theirs], strict=True))
    done: dict[int, dict] = {}
    path = episode_table_path(other)
    if path.exists() and LOSS + o.camera in pq.read_schema(path).names:
        t = pq.read_table(path).to_pandas()
        t = t[(t.camera == o.camera) & t[LOSS + o.camera].notna()]
        check = t[CHECK + o.camera] if CHECK + o.camera in t else [None] * len(t)
        poses = t[list(POSE)].to_numpy()
        for e, loss, c, pose in zip(t.episode, t[LOSS + o.camera], check, poses, strict=True):
            ok = bool(np.isfinite(pose).all())
            done[int(e)] = {
                "loss": float(loss),
                "check_px": None if c is None or not np.isfinite(c) else float(c),
                "pose": [float(v) for v in pose] if ok else None,
            }
    rows, loose = [], []
    for e in todo:
        if e not in to_other:
            loose.append(e)
        elif to_other[e] in done:
            found = done[to_other[e]]
            rows.append(
                {"episode": e, "camera": o.camera, **found, "rejected": None,
                 "gate": f"copied from {o.copy_from} episode {to_other[e]}"}  # fmt: skip
            )
    if rows:
        from r4r.produce import _locked

        with _locked(context.target / f".setup-episode-silhouette-{o.camera}.lock"):
            write(context.root, o.camera, rows)
            with log_path(context, o.camera).open("a") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
    print(f"episode_silhouette {o.camera}: {len(rows)} copied from {o.copy_from}, "
          f"{len(todo) - len(rows) - len(loose)} left for a later run, {len(loose)} unmapped")
    return loose


def log_path(context: SetupContext, camera: str) -> Path:
    """The stage's log of every tried episode, one per HF job (`$JOB`: the jobs of a run share
    one output folder)."""

    job = os.environ.get("JOB")
    suffix = f"-job{job}" if job else ""
    return context.target / f"setup-episode-silhouette-{camera}{suffix}.jsonl"


def run_keyed(context: SetupContext, o: Options, todo: list[int]) -> list[int]:
    """The per-setup route (module doc, 'Per setup') over `todo`'s keyed episodes, setup by
    setup; returns the episodes with no setup key (fitted alone by the caller)."""

    keys = setup_keys(context.root, o.setup_key)
    wanted = set(todo)
    tried = tried_poses(context.root, o.camera)
    # A setup's episodes this stage may place, over the whole dataset: uncovered now, or placed
    # or refused by it before. The same in every worker and in a resumed run, so are the probes
    pool = set(uncovered(context.root, o.camera, sorted(keys))) | set(tried)
    members: dict[str, list[int]] = {}
    for e in sorted(keys, key=lambda e: (keys[e][1], e)):
        if e in pool:
            members.setdefault(keys[e][0], []).append(e)
    loose = [e for e in todo if e not in keys]
    if context.masks_only:  # one SAM 3 pass over every setup's probes and members
        mask_setups(context, o, members, wanted, tried)
        return loose
    for name in sorted(members):
        everyone = members[name]
        if not wanted & set(everyone):
            continue
        probes = spread(everyone, o.probes)
        new = [p for p in probes if p not in tried]
        if new:
            rows = run_batch(context, o, new)
            for r in rows:
                r["setup"] = f"{name}: probe"
            record(context, o, rows)
            tried = tried_poses(context.root, o.camera)
        kept = {p: tried[p] for p in probes if tried.get(p) is not None}
        candidates = agreeing(context, o, kept)
        rest = [e for e in everyone if e in wanted and e not in probes]
        print(
            f"episode_silhouette setup {name}: probes {len(kept)} of {len(probes)} kept, "
            f"{len(candidates)} candidates, {len(rest)} members"
        )
        for start in range(0, len(rest), o.batch):
            batch = rest[start : start + o.batch]
            if not candidates and not context.masks_only:  # no agreed pose
                if o.fallback:  # the members alone, else left NaN
                    rows = run_batch(context, o, batch)
                    record(context, o, rows)
                continue
            rows = verify_batch(context, o, batch, candidates, name)
            refused = [r["episode"] for r in rows if r["pose"] is None]
            if o.fallback and refused:
                rows = [r for r in rows if r["pose"] is not None]
                rows += run_batch(context, o, refused)
            record(context, o, rows)
    return loose


def mask_setups(
    context: SetupContext, o: Options, members: dict[str, list[int]], wanted: set[int],
    tried: dict[int, list[float] | None],
) -> None:  # fmt: skip
    """`--masks-only`: the masks the per-setup route will read, in one `r4r segment` call:
    every untried probe's `frames`, every other wanted member's `verify_frames`."""

    from r4r.data.lerobot import load_episode

    chosen: dict[str, dict[str, list[int]]] = {}
    for name in sorted(members):
        everyone = members[name]
        if not wanted & set(everyone):
            continue
        probes = spread(everyone, o.probes)
        for e in everyone:
            if e in tried or (e not in probes and e not in wanted):
                continue
            try:
                state = load_episode(context.root, e, decode=()).state.numpy()
            except (FileNotFoundError, OSError, RuntimeError):
                continue
            frames = pick_frames(state, o.frames, o.moving, o.moving_deg)
            if e in probes and frames:
                chosen[f"e{e}"] = {str(e): frames}
            elif frames:
                chosen[f"v{e}"] = {str(e): spread(frames, o.verify_frames)}
    work = context.target / f".setup-episode-silhouette-{o.camera}-masks"
    masks = work / "masks" if context.masks is None else context.masks / o.camera
    masks.mkdir(parents=True, exist_ok=True)
    segment_masks(context, o, chosen, masks, work)
    print(f"episode_silhouette {o.camera}: {len(chosen)} episodes masked for the setups")
    shutil.rmtree(work, ignore_errors=True)


def segment_masks(
    context: SetupContext, o: Options, chosen: dict[str, dict[str, list[int]]], masks: Path,
    work: Path,
) -> None:  # fmt: skip
    """SAM 3 masks (`r4r segment` on the GPU runner) of the `chosen` keys not yet in `masks`
    (`--masks` from an earlier GPU pass: no SAM 3 needed here)."""

    todo = {k: v for k, v in chosen.items() if not (masks / f"{k}.npz").exists()}
    if not todo:
        return
    work.mkdir(parents=True, exist_ok=True)
    selection = work / "selection.json"
    selection.write_text(json.dumps(todo))
    sam3 = os.environ.get("R4R_SAM3_PYTHON", "")
    context.gpu(
        ["segment", context.dataset, o.camera, str(selection), str(masks)]
        + (["--python", sam3] if sam3 else [])
    )


def spread(items: list[int], count: int) -> list[int]:
    """`count` of `items` evenly spread over their order (all when fewer)."""

    if count >= len(items):
        return list(items)
    picks = np.unique(np.linspace(0, len(items) - 1, count).round().astype(int))
    return [items[i] for i in picks]


def tried_poses(root: Path, camera: str) -> dict[int, list[float] | None]:
    """Episodes this stage tried for `camera` (a `sil_loss.<camera>`): their written pose, or
    None where it was refused."""

    import pyarrow.parquet as pq

    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    if not path.exists() or LOSS + camera not in pq.read_schema(path).names:
        return {}
    t = pq.read_table(path)
    columns = [t[k].to_pylist() for k in POSE] if set(POSE) <= set(t.column_names) else None
    out: dict[int, list[float] | None] = {}
    for i, (e, c, v) in enumerate(
        zip(t["episode"].to_pylist(), t["camera"].to_pylist(), t[LOSS + camera].to_pylist(),
            strict=True)
    ):  # fmt: skip
        if c != camera or v is None:
            continue
        pose = [col[i] for col in columns] if columns else None
        ok = pose is not None and all(x is not None and math.isfinite(x) for x in pose)
        out[int(e)] = pose if ok else None
    return out


def agreeing(
    context: SetupContext, o: Options, kept: dict[int, list[float]]
) -> list[list[float]]:
    """The setup's candidate poses: the kept probes' poses that agree with another kept
    probe's within `agree_px` (the robot drawn by both on both probes' frames, px at 512),
    best agreement first; every kept pose when `agree_px` is 0."""

    from r4r.data.lerobot import load_episode

    if o.agree_px <= 0:
        return list(kept.values())
    fitter = Fitter.of(context.root, o, "cpu", next(iter(kept), 0)) if len(kept) > 1 else None
    if fitter is None:
        return []
    frames = {
        p: pick_frames(load_episode(context.root, p, decode=()).state.numpy(), o.frames,
                       o.moving, o.moving_deg)
        for p in kept
    }  # fmt: skip
    worst: dict[int, float] = {}
    for a in kept:
        for b in kept:
            if a < b:
                px = 0.5 * (
                    fitter.drawn_px(a, frames[a], kept[a], kept[b])
                    + fitter.drawn_px(b, frames[b], kept[a], kept[b])
                )
                if px <= o.agree_px:
                    worst[a] = min(worst.get(a, math.inf), px)
                    worst[b] = min(worst.get(b, math.inf), px)
    return [kept[p] for p in sorted(worst, key=worst.get)]  # type: ignore[arg-type]


def verify_batch(
    context: SetupContext, o: Options, episodes: list[int], candidates: list[list[float]],
    name: str,
) -> list[dict]:  # fmt: skip
    """Members of a setup: `verify_frames` masked frames each, scored at every candidate; the
    best candidate is the episode's pose when its loss is at most `verify_loss`."""

    from r4r.data.lerobot import load_episode
    from r4r.rago import segment

    work = context.target / f".setup-episode-silhouette-{o.camera}-v{episodes[0]}"
    masks = work / "masks" if context.masks is None else context.masks / o.camera
    masks.mkdir(parents=True, exist_ok=True)
    chosen: dict[str, dict[str, list[int]]] = {}
    for e in episodes:
        try:
            state = load_episode(context.root, e, decode=()).state.numpy()
        except (FileNotFoundError, OSError, RuntimeError):
            continue  # untried: a later run tries it again
        frames = spread(pick_frames(state, o.frames, o.moving, o.moving_deg), o.verify_frames)
        if frames:
            chosen[f"v{e}"] = {str(e): frames}
    began = time.perf_counter()
    segment_masks(context, o, chosen, masks, work)
    mask_s = (time.perf_counter() - began) / max(len(chosen), 1)
    rows: list[dict] = []
    if context.masks_only:
        shutil.rmtree(work, ignore_errors=True)
        return rows
    limit = o.verify_loss or o.gate_loss
    group_of = _group_lookup(context.root, _priors(context.root))
    fitters: dict[str | None, Fitter] = {}
    for e in episodes:
        if f"v{e}" not in chosen:
            continue
        began = time.perf_counter()
        found = segment.read(masks / f"v{e}.npz")[e]
        group = group_of(e)
        if group not in fitters:
            fitters[group] = Fitter.of(context.root, o, "cpu", e)
        loss, precision, recall = fitters[group].scored(e, found, candidates)
        best = int(loss.argmin())
        kept = float(loss[best]) <= limit
        rows.append(
            {
                "episode": e,
                "camera": o.camera,
                "frames": sorted(found),
                "loss": round(float(loss[best]), 4),
                "precision": round(float(precision[best]), 4),
                "recall": round(float(recall[best]), 4),
                "pose": candidates[best] if kept else None,
                "rejected": None if kept else candidates[best],
                "gate": f"setup {name}: candidate {best}, loss <= {limit}",
                "setup": f"{name}: member",
                "losses": [round(float(v), 4) for v in loss],
                "fit_s": round(time.perf_counter() - began, 2),
                "mask_s": round(mask_s, 2),
            }
        )
    shutil.rmtree(work, ignore_errors=True)
    return rows


def confirm(context: SetupContext, o: Options, rows: list[dict]) -> None:
    """The second gate (module doc, step 5): the rows whose pose is written are reconstructed
    with it and checked; a camera estimate above `check_px` at 512 px wide, or none, moves the
    pose to `rejected` (`check_px` and `gate` record why). The poses must be in the episodes
    table already (`write`)."""

    from r4r.checks.episode import CheckConfig, check_episode
    from r4r.checks.scene import scenes_from_shard
    from r4r.cli import Reconstruct
    from r4r.data.lerobot import frame_rate
    from r4r.reconstruction import shard_path

    kept = {r["episode"]: r for r in rows if r.get("pose") is not None}
    if not kept:
        return
    work = context.target / f".setup-episode-check-{o.camera}-{min(kept)}"
    began = time.perf_counter()
    estimates: dict[int, float] = {}
    try:
        Reconstruct(
            context.dataset, work, episodes=tuple(sorted(kept)), shard_size=len(kept),
            uncalibrated="nan",
        ).run()  # fmt: skip
        shard = shard_path(work / context.root.parent.parent.name / context.root.name, 0)
        fps = frame_rate(context.root)
        width = _width(context.root, o.camera)
        for scene in scenes_from_shard(shard, set(kept), context.dataset) if shard.exists() else ():
            try:
                found = check_episode(scene, context.root, fps, CheckConfig())
            except Exception as error:  # one bad episode must not stop the batch
                print(f"episode {scene.episode}: check failed: {type(error).__name__}: {error}")
                continue
            mine = [r for r in found if r["camera"] == o.camera and r["method"] == "camera"]
            value = mine[0]["estimate_px"] if mine else None
            if value is not None and np.isfinite(value):
                estimates[scene.episode] = float(value) * 512.0 / width
    finally:
        shutil.rmtree(work, ignore_errors=True)
    seconds = (time.perf_counter() - began) / len(kept)
    for e, row in kept.items():
        value = estimates.get(e)
        row["check_px"] = None if value is None else round(value, 2)
        row["check_s"] = round(seconds, 2)
        row["gate"] += f", check <= {o.check_px} px at 512"
        if value is None or value > o.check_px:
            row["rejected"], row["pose"] = row["pose"], None


def _width(root: Path, camera: str) -> float:
    """The camera's video width (px) from `meta/info.json`."""

    from r4r.checks.masks import video_widths

    return video_widths(root)[camera]


def uncovered(root: Path, camera: str, episodes: list[int]) -> list[int]:
    """`episodes` whose `camera` the route leaves uncalibrated: under the episode's priors
    (group, station, the camera's own station) and record, the camera is neither held,
    recorded nor solved from a start (`r4r.plan`'s camera state)."""

    from r4r.data.lerobot import _root, camera_names
    from r4r.plan import episode_unknowns
    from r4r.reconstruction import uncalibrated_cameras

    priors = _root(root).priors
    names, moving = camera_names(root)
    if camera not in names:
        return []
    group_of = _group_lookup(root, priors)
    keys = _episode_keys(root, episodes)
    keep: list[int] = []
    for e in episodes:
        station, own, poses = keys.get(e, (None, {}, set()))
        p = priors.for_episode(group_of(e), station, own)
        # As the reconstruction decides (`--uncalibrated nan`): the camera's own unknowns, and a
        # lone camera with only a start (nothing to solve it against) is NaN too
        lacking = uncalibrated_cameras(episode_unknowns(p, names, moving, poses, set()), names)
        if lacking is not None and camera in lacking:
            keep.append(e)
    return keep


def _episode_keys(
    root: Path, episodes: list[int]
) -> dict[int, tuple[str | None, dict[str, str], set[str]]]:
    """Per episode of the episodes table: its station, per-camera stations and the cameras
    with a recorded pose (as `r4r.plan._record_groups` reads them)."""

    import pyarrow.parquet as pq

    from r4r.data.priors import STATION_PREFIX, episode_table_path
    from r4r.plan import _not_null

    path = episode_table_path(root)
    if not path.exists():
        return {}
    table = pq.read_table(path)
    columns = set(table.column_names)
    number = table["episode"].to_pylist()
    camera = table["camera"].to_pylist() if "camera" in columns else [None] * len(number)
    station = table["station"].to_pylist() if "station" in columns else [None] * len(number)
    own = {
        c.removeprefix(STATION_PREFIX): table[c].to_pylist()
        for c in table.column_names
        if c.startswith(STATION_PREFIX)
    }
    posed = _not_null(table, ("x", "qw"))
    wanted = set(episodes)
    out: dict[int, tuple[str | None, dict[str, str], set[str]]] = {}
    for i, e in enumerate(number):
        if e not in wanted:
            continue
        s, mine, poses = out.setdefault(int(e), (None, {}, set()))
        if station[i] is not None and s is None:
            out[int(e)] = (str(station[i]), mine, poses)
        for name, values in own.items():
            if values[i] is not None:
                mine.setdefault(name, str(values[i]))
        if camera[i] is not None and posed[i]:
            poses.add(camera[i])
    return out


def _priors(root: Path) -> object:
    from r4r.data.lerobot import _root

    return _root(root).priors


def _group_lookup(root: Path, priors: object):  # noqa: ANN202
    """Episode -> its priors group (None without groups)."""

    if not getattr(priors, "groups", None):
        return lambda e: None
    from r4r.data.lerobot import _groups

    numbers, names = _groups(root)
    table = dict(zip(numbers.tolist(), names, strict=True))
    return table.get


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
    began = time.perf_counter()
    segment_masks(context, o, chosen, masks, work)
    mask_s = (time.perf_counter() - began) / max(len(chosen), 1)
    rows = []
    if context.masks_only:
        shutil.rmtree(work, ignore_errors=True)
        return rows
    # One fitter per priors group (a dataset mixing robots: each group its own description)
    group_of = _group_lookup(context.root, _priors(context.root))
    fitters: dict[str | None, Fitter] = {}
    for e in episodes:
        if e in errors or f"e{e}" not in chosen:
            continue  # untried: a later run tries it again
        began = time.perf_counter()
        from r4r.rago import segment

        frames_masks = segment.read(masks / f"e{e}.npz")[e]
        group = group_of(e)
        if group not in fitters:
            fitters[group] = Fitter.of(context.root, o, context.device, e)
        fit = fitters[group].fit(e, frames_masks)
        kept = fit["loss"] <= o.gate_loss
        gate = f"loss <= {o.gate_loss}"
        if o.mates_px > 0:
            near = session_match(fitters[group], e, sorted(frames_masks), fit["pose"])
            fit["mate_px"] = None if near is None else round(near[0], 2)
            kept = kept and near is not None and near[0] <= o.mates_px
            gate += f", a session record within {o.mates_px} px (written)"
            if kept:
                fit["pose"] = near[1]  # type: ignore[index]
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
                "gate": gate,
                **({"mate_px": fit["mate_px"]} if "mate_px" in fit else {}),
                "fit_s": round(time.perf_counter() - began, 2),
                "mask_s": round(mask_s, 2),
            }
        )
    shutil.rmtree(work, ignore_errors=True)
    return rows


class Fitter:
    """The robot's surface samples, the camera's lens and the seeds, built once per run."""

    def __init__(self, root: Path, o: Options, device: str, first_episode: int = 0) -> None:
        import torch

        from r4r.data.lerobot import load_episode
        from r4r.data.priors import PRIORS, pixel_scales
        from r4r.rago.robot import compile_model, load_robot
        from r4r.viz.overlay import surfaces

        first = load_episode(root, first_episode, decode=())  # its group's robot and camera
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
        if o.seeds == "stations":
            self.seeds = calibrated_poses(root, o.camera, o.seed_cap)
        else:
            self.seeds = [
                (np.array(r, float), np.array(t, float))
                for r, t in json.loads((PRIORS / o.seeds).read_text())
            ]
        if not self.seeds:
            raise ValueError(f"episode_silhouette: no seed for {o.camera}")
        self.mates = session_poses(root, o.camera, o.mates) if o.mates else None

    @classmethod
    def of(cls, root: Path, o: Options, device: str, first_episode: int = 0) -> Fitter:
        return cls(root, o, device, first_episode)

    def world(self, episode: int, frames: list[int]) -> torch.Tensor:
        """`[F, P, 3]` surface points in the base frame, posed by the episode's state with its
        own kinematic corrections (joint offsets, time offset), as the reconstruction poses it."""

        import torch

        from r4r.data.lerobot import load_episode
        from r4r.rago.kinematics import corrected_qpos, forward_kinematics
        from r4r.rago.robot import qpos_from_state

        loaded = load_episode(self.root, episode, decode=())
        qpos = qpos_from_state(self.robot, loaded.state.to(torch.float64), self.joints)
        fitted = loaded.priors.kinematics  # the episode's joint and time offsets (lane02)
        if fitted is not None:
            qpos = corrected_qpos(
                self.robot, qpos, fitted.offsets, fitted.time_offset, fitted.joint_time_offsets
            )
        x = forward_kinematics(self.robot, qpos[frames])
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
        seeds = self.seeds
        if self.o.wide:  # a wide search first: candidates far around the seeds, screened
            metres, degrees, count = self.o.wide
            seeds = seeds + jittered(seeds, int(count), rng, float(metres), float(degrees))
        mates = getattr(self, "mates", None)
        mine = mates(episode) if mates is not None else []
        if self.o.screen and len(seeds) > self.o.screen:
            room = max(self.o.screen - len(mine), 1)
            seeds = mine + self.screened(points, distance, pixels, seeds, room)
        else:
            seeds = mine + seeds
        starts = jittered(seeds, self.o.starts, rng)
        rot0 = torch.tensor(np.array([s[0] for s in starts]), device=self.device)
        t = torch.tensor(np.array([s[1] for s in starts]), device=self.device)
        t.requires_grad_(True)
        w = torch.zeros(len(starts), 3, dtype=torch.float64, device=self.device, requires_grad=True)
        opt = torch.optim.Adam([t, w], lr=0.01)
        which = None
        for i in range(self.o.steps):
            cap = CAP * (3 if i < self.o.steps // 3 else 1)
            if i % max(self.o.refresh, 1) == 0:
                which = None
            loss, _, _, which = self.terms(
                points, distance, pixels, rot0 @ rotation(w), t, cap, which
            )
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

    def drawn_px(self, episode: int, frames: list[int], a: list[float], b: list[float]) -> float:
        """Median distance (px at 512 wide) between the robot drawn on the episode's `frames`
        by camera poses `a` and `b` (`[x, y, z, qw, qx, qy, qz]`), over the points in front of
        both and inside the image; NaN when none is."""

        import torch

        points = self.world(episode, frames)
        drawn = []
        for pose in (a, b):
            r, t = seed_of(pose)
            local = torch.einsum(
                "ji,fpj->fpi", torch.tensor(r, dtype=points.dtype), points - torch.tensor(t)
            )
            drawn.append(self.project(local))
        (ua, fa), (ub, fb) = drawn
        h, w = self.size
        inside = fa & fb & (ua[..., 0] >= 0) & (ua[..., 0] < w) & (ua[..., 1] >= 0)
        inside &= ua[..., 1] < h
        if not inside.any():
            return float("nan")
        return float((ua - ub).norm(dim=-1)[inside].median()) * 512.0 / w

    def scored(
        self, episode: int, masks: dict[int, np.ndarray], poses: list[list[float]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per pose: the loss, precision and recall on the episode's masks, no fit."""

        import torch

        frames = sorted(masks)
        points = self.world(episode, frames).to(self.device)
        distance, pixels = mask_terms(masks, frames, self.size, self.o.samples, self.reduce)
        rot = torch.tensor(np.array([seed_of(p)[0] for p in poses]), device=self.device)
        t = torch.tensor(np.array([seed_of(p)[1] for p in poses]), device=self.device)
        with torch.no_grad():
            return self.loss(
                points, distance.to(self.device), pixels.to(self.device), rot, t, CAP
            )

    def screened(
        self,
        points: torch.Tensor,
        distance: torch.Tensor,
        pixels: torch.Tensor,
        seeds: list[tuple[np.ndarray, np.ndarray]],
        count: int,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """The `count` seeds of lowest loss as they are (no fit), in chunks of 64; with
        `screen_frames`, a first ranking on that many of the frames keeps `8 x count`."""

        import torch

        few = self.o.screen_frames
        if few and few < len(points) and len(seeds) > 8 * count:
            pick = np.unique(np.linspace(0, len(points) - 1, few).round().astype(int)).tolist()
            o = self.o
            self.o = replace(o, screen_frames=0)
            try:
                seeds = self.screened(
                    points[pick], distance[pick], pixels[pick], seeds, 8 * count
                )
            finally:
                self.o = o
        losses = []
        with torch.no_grad():
            for i in range(0, len(seeds), 64):
                part = seeds[i : i + 64]
                r = torch.tensor(np.array([s[0] for s in part]), device=self.device)
                t = torch.tensor(np.array([s[1] for s in part]), device=self.device)
                losses.append(self.loss(points, distance, pixels, r, t, CAP * 3)[0].cpu())
        order = torch.argsort(torch.cat(losses))[:count].tolist()
        return [seeds[i] for i in order]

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

        return self.terms(points, distance, pixels, rot, t, cap)[:3]

    def terms(
        self,
        points: torch.Tensor,
        distance: torch.Tensor,
        pixels: torch.Tensor,
        rot: torch.Tensor,
        t: torch.Tensor,
        cap: float,
        which: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`loss`'s terms and, per mask pixel, the index of its nearest drawn point (`which`:
        given, it is used instead of searched)."""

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
        mask = pixels[None].expand(b, -1, -1, -1).nan_to_num(-1e4)
        # The nearest drawn point of each mask pixel, found without gradients in float32 (the
        # minimum's gradient is its argument's): a third of the fit's time before
        if which is None:
            with torch.no_grad():
                which = torch.cdist(mask.float(), drawn.detach().float()).argmin(-1)
        nearest = torch.gather(drawn, 2, which[..., None].expand(-1, -1, -1, 2))
        near = (mask - nearest).norm(dim=-1)
        known = ~pixels[None, ..., 0].isnan()
        recall = (near.clamp(max=cap) * known).sum((1, 2)) / known.sum((1, 2)).clamp(min=1)
        return precision + recall, precision, recall, which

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


def calibrated_poses(root: Path, camera: str, cap: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """`[(R, t)]` camera-to-base (OpenCV axes) of every calibrated pose of a static `camera` in
    the priors: the dataset's (when not only a start), each station block's with a position and
    orientation, then the episodes table's records; duplicates (1 mm, 0.1°) dropped, at most
    `cap` (the table's spread evenly when more)."""

    from r4r.data.lerobot import _root

    priors = _root(root).priors
    found: list[np.ndarray] = []
    blocks = [priors.cameras.get(camera)]
    blocks += [
        priors.for_station(name).cameras.get(camera) for name in sorted(priors.stations or {})
    ]
    for prior in blocks:
        if prior is None or prior.position is None or prior.orientation is None:
            continue
        if math.isinf(prior.position_range) or prior.orientation_range_deg >= 180:
            continue  # only a start
        found.append(np.r_[prior.position, prior.orientation])
    recorded = _table_poses(root, camera)
    room = max(cap - len(found), 0)
    if len(recorded) > room:
        recorded = recorded[np.linspace(0, len(recorded) - 1, room).round().astype(int)]
    found += list(recorded)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    seen: set[tuple[int, ...]] = set()
    for p in found[:cap]:
        q = np.asarray(p[3:], float) / np.linalg.norm(p[3:])
        q = q if q[0] >= 0 else -q
        key = tuple(np.r_[np.round(np.asarray(p[:3]) * 1000), np.round(q * 1000)].astype(int))
        if key in seen:
            continue
        seen.add(key)
        out.append((_matrix(q), np.asarray(p[:3], float)))
    return out


def _table_poses(root: Path, camera: str) -> np.ndarray:
    """`[n, 7]` (x, y, z, qw, qx, qy, qz) of the episodes table's finite poses of `camera`."""

    import pyarrow.parquet as pq

    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    if not path.exists():
        return np.zeros((0, 7))
    table = pq.read_table(path)
    if not set(POSE) <= set(table.column_names) or "camera" not in table.column_names:
        return np.zeros((0, 7))
    mine = np.array([c == camera for c in table["camera"].to_pylist()])
    values = np.stack([table[k].to_numpy(zero_copy_only=False) for k in POSE], 1).astype(float)
    values = values[mine]
    return values[np.isfinite(values).all(1)]


def _matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a unit quaternion (w, x, y, z)."""

    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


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
    seeds: list[tuple[np.ndarray, np.ndarray]],
    count: int,
    rng: np.random.Generator,
    metres: float = 0.05,
    degrees: float = 5.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """`count` starts cycling over `seeds`, each turned ~`degrees` and moved ~`metres` at
    random (normal, per axis)."""

    out = []
    for i in range(count):
        r, t = seeds[i % len(seeds)]
        v = rng.normal(size=3) * math.radians(degrees)
        th = float(np.linalg.norm(v))
        k = v / max(th, 1e-12)
        skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        turn = np.eye(3) + math.sin(th) * skew + (1 - math.cos(th)) * skew @ skew
        out.append((r @ turn, t + rng.normal(size=3) * metres))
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
    if any("check_px" in r for r in rows) or CHECK + camera in table.column_names:
        column(CHECK + camera, lambda r: r.get("check_px"))
    for i, key in enumerate(POSE):
        column(key, lambda r, i=i: None if r["pose"] is None else r["pose"][i])
    table = table.sort_by([("episode", "ascending"), ("camera", "ascending")])
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)


def setup_keys(root: Path, kind: str) -> dict[int, tuple[str, str]]:
    """Episode -> (setup key, recording-order key) from the delivered episode metadata, for
    `per_setup`: `task_date` = the task cohort and recording date of RoboMIND 2.0's
    `source/episode_id` (`.../<task>/success_episodes/<MMDD>_<HHMMSS>/...`), ordered by its
    date and time. Episodes the metadata does not key are left out."""

    import re

    import pyarrow.parquet as pq

    if kind != "task_date":
        raise ValueError(f"episode_silhouette: unknown setup key {kind!r}")
    stamp = re.compile(r"/(\d{4})_(\d{6})/")
    out: dict[int, tuple[str, str]] = {}
    for path in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        cols = ["episode_index", "source/episode_id", "source/task_cohort"]
        t = pq.read_table(path, columns=cols)
        for e, ident, task in zip(*(t[c].to_pylist() for c in cols), strict=True):
            found = stamp.search(ident or "")
            if found and task:
                out[int(e)] = (f"{task}|{found[1]}", f"{found[1]}_{found[2]}")
    return out


def seed_of(pose: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """`(R, t)` of a `[x, y, z, qw, qx, qy, qz]` pose."""

    q = np.asarray(pose[3:], float)
    return _matrix(q / np.linalg.norm(q)), np.asarray(pose[:3], float)


def session_match(
    fitter: Fitter, episode: int, frames: list[int], pose: list[float]
) -> tuple[float, list[float]] | None:
    """The session record nearest a fitted `pose` (`Fitter.drawn_px`) and its distance; None
    without a session record."""

    mates = getattr(fitter, "mates", None)
    found = mates(episode) if mates is not None else []
    best = None
    for r, t in found:
        record = pose_of(r, t)
        px = fitter.drawn_px(episode, frames, pose, record)
        if np.isfinite(px) and (best is None or px < best[0]):
            best = (px, record)
    return best


def session_poses(root: Path, camera: str, mates: str):  # noqa: ANN201
    """Episode -> `[(R, t)]`: the distinct records of `camera` (at most 8, the most shared
    first) in the other episodes whose record of the `mates` camera equals the episode's (to
    0.1 mm and 1e-4 of the quaternion); empty when the episode has no `mates` record."""

    import pyarrow.parquet as pq

    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    if not path.exists():
        return lambda episode: []
    t = pq.read_table(path, columns=["episode", "camera", *POSE]).to_pandas()
    t = t[t[list(POSE)].notna().all(axis=1)]
    key = t[list(POSE)].round(4).astype(str).agg("|".join, axis=1)
    other = dict(zip(t.episode[t.camera == mates], key[t.camera == mates], strict=True))
    own = t[t.camera == camera]
    own_key = dict(zip(own.episode, key[t.camera == camera], strict=True))
    poses = {int(e): row for e, row in zip(own.episode, own[list(POSE)].to_numpy(), strict=True)}
    sessions: dict[str, list[int]] = {}
    for e, k in other.items():
        sessions.setdefault(k, []).append(int(e))

    def lookup(episode: int) -> list[tuple[np.ndarray, np.ndarray]]:
        k = other.get(episode)
        if k is None:
            return []
        counts: dict[str, list[int]] = {}
        for m in sessions[k]:
            if m != episode and m in own_key:
                counts.setdefault(own_key[m], []).append(m)
        best = sorted(counts.values(), key=len, reverse=True)[:8]
        return [seed_of(list(poses[group[0]])) for group in best]

    return lookup
