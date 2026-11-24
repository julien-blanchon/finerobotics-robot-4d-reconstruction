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

Without a calibrated pose to seed from, `lookat` adds candidates aimed at the robot's moving end
(`lookat_seeds`: positions around it, the optical axis through the masks' mean pixel, the image
upright), screened with the others; `focal` holds a focal other than the priors'. With
`per_setup`, the unit is a setup (`station` of the episodes table): up to `tries` of its episodes
are fitted alone until two agree within `agree_px` (the robot drawn by both, px at 512), one fit
on both is gated by the loss and the check, and the pose (with the focal as `fx, fy, cx, cy`) is
written to every episode of the setup (`run_setups`, `judge_setup`). Tried on OpenNeo ur5e and
flexiv (2026-11-19, `priors/onboarding/ur__ur5e.md`): too few setups kept and false accepts the
gates miss in gripper-only close-ups; not in `priors/production.json`.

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
    import pyarrow as pa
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
    # A route waiting for validation: the stage does nothing (the camera stays as the route
    # leaves it, NaN where uncovered), e.g. a route still short of its fresh clicks
    held: bool = False
    # (metres, degrees, count): `count` candidates jittered that far around the seeds, added to
    # them before `screen` (a setup unlike every calibrated one: a camera much nearer the arm)
    wide: tuple[float, float, int] = ()  # type: ignore[assignment]
    # Speed (docs/production.md, 'Why some cameras are uncalibrated', cost): the nearest drawn
    # point of each mask pixel found again every `refresh` Adam steps (kept in between, as ICP
    # does); with `screen`, every seed first ranked on `screen_frames` of the frames and only
    # the best `8 x screen` ranked on all (0: all seeds on all frames)
    refresh: int = 1
    screen_frames: int = 0
    # Seeds from the episode's session: this camera's records in the episodes whose record of
    # the `mates` camera is the same as this episode's (DROID: a session's calibration is shared
    # by its episodes), always fitted, before the screened ones
    mates: str = ""
    # >0 (with `mates`): a fit is kept only when it lands within `mates_px` (px at 512, the
    # robot drawn on the episode's frames) of one of its session's records, and that record is
    # written instead of the fit (DROID: the per-episode fit alone passes its gates 16 % of the
    # time more than 30 px off; docs/production.md)
    mates_px: float = 0.0
    # Another root with the same videos (robointer-droid: DROID's), whose episodes table this
    # stage already filled, and the episode map (a parquet relative to priors/: columns
    # <this root's name> and <the other's>, e.g. `robointer`, `droid`): a mapped episode takes
    # the other's outcome (pose or refusal) instead of being fitted; a mapped episode the other
    # has not tried yet is left for a later run; an unmapped one is fitted
    copy_from: str = ""
    copy_map: str = ""
    # Keyed setups (module doc, 'Keyed setups', `run_keyed`): the episodes' setup key from the
    # delivered metadata (`setup_keys`), the probes fitted alone per setup, the probes'
    # agreement (`agree_px`) that makes their poses the setup's candidates, the frames masked
    # per other episode and the loss under which it takes its best candidate; `fallback`: a
    # member no candidate fits is fitted alone
    setup_key: str = ""
    probes: int = 3
    verify_frames: int = 3
    verify_loss: float = 0.0  # 0: `gate_loss`
    fallback: bool = False
    # >0 (metres): a keyed setup is placed only when at least two probes are kept, every kept
    # probe is a candidate (agrees with another) and their camera positions lie within this
    # distance of their median; otherwise its probes are refused again and its members are
    # left NaN (dual-franka: a setup whose probes split into two poses, or spread loosely, gave
    # its members 38-80 px; docs/production.md, 'Why some cameras are uncalibrated', camopt)
    probe_spread: float = 0.0
    # (count, nearest m, farthest m): `count` look-at candidates around the robot's moving end
    # (`lookat_seeds`), added to the seeds before `screen`; with `seeds` empty, the only ones
    lookat: tuple[int, float, float] = ()  # type: ignore[assignment]
    focal: float = 0.0  # >0: the focal held (px at the video size) instead of the priors'
    # (metres, degrees): every start's position kept within `metres` of the first seed's and
    # its turn within `degrees` of the start (projected after each Adam step): a record that is
    # close but not exact (VITRA's head camera), where a free fit trades depth for scale
    bound: tuple[float, float] = ()  # type: ignore[assignment]
    # Per setup (`station` of the episodes table) instead of per episode: two of up to `tries`
    # episodes of the setup fitted alone must agree within `agree_px` (px at 512), then one fit
    # on both; the pose is written to every episode of the setup (`run_setups`)
    per_setup: bool = False
    agree_px: float = 8.0
    tries: int = 3  # `per_setup`: episodes of a setup fitted at most, until two agree
    # Mask reduction and loss cap (px at 1 / scale); OpenNeo's gripper close-ups use 2 and 8
    scale: int = SCALE
    cap: float = CAP
    # Half of the recall pixels drawn from the mask's moving part (pixels not in the mask in
    # `static_share` of the episode's masked frames): a second robot, a fixture or the base that
    # never moves cannot then pull the moving gripper onto itself (`mask_terms`)
    moving_recall: bool = False
    static_share: float = 0.7
    # `per_setup` with `joint`: the camera is fitted on the pooled frames of all `tries` picks
    # (no pairwise agreement), then each pick is held out in turn: the camera fitted on the
    # others must draw the robot within `loo_px` (px at 512) of the joint one on the held-out
    # frames (`judge_joint`); the loss gate applies to the joint fit
    joint: bool = False
    loo_px: float = 0.0
    # `per_setup`: only these setups (a validation sample; empty: every setup)
    only: tuple[str, ...] = ()
    # A camera on a moving link (a mobile base's mast, `mount: moving` in the priors): with
    # `on_link`, the surface points are expressed in the camera's link frame before the fit,
    # so the fitted pose is the camera's mount on its link (what the episodes table holds for a
    # moving camera) and not a pose in the base frame. `still`: state columns (e.g. the base's
    # recorded velocities) that must all be within `still_max` on the masked frames (frames
    # where the base stands still; all frames when none does)
    on_link: bool = False
    still: tuple[int, ...] = ()
    still_max: float = 0.02
    note: str = ""  # documentation only

    @classmethod
    def parse(cls, raw: dict[str, object]) -> Options:
        values = dict(raw)
        if "still" in values:
            values["still"] = tuple(int(v) for v in values["still"])  # type: ignore[union-attr]
        for key in ("wide", "lookat", "only", "bound"):
            if key in values:
                values[key] = tuple(values[key])  # type: ignore[arg-type]
        if "moving" in values:
            values["moving"] = tuple(int(v) for v in values["moving"])  # type: ignore[union-attr]
        return cls(**values)  # type: ignore[arg-type]


def produce_stage(context: SetupContext, options: dict[str, object]) -> None:
    """`r4r produce`'s entry (`SETUP_STAGES["episode_silhouette"]`): this worker's episodes with
    no `sil_loss.<camera>` yet, in batches (mask, fit, write)."""

    o = Options.parse(options)
    if o.held:
        print(f"setup episode_silhouette {o.camera}: held (`held` in the stage options)")
        return
    todo = untried(context.root, o.camera, context.episodes)
    if o.uncovered:
        todo = uncovered(context.root, o.camera, todo)
    if o.per_setup:
        run_setups(context, o, todo)
        return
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
            gate = f"copied from {o.copy_from} episode {to_other[e]}"
            rows.append({"episode": e, "camera": o.camera, **found, "rejected": None, "gate": gate})
    if rows:
        from r4r.produce import _locked

        with _locked(context.target / f".setup-episode-silhouette-{o.camera}.lock"):
            write(context.root, o.camera, rows)
            with log_path(context, o.camera).open("a") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
    print(
        f"episode_silhouette {o.camera}: {len(rows)} copied from {o.copy_from}, "
        f"{len(todo) - len(rows) - len(loose)} left for a later run, {len(loose)} unmapped"
    )
    return loose


def log_path(context: SetupContext, camera: str) -> Path:
    """The stage's log of every tried episode, one per HF job attempt (`r4r.produce.stage_log`:
    the jobs of a run share one output folder, and a retry must not overwrite a log)."""

    from r4r.produce import stage_log

    return stage_log(context.target, f"setup-episode-silhouette-{camera}")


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
    names = [name for name in sorted(members) if wanted & set(members[name])]
    # A setup's probes are fitted by one worker of the job (the others take its outcome from
    # the episodes table): a setup another worker is fitting is put off until the end
    path = context.target / f".setup-episode-silhouette-{o.camera}-setups.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        later = []
        for name in names:
            if setup_lock(handle, name, wait=False):
                keyed_setup(context, o, name, members[name], wanted, handle)
            else:
                later.append(name)
        for name in later:
            setup_lock(handle, name, wait=True)
            keyed_setup(context, o, name, members[name], wanted, handle)
    return loose


def setup_lock(handle: object, name: str, wait: bool) -> bool:
    """Lock setup `name`'s byte of the stage's setups lock file (`handle`, open), waiting or
    not; whether it is held."""

    import fcntl
    import zlib

    flags = fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB)
    try:
        fcntl.lockf(handle, flags, 1, zlib.crc32(name.encode()))  # type: ignore[arg-type]
    except BlockingIOError:
        return False
    return True


def keyed_setup(
    context: SetupContext, o: Options, name: str, everyone: list[int], wanted: set[int],
    handle: object,
) -> None:  # fmt: skip
    """One keyed setup (`run_keyed`), its lock held (`setup_lock`): its probes fitted when no
    worker has yet, the probe gates, the lock released, then this worker's members."""

    import fcntl
    import zlib

    try:
        tried = tried_poses(context.root, o.camera)  # as another worker may have left it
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
        candidates = tight_setup(context, o, name, kept, candidates)
    finally:
        fcntl.lockf(handle, fcntl.LOCK_UN, 1, zlib.crc32(name.encode()))  # type: ignore[arg-type]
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


def probes_spread(kept: dict[int, list[float]]) -> float:
    """The farthest kept probe's camera position from the probes' median (m); infinite when
    fewer than two are kept."""

    if len(kept) < 2:
        return math.inf
    positions = np.array([pose[:3] for pose in kept.values()], dtype=float)
    return float(np.linalg.norm(positions - np.median(positions, axis=0), axis=1).max())


def tight_setup(
    context: SetupContext, o: Options, name: str, kept: dict[int, list[float]],
    candidates: list[list[float]],
) -> list[list[float]]:  # fmt: skip
    """`probe_spread`: the setup's candidates when its kept probes are tight (`Options`), else
    none, and the kept probes refused again (their pose moved to `rejected` in the log); the
    candidates as they are without it."""

    if o.probe_spread <= 0:
        return candidates
    agreed = {tuple(c) for c in candidates}
    distance = probes_spread(kept)
    if distance <= o.probe_spread and all(tuple(p) in agreed for p in kept.values()):
        return candidates
    if kept:

        from r4r.data.priors import episode_table_path

        t = read_episodes(episode_table_path(context.root)).to_pandas()
        t = t[(t.camera == o.camera) & t.episode.isin(list(kept))].set_index("episode")
        gate = (
            f"setup {name}: probes spread {distance:.3f} m (<= {o.probe_spread}) "
            f"or not all agreeing: refused"
        )
        rows = [
            {
                "episode": e,
                "camera": o.camera,
                "loss": float(t.loc[e, LOSS + o.camera]),
                "check_px": _finite(t.loc[e, CHECK + o.camera]) if CHECK + o.camera in t else None,
                "pose": None,
                "rejected": pose,
                "gate": gate,
                "setup": f"{name}: probe",
            }
            for e, pose in kept.items()
        ]
        save(context, o, rows)
    print(f"episode_silhouette setup {name}: probes spread {distance:.3f} m, setup refused")
    return []


def _finite(value: object) -> float | None:
    return float(value) if value is not None and np.isfinite(value) else None  # type: ignore[arg-type]


def save(context: SetupContext, o: Options, rows: list[dict]) -> None:
    """`rows` into the episodes table and the stage's log as they are (no gate run)."""

    from r4r.produce import _locked

    with _locked(context.target / f".setup-episode-silhouette-{o.camera}.lock"):
        write(context.root, o.camera, rows)
        with log_path(context, o.camera).open("a") as log:
            for row in rows:
                log.write(json.dumps(row) + "\n")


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
            frames = pick_frames(state, o.frames, o.moving, o.moving_deg, still=o.still, still_max=o.still_max)
            if e in probes and frames:
                chosen[f"e{e}"] = {str(e): frames}
            elif frames:
                chosen[f"v{e}"] = {str(e): spread(frames, o.verify_frames)}
    work = context.target / f".setup-episode-silhouette-{o.camera}-masks"
    masks = work / "masks" if context.masks is None else context.masks / o.camera
    masks.mkdir(parents=True, exist_ok=True)
    release_gpu()  # this worker's fit cache, while SAM 3 loads beside it
    segment_masks(context, o, chosen, masks, work)
    print(f"episode_silhouette {o.camera}: {len(chosen)} episodes masked for the setups")
    shutil.rmtree(work, ignore_errors=True)


def nearest_index(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """`torch.cdist(a, b).argmin(-1)`, the same indices faster: the squared distances of cdist's
    matrix-product path (`_euclidean_dist`: [-2a, |a|², 1] · [b, 1, |b|²]ᵀ, clamped at 0)
    without its square root (13 % of a CPU fit), and `min(-1).indices` (first minimum, as
    `argmin`) for `argmin` (6x faster on CPU; the argmin was 37 % of a fit)."""

    import torch

    a_norm = a.pow(2).sum(-1, keepdim=True)
    b_norm = b.pow(2).sum(-1, keepdim=True)
    left = torch.cat([a.mul(-2), a_norm, torch.ones_like(a_norm)], -1)
    right = torch.cat([b, torch.ones_like(b_norm), b_norm], -1)
    return left.matmul(right.mT).clamp_min_(0).min(-1).indices


def release_gpu() -> None:
    """Free this process's cached CUDA memory (the fits' tensors) before a SAM 3 process starts
    on the same GPU: two workers' fit caches (~4.2 GB each) beside two SAM 3 processes (~7 GB)
    filled an A10G's 22 GB and `r4r segment` failed (out of memory) on its batch."""

    import sys

    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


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


def read_episodes(path: Path) -> pa.Table:
    """The episodes table at `path`, read again after a short wait when the read fails: other
    workers of the run replace it while this one reads (an unlocked read failed with `Couldn't
    deserialize thrift`, dual-franka local run, 2026-11-20)."""

    import pyarrow.parquet as pq

    for attempt in range(5):
        try:
            return pq.read_table(path)
        except OSError:
            if attempt == 4:
                raise
            time.sleep(0.5 * (attempt + 1))
    raise AssertionError  # unreachable


def tried_poses(root: Path, camera: str) -> dict[int, list[float] | None]:
    """Episodes this stage tried for `camera` (a `sil_loss.<camera>`): their written pose, or
    None where it was refused."""

    import pyarrow.parquet as pq

    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    if not path.exists() or LOSS + camera not in pq.read_schema(path).names:
        return {}
    t = read_episodes(path)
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


def agreeing(context: SetupContext, o: Options, kept: dict[int, list[float]]) -> list[list[float]]:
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
                       o.moving, o.moving_deg, still=o.still, still_max=o.still_max)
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
        frames = spread(pick_frames(state, o.frames, o.moving, o.moving_deg, still=o.still, still_max=o.still_max), o.verify_frames)
        if frames:
            chosen[f"v{e}"] = {str(e): frames}
    began = time.perf_counter()
    release_gpu()  # this worker's fit cache, while SAM 3 loads beside it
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


def setup_picks(
    root: Path, episodes: list[int], lengths: dict[int, int], count: int = 2
) -> dict[str, tuple[list[int], list[int]]]:
    """Per setup (`station` of the episodes table) among `episodes`: its episodes there and up
    to `count` to fit, one drawn from each of `count` consecutive parts of the setup in episode
    order (seeded by the setup's name), each at least 90 frames long. Setups with fewer than
    two such episodes are left out."""

    import zlib

    station = {e: s for e, (s, _, _) in _episode_keys(root, episodes).items() if s is not None}
    by: dict[str, list[int]] = {}
    for e in episodes:
        if e in station:
            by.setdefault(station[e], []).append(e)
    out = {}
    for name, members in sorted(by.items()):
        members = sorted(members)
        long = [e for e in members if lengths.get(e, 0) >= 90]
        if len(long) < 2:
            continue
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        parts = np.array_split(np.array(long), min(count, len(long)))
        out[name] = (members, [int(part[rng.integers(len(part))]) for part in parts])
    return out


def episode_lengths(root: Path) -> dict[int, int]:
    """Episode -> its frame count (`meta/episodes`)."""

    import pyarrow.parquet as pq

    out: dict[int, int] = {}
    for f in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        t = pq.read_table(f, columns=["episode_index", "length"])
        out |= dict(zip(t["episode_index"].to_pylist(), t["length"].to_pylist(), strict=True))
    return out


def run_setups(context: SetupContext, o: Options, todo: list[int]) -> None:
    """`per_setup`: the setups of the untried episodes `todo` (`setup_picks`, `tries` each),
    `batch` setups at a time: masks of every pick, then per setup the picks fitted one by one
    until two agree (`judge_setup`), the check gate on both, and every episode of the setup
    written (`write`): the pose where every gate passed, else `sil_loss` only (tried, NaN).
    One log row per setup."""

    picks = setup_picks(context.root, todo, episode_lengths(context.root), o.tries)
    if o.only:
        picks = {s: v for s, v in picks.items() if s in set(o.only)}
    names = sorted(picks, key=lambda s: (-len(picks[s][0]), s))[: o.limit or None]
    print(f"setup episode_silhouette {o.camera}: {len(names)} setups to fit (per setup)")
    fitters: dict[str | None, Fitter] = {}
    for start in range(0, len(names), o.batch):
        chunk = names[start : start + o.batch]
        found, mask_s = mask_batch(context, o, [e for s in chunk for e in picks[s][1]])
        if context.masks_only:
            continue
        logs = []
        for name in chunk:
            members, chosen = picks[name]
            parts = [(e, found[e]) for e in chosen if e in found]
            if len(parts) < len(chosen):
                logs.append({"setup": name, "camera": o.camera, "untried": True})
                continue  # a decode or mask failure: a later run tries again
            began = time.perf_counter()
            judge = judge_joint if o.joint else judge_setup
            log = judge(context, o, name, parts, fitter_for(context, o, fitters, chosen[0]))
            log |= {"fit_s": round(time.perf_counter() - began, 2), "mask_s": round(mask_s, 2)}
            logs.append(log)
            out = [
                {"episode": e, "camera": o.camera, "loss": log["loss"], "pose": log["pose"],
                 "check_px": log.get("check_px"), "intrinsics": log["intrinsics"]}
                for e in members
            ]  # fmt: skip
            with _lock(context, o):
                write(context.root, o.camera, out)
        with _lock(context, o), log_path(context, o.camera).open("a") as fh:
            for log in logs:
                fh.write(json.dumps(log) + "\n")
        kept = sum(log.get("pose") is not None for log in logs)
        print(f"episode_silhouette setups {start + len(chunk)}/{len(names)}: {kept} kept")


def judge_setup(
    context: SetupContext,
    o: Options,
    name: str,
    parts: list[tuple[int, dict[int, np.ndarray]]],
    fitter: Fitter,
) -> dict:
    """One setup's gates from its picks' masks: each pick fitted alone in turn (look-at and
    calibrated seeds) until two whose losses pass agree within `agree_px` (the robot drawn by
    both, px at 512); one fit on that pair's frames from both poses, its loss gated; then the
    check gate on both episodes (`check_px`). `loss` is the joint fit's (or the best single
    one's when no pair agrees); `pose` is None unless every gate passed."""

    h, w = fitter.size
    k = [fitter.focal, fitter.focal, (w - 1) / 2, (h - 1) / 2]
    log: dict = {"setup": name, "camera": o.camera, "episodes": [e for e, _ in parts]}
    log |= {"intrinsics": k, "pose": None, "fits": []}
    fits: list[tuple[int, dict]] = []
    pair = None
    for e, masks in parts:
        fit = fitter.fit(e, masks)
        log["fits"].append({"episode": e, "loss": round(fit["loss"], 4), "pose": fit["pose"]})
        for e2, other in fits:
            if max(fit["loss"], other["loss"]) > o.gate_loss:
                continue
            points = fitter.terms([(e, masks), (e2, dict(parts)[e2])])[0]
            gap = fitter.agreement(points, fit["pose"], other["pose"])
            log["fits"][-1].setdefault("agree_px", {})[str(e2)] = round(gap, 2)
            if gap <= o.agree_px and (pair is None or gap < pair[2]):
                pair = (e2, e, gap)
        fits.append((e, fit))
        if pair is not None:
            break
    log["gate"] = f"loss <= {o.gate_loss}, two picks agree <= {o.agree_px} px"
    if pair is None:
        log["loss"] = round(min(f["loss"] for _, f in fits), 4)
        return log
    a, b, gap = pair
    log |= {"pair": [a, b], "agree_px": round(gap, 2)}
    poses = dict(fits)
    seeds = [
        (_matrix(np.asarray(poses[x]["pose"][3:], float)), np.asarray(poses[x]["pose"][:3], float))
        for x in (a, b)
    ]
    masks_of = dict(parts)
    joint = fitter.fit_parts(
        [(a, masks_of[a]), (b, masks_of[b])], seed=a, seeds=seeds, search=False
    )
    log |= {"loss": round(joint["loss"], 4), "candidate": joint["pose"]}
    passed = joint["loss"] <= o.gate_loss
    if passed and o.check_px > 0:
        rows = [
            {"episode": e, "camera": o.camera, "loss": joint["loss"], "pose": joint["pose"],
             "gate": "", "intrinsics": k}
            for e in (a, b)
        ]  # fmt: skip
        with _lock(context, o):
            write(context.root, o.camera, rows)
        confirm(context, o, rows)
        values = [r["check_px"] for r in rows]
        log["check_px"] = None if None in values else max(values)
        log["gate"] += f", check <= {o.check_px} px at 512 on both"
        passed = all(r["pose"] is not None for r in rows)
    if passed:
        log["pose"] = joint["pose"]
    return log


def judge_joint(
    context: SetupContext,
    o: Options,
    name: str,
    parts: list[tuple[int, dict[int, np.ndarray]]],
    fitter: Fitter,
) -> dict:
    """`joint`: one setup's camera from the pooled frames of all its picks (look-at and
    calibrated seeds); then each pick held out in turn: the camera fitted afresh on the other
    picks must draw the robot within `loo_px` (px at 512) of the joint camera on the held-out
    pick's frames, so a camera that only one episode's view supports, or that the episodes do
    not pin to one place, is refused; the joint loss at most `gate_loss`; then the check gate
    on every pick (`check_px`). `pose` is None unless every gate passed."""

    h, w = fitter.size
    k = [fitter.focal, fitter.focal, (w - 1) / 2, (h - 1) / 2]
    episodes = [e for e, _ in parts]
    log: dict = {"setup": name, "camera": o.camera, "episodes": episodes, "intrinsics": k}
    log |= {"pose": None, "gate": f"loss <= {o.gate_loss}, held-out picks <= {o.loo_px} px"}
    joint = fitter.fit_parts(parts, seed=episodes[0])
    log |= {"loss": round(joint["loss"], 4), "candidate": joint["pose"], "held_out": []}
    passed = joint["loss"] <= o.gate_loss and len(parts) >= 2
    for i, (e, masks) in enumerate(parts):
        if not passed:
            break
        rest = [p for j, p in enumerate(parts) if j != i]
        alone = fitter.fit_parts(rest, seed=e + 1)
        points = fitter.terms([(e, masks)])[0]
        gap = fitter.agreement(points, alone["pose"], joint["pose"])
        log["held_out"].append({"episode": e, "loss": round(alone["loss"], 4), "px": round(gap, 2)})
        passed = gap <= o.loo_px
    log["loo_px"] = max((x["px"] for x in log["held_out"]), default=None)
    if passed and o.check_px > 0:
        rows = [
            {"episode": e, "camera": o.camera, "loss": joint["loss"], "pose": joint["pose"],
             "gate": "", "intrinsics": k}
            for e in episodes
        ]  # fmt: skip
        with _lock(context, o):
            write(context.root, o.camera, rows)
        confirm(context, o, rows)
        values = [r["check_px"] for r in rows]
        log["check_px"] = None if None in values else max(values)
        log["gate"] += f", check <= {o.check_px} px at 512 on every pick"
        passed = all(r["pose"] is not None for r in rows)
    if passed:
        log["pose"] = joint["pose"]
    return log


def _lock(context: SetupContext, o: Options):  # noqa: ANN202
    from r4r.produce import _locked

    return _locked(context.target / f".setup-episode-silhouette-{o.camera}.lock")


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
    # A camera whose record the reconstruction holds as it is (`hold_record`) is drawn the same
    # with or without the other cameras: only it is reconstructed (no light solve) and checked
    prior = getattr(_priors(context.root), "cameras", {}).get(o.camera)
    alone = (o.camera,) if prior is not None and prior.hold_record else ()
    try:
        Reconstruct(
            context.dataset, work, episodes=tuple(sorted(kept)), shard_size=len(kept),
            uncalibrated="nan", cameras=alone,
        ).run()  # fmt: skip
        shard = shard_path(work / context.root.parent.parent.name / context.root.name, 0)
        fps = frame_rate(context.root)
        width = _width(context.root, o.camera)
        for scene in scenes_from_shard(shard, set(kept), context.dataset) if shard.exists() else ():
            # Each camera's rows are its own: only this one is checked (and decoded)
            scene = replace(scene, views={k: v for k, v in scene.views.items() if k == o.camera})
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


    from r4r.data.priors import STATION_PREFIX, episode_table_path
    from r4r.plan import _not_null

    path = episode_table_path(root)
    if not path.exists():
        return {}
    table = read_episodes(path)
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


    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    if not path.exists():
        return list(episodes)
    table = read_episodes(path)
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
    state: np.ndarray,
    count: int,
    moving: tuple[int, ...],
    degrees: float,
    margin: float = 0.05,
    still: tuple[int, ...] = (),
    still_max: float = 0.02,
) -> list[int]:
    """`count` frame indices spread in time over the frames whose `moving` columns leave the
    rest pose by more than `degrees` (all interior frames when none is given or none moves),
    never within `EDGE` frames of the ends; the first and last at the `margin` and
    1 - `margin` quantiles of those frames (0: the first and last of them)."""

    n = len(state)
    inner = np.arange(min(EDGE, n // 4) + 1, max(n - min(EDGE, n // 4) - 1, 2))
    inner = inner[(inner > 0) & (inner < n - 1)]
    if len(inner) == 0:
        return []
    if still:  # frames where the `still` columns (e.g. base velocities) are near zero
        calm = inner[np.abs(state[inner][:, list(still)]).max(1) <= still_max]
        inner = calm if len(calm) else inner
    pool = inner
    if moving:
        away = inner[np.abs(state[inner][:, list(moving)]).max(1) > degrees]
        pool = away if len(away) else inner
    targets = np.quantile(pool, np.linspace(margin, 1.0 - margin, count))
    return sorted({int(pool[np.argmin(np.abs(pool - x))]) for x in targets})


def mask_batch(
    context: SetupContext, o: Options, episodes: list[int]
) -> tuple[dict[int, dict[int, np.ndarray]], float]:
    """SAM 3 masks of `frames` frames of each of `episodes` (one `r4r segment` call): episode
    -> {frame: mask} for those masked (an unreadable episode is left out: a later run tries it
    again), and the masking seconds per episode."""

    from r4r.data.lerobot import load_episode
    from r4r.rago import segment

    work = context.target / f".setup-episode-silhouette-{o.camera}-{episodes[0]}"
    masks = work / "masks" if context.masks is None else context.masks / o.camera
    masks.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    chosen: dict[str, dict[str, list[int]]] = {}
    for e in episodes:
        try:
            state = load_episode(context.root, e, decode=()).state.numpy()
            frames = pick_frames(state, o.frames, o.moving, o.moving_deg, still=o.still, still_max=o.still_max)
        except (FileNotFoundError, OSError, RuntimeError) as error:
            print(f"episode {e}: {type(error).__name__}: {error}")
            continue
        if frames:
            chosen[f"e{e}"] = {str(e): frames}
    began = time.perf_counter()
    release_gpu()  # this worker's fit cache, while SAM 3 loads beside it
    segment_masks(context, o, chosen, masks, work)
    mask_s = (time.perf_counter() - began) / max(len(chosen), 1)
    out = {}
    if not context.masks_only:
        for key in chosen:
            e = int(key[1:])
            if (masks / f"{key}.npz").exists():
                out[e] = segment.read(masks / f"{key}.npz")[e]
    shutil.rmtree(work, ignore_errors=True)
    return out, mask_s


def run_batch(context: SetupContext, o: Options, episodes: list[int]) -> list[dict]:
    """Mask and fit `episodes`; one row per episode (`pose` None when not kept)."""

    found, mask_s = mask_batch(context, o, episodes)
    rows: list[dict] = []
    fitters: dict[str | None, Fitter] = {}
    for e in episodes:
        if e not in found:
            continue  # untried: a later run tries it again
        began = time.perf_counter()
        fitter = fitter_for(context, o, fitters, e)
        fit = fitter.fit(e, found[e])
        kept = fit["loss"] <= o.gate_loss
        gate = f"loss <= {o.gate_loss}"
        if o.mates_px > 0:
            near = session_match(fitter, e, sorted(found[e]), fit["pose"])
            fit["mate_px"] = None if near is None else round(near[0], 2)
            kept = kept and near is not None and near[0] <= o.mates_px
            gate += f", a session record within {o.mates_px} px (written)"
            if kept:
                fit["pose"] = near[1]  # type: ignore[index]
        rows.append(
            {
                "episode": e,
                "camera": o.camera,
                "frames": sorted(found[e]),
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
    return rows


def fitter_for(
    context: SetupContext, o: Options, fitters: dict[str | None, Fitter], episode: int
) -> Fitter:
    """The fitter of `episode`'s priors group (a dataset mixing robots: each group its own
    description), built once."""

    group = _group_lookup(context.root, _priors(context.root))(episode)
    if group not in fitters:
        fitters[group] = Fitter.of(context.root, o, context.device, episode)
    return fitters[group]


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
        if prior.focal is None and o.focal <= 0:
            raise ValueError(f"episode_silhouette: {o.camera} needs a focal in the priors")
        self.focal = float(o.focal if o.focal > 0 else prior.focal)  # type: ignore[arg-type]
        self.aspect = float(prior.aspect or 1.0)
        self.k = tuple(prior.distortion or ()) + (0.0,) * (4 - len(prior.distortion or ()))
        self.fisheye = prior.lens == "fisheye"
        height, width = next(c.size for c in first.cameras if c.name == o.camera)
        self.size = (int(height), int(width))
        # `on_link`: the points in the camera's link frame (the fitted pose is its mount)
        self.link: str | None = None
        if o.on_link:
            if prior.mount != "moving" or not prior.link:
                raise ValueError(f"episode_silhouette: on_link needs {o.camera} moving on a link")
            self.link = prior.link
        # The reduction to the masks' size: SCALE at the priors' resolution
        self.reduce = o.scale * pixel_scales(root).get(o.camera, (1.0, 1.0))[0]
        model = compile_model(first.robot, visual=True)
        self.samples = surface_samples(model, surfaces(model, None), o.points)
        if o.seeds == "stations":
            self.seeds = calibrated_poses(root, o.camera, o.seed_cap)
        elif o.seeds:
            self.seeds = [
                (np.array(r, float), np.array(t, float))
                for r, t in json.loads((PRIORS / o.seeds).read_text())
            ]
        else:
            self.seeds = []
        if not self.seeds and not o.lookat:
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
        out = torch.cat(parts, 1)
        link = getattr(self, "link", None)
        if link is not None:  # base frame -> the camera link's frame, per frame
            t = x[:, names.index(link)]
            r, p = t[:, :3, :3], t[:, :3, 3]
            out = torch.einsum("fji,fnj->fni", r, out - p[:, None, :])
        return out

    def terms(
        self, parts: list[tuple[int, dict[int, np.ndarray]]]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Surface points `[F, P, 3]`, mask distance transforms and mask pixels of the masked
        frames of one or more episodes (one static camera: their frames pooled)."""

        import torch

        points, distance, pixels = [], [], []
        for episode, masks in parts:
            frames = sorted(masks)
            points.append(self.world(episode, frames))
            static = self.o.static_share if self.o.moving_recall else 0.0
            d, p = mask_terms(masks, frames, self.size, self.o.samples, self.reduce, static)
            distance.append(d)
            pixels.append(p)
        return (
            torch.cat(points).to(self.device),
            torch.cat(distance).to(self.device),
            torch.cat(pixels).to(self.device),
        )

    def fit(self, episode: int, masks: dict[int, np.ndarray]) -> dict:
        return self.fit_parts([(episode, masks)], seed=episode)

    def fit_parts(
        self,
        parts: list[tuple[int, dict[int, np.ndarray]]],
        seed: int,
        seeds: list[tuple[np.ndarray, np.ndarray]] | None = None,
        search: bool = True,
    ) -> dict:
        """The camera fitted to the masked frames of `parts` (module doc, step 3); `seeds`
        added to the stage's (e.g. the poses of each part fitted alone). With `search` False,
        only from `seeds` (no stage seeds, wide or look-at candidates)."""

        points, distance, pixels = self.terms(parts)
        rng = np.random.default_rng(seed)
        if not search:
            return self._descend(
                points, distance, pixels, jittered(seeds or [], self.o.starts, rng)
            )
        seeds = self.seeds + (seeds or [])
        if self.o.wide and seeds:  # a wide search first: candidates far around the seeds, screened
            metres, degrees, count = self.o.wide
            seeds = seeds + jittered(seeds, int(count), rng, float(metres), float(degrees))
        if self.o.lookat:  # no calibrated pose needed: aim at the robot's moving end
            count, near, far = self.o.lookat
            aim = pixels.cpu().numpy()
            if self.o.moving_recall and np.isfinite(aim[:, aim.shape[1] // 2 :]).any():
                aim = aim[
                    :, aim.shape[1] // 2 :
                ]  # the mask's moving part: the gripper, not the base
            seeds = seeds + lookat_seeds(
                points.cpu().numpy(), aim * self.reduce, self.size, self.focal,
                int(count), (float(near), float(far)), rng,
            )  # fmt: skip
        # The episode's session records (`mates`): always fitted, the screened seeds after them
        mates = getattr(self, "mates", None)
        mine = mates(parts[0][0]) if mates is not None and len(parts) == 1 else []
        if self.o.screen and len(seeds) > self.o.screen:
            room = max(self.o.screen - len(mine), 1)
            seeds = mine + self.screened(points, distance, pixels, seeds, room)
        else:
            seeds = mine + seeds
        return self._descend(points, distance, pixels, jittered(seeds, self.o.starts, rng))

    def _descend(
        self,
        points: torch.Tensor,
        distance: torch.Tensor,
        pixels: torch.Tensor,
        starts: list[tuple[np.ndarray, np.ndarray]],
    ) -> dict:
        """Adam from every start; the best start's loss, precision, recall and pose."""

        import torch

        rot0 = torch.tensor(np.array([s[0] for s in starts]), device=self.device)
        t = torch.tensor(np.array([s[1] for s in starts]), device=self.device)
        t.requires_grad_(True)
        w = torch.zeros(len(starts), 3, dtype=torch.float64, device=self.device, requires_grad=True)
        opt = torch.optim.Adam([t, w], lr=0.01)
        centre = None
        if self.o.bound and self.seeds:
            centre = torch.tensor(np.asarray(self.seeds[0][1]), device=self.device)
            metres, radians = float(self.o.bound[0]), math.radians(float(self.o.bound[1]))
        which = None
        for i in range(self.o.steps):
            cap = self.o.cap * (3 if i < self.o.steps // 3 else 1)
            if i % max(self.o.refresh, 1) == 0:
                which = None
            loss, _, _, which = self.loss_terms(
                points, distance, pixels, rot0 @ rotation(w), t, cap, which
            )
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
            if centre is not None:  # `bound`: project back into the allowed region
                with torch.no_grad():
                    d = t - centre
                    t.copy_(centre + d * (metres / d.norm(dim=-1, keepdim=True).clamp_min(metres)))
                    w.mul_(radians / w.norm(dim=-1, keepdim=True).clamp_min(radians))
            if i == self.o.steps * 2 // 3:
                for g in opt.param_groups:
                    g["lr"] = 0.0025
        with torch.no_grad():
            r = rot0 @ rotation(w)
            loss, precision, recall = self.loss(points, distance, pixels, r, t, self.o.cap)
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
            return self.loss(points, distance.to(self.device), pixels.to(self.device), rot, t, CAP)

    def agreement(self, points: torch.Tensor, a: list[float], b: list[float]) -> float:
        """Median distance (px at 512 px wide) between the robot's surface `points [F, P, 3]`
        drawn by camera poses `a` and `b`, over the points in front of both and inside the
        image for either; inf when none is."""

        import torch

        drawn = []
        for pose in (a, b):
            r = torch.tensor(_matrix(np.asarray(pose[3:], float)), dtype=points.dtype)
            t = torch.tensor(pose[:3], dtype=points.dtype)
            local = torch.einsum("ji,fpj->fpi", r.to(points.device), points - t.to(points.device))
            drawn.append(self.project(local))
        (ua, fa), (ub, fb) = drawn
        h, w = self.size

        def inside(u: torch.Tensor) -> torch.Tensor:
            return (u[..., 0] >= 0) & (u[..., 0] < w) & (u[..., 1] >= 0) & (u[..., 1] < h)

        keep = fa & fb & (inside(ua) | inside(ub))
        if not bool(keep.any()):
            return math.inf
        scale = getattr(self, "o", Options()).scale
        width = w * self.reduce / scale  # the video width (the masks' size times scale)
        return float((ua - ub).norm(dim=-1)[keep].median()) * 512.0 / width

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
                seeds = self.screened(points[pick], distance[pick], pixels[pick], seeds, 8 * count)
            finally:
                self.o = o
        losses = []
        with torch.no_grad():
            for i in range(0, len(seeds), 64):
                part = seeds[i : i + 64]
                r = torch.tensor(np.array([s[0] for s in part]), device=self.device)
                t = torch.tensor(np.array([s[1] for s in part]), device=self.device)
                losses.append(self.loss(points, distance, pixels, r, t, self.o.cap * 3)[0].cpu())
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
        """Per start: precision + recall (module doc), precision, recall (px of the masks).
        Called as `Fitter.loss_terms`: `setup_mount.MountFitter` borrows this method duck-typed."""

        return Fitter.loss_terms(self, points, distance, pixels, rot, t, cap)[:3]

    def loss_terms(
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
        # The nearest drawn point of each mask pixel, found without gradients (the minimum's
        # gradient is its argument's): the distance search's backward was a third of the fit
        if which is None:
            with torch.no_grad():
                which = nearest_index(mask, drawn.detach())
        nearest = torch.gather(drawn, 2, which[..., None].expand(-1, -1, -1, 2))
        near = (mask - nearest).norm(dim=-1)
        known = ~pixels[None, ..., 0].isnan()
        half = pixels.shape[1] // 2
        moving = getattr(getattr(self, "o", None), "moving_recall", False)  # also MountFitter
        parts = [slice(0, half), slice(half, None)] if moving else [slice(None)]
        recall = torch.zeros_like(precision)
        for part in parts:  # the whole mask, then (`moving_recall`) its moving part
            k = known[..., part]
            recall = recall + (near[..., part].clamp(max=cap) * k).sum((1, 2)) / k.sum(
                (1, 2)
            ).clamp(min=1)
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
            # A point past the radius where the radial polynomial turns over (d r_d / d r <= 0)
            # folds back into the image (lane105's head, k1 -0.05: past ~69 deg, the robot's own
            # torso lands in the middle of the view): not in view
            rising = 1 + q * (3 * k1 + q * (5 * k2 + q * 7 * k3)) > 0
            front = (local[..., 2] > 0.03) & rising
        # fy = fx · aspect (a non-square pixel: AgiBot G1 / A2D 512x384 cameras, aspect 1.32)
        aspect = torch.tensor(
            [1.0, getattr(self, "aspect", None) or 1.0], dtype=local.dtype, device=local.device
        )
        return self.focal * aspect * local[..., :2] * scaled[..., None] + centre, front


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
    recorded = _table_poses(root, camera)  # not this stage's own poses: see `_table_poses`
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
    """`[n, 7]` (x, y, z, qw, qx, qy, qz) of the episodes table's finite poses of `camera`,
    leaving out the poses this stage wrote (a `sil_loss.<camera>`): with them, a fit's seeds
    depended on what the worker had placed before, and two jobs fitting the same setup's probes
    reached different outcomes (dual-franka pilot, 2026-11-20)."""


    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    if not path.exists():
        return np.zeros((0, 7))
    table = read_episodes(path)
    if not set(POSE) <= set(table.column_names) or "camera" not in table.column_names:
        return np.zeros((0, 7))
    mine = np.array([c == camera for c in table["camera"].to_pylist()])
    if LOSS + camera in table.column_names:
        mine &= np.array([v is None or v != v for v in table[LOSS + camera].to_pylist()])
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
    static: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distance transforms to each mask `[F, h, w]` and `count` mask pixels per frame
    `[F, count, 2]` (NaN for an empty mask), at 1 / `reduce` of the image `size`. With `static`
    > 0 the second half of the pixels is drawn from the mask's moving part only: pixels that are
    not in the mask in `static` of these frames (NaN where none moves)."""

    import cv2
    import torch

    h, w = (math.floor(n / reduce + 1e-6) for n in size)  # as `n // SCALE` at the priors' size
    rng = np.random.default_rng(0)
    small = [
        cv2.resize((masks[f] > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
        for f in frames
    ]
    fixed = np.mean(small, 0) >= static if static > 0 and small else None
    distances, pixels = [], []
    for m in small:
        distances.append(cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3))
        regions = (
            [(m, count)] if fixed is None else [(m, count // 2), (m & ~fixed, count - count // 2)]
        )
        found = []
        for region, n in regions:
            yx = np.argwhere(region)
            if len(yx) < (1 if fixed is None else 10):
                found.append(np.full((n, 2), np.nan))
                continue
            pick = rng.choice(len(yx), n, replace=len(yx) < n)
            found.append(yx[pick][:, ::-1] + 0.5)
        pixels.append(np.concatenate(found))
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


def lookat_seeds(
    points: np.ndarray,
    pixels: np.ndarray,
    size: tuple[int, int],
    focal: float,
    count: int,
    distance: tuple[float, float],
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """`count` camera poses (camera-to-base, OpenCV axes) that see the robot's moving end where
    the masks are: a target point T (the mean of the surface points that move most over the
    frames `points [F, P, 3]`), positions T + d·u (d log-uniform in `distance`, u at an elevation
    of -15° to 80° above the base's xy plane), the optical axis turned so that T falls on the
    masks' mean pixel (`pixels [F, n, 2]`, video px, NaN for an empty mask) and the image's up
    near the base's +z (roll ~10°)."""

    spread = points.std(0).sum(-1)  # [P]
    target = points[:, spread >= 0.5 * spread.max()].reshape(-1, 3).mean(0)
    h, w = size
    centre = np.nanmean(pixels.reshape(-1, 2), 0) if np.isfinite(pixels).any() else None
    if centre is None:
        centre = np.array([(w - 1) / 2, (h - 1) / 2])
    ray = np.array([(centre[0] - (w - 1) / 2) / focal, (centre[1] - (h - 1) / 2) / focal, 1.0])
    ray /= np.linalg.norm(ray)
    turn = _aligning(ray, np.array([0.0, 0.0, 1.0]))  # takes the centroid's ray to the axis
    up = np.array([0.0, 0.0, 1.0])
    out = []
    near, far = distance
    for _ in range(count):
        azimuth = rng.uniform(0, 2 * math.pi)
        elevation = math.radians(rng.uniform(-15, 80))
        u = np.array([
            math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ])  # fmt: skip
        position = target + u * math.exp(rng.uniform(math.log(near), math.log(far)))
        z = (target - position) / np.linalg.norm(target - position)
        down = -(up - (up @ z) * z)
        if np.linalg.norm(down) < 1e-6:
            down = np.cross(z, np.array([1.0, 0.0, 0.0]))
        y = down / np.linalg.norm(down)
        x = np.cross(y, z)
        roll = rng.normal() * math.radians(10)
        c, s = math.cos(roll), math.sin(roll)
        spin = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        out.append((np.stack([x, y, z], 1) @ spin @ turn, position))
    return out


def _aligning(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation taking unit vector `a` to unit vector `b` (shortest arc)."""

    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    skew = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + skew + skew @ skew / (1 + c)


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
    missing, `sil_loss.<camera>` on it, and the pose columns where kept; under the table's
    lock (`priors.episode_table_lock`), as other cameras' stages rewrite it too."""

    if not rows:
        return
    from r4r.data.priors import episode_table_lock, episode_table_path

    with episode_table_lock(episode_table_path(root)):
        _write(root, camera, rows)


def _write(root: Path, camera: str, rows: list[dict]) -> None:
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
    if any(r.get("intrinsics") for r in rows):  # the focal the pose was fitted with
        for i, key in enumerate(("fx", "fy", "cx", "cy")):
            column(key, lambda r, i=i: None if not r.get("intrinsics") or r["pose"] is None
                   else r["intrinsics"][i])  # fmt: skip
    table = table.sort_by([("episode", "ascending"), ("camera", "ascending")])
    tmp = path.with_suffix(f".parquet.{os.getpid()}.tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)


def setup_keys(root: Path, kind: str) -> dict[int, tuple[str, str]]:
    """Episode -> (setup key, recording-order key) from the delivered episode metadata, for
    `per_setup`: `task_date` = the task cohort and recording date of RoboMIND 2.0's
    `source/episode_id` (`.../<task>/success_episodes/<MMDD>_<HHMMSS>/...`), ordered by its
    date and time; `station` / `station.<camera>`: the episodes table's key. Episodes the
    metadata does not key are left out."""

    import re

    import pyarrow.parquet as pq

    if kind.startswith("station"):
        # `station` or `station.<camera>`: the episodes table's setup key, ordered by episode
        from r4r.data.priors import episode_table_path

        table = pq.read_table(episode_table_path(root), columns=["episode", kind])
        return {
            int(e): (str(k), f"{int(e):09d}")
            for e, k in zip(table["episode"].to_pylist(), table[kind].to_pylist(), strict=True)
            if k is not None
        }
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


def apply_logs(root: Path, folder: Path) -> dict[str, int]:
    """The stage's logs in `folder` (`setup-episode-silhouette-<camera>[-job<k>-<a>].jsonl`, an
    `episodes` run's output) written into the episodes table of the priors in use: an
    `episodes` job ships its shards and logs, not its priors copy, so what its stage fitted
    and kept reaches the priors only this way (a later run then skips those episodes, and a
    `copy_from` root reads them). Returns the rows written per camera."""

    out: dict[str, int] = {}
    prefix = "setup-episode-silhouette-"
    for log in sorted(folder.glob(f"{prefix}*.jsonl")):
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        for camera in sorted({r["camera"] for r in rows}):
            mine = [r for r in rows if r["camera"] == camera]
            write(root, camera, mine)
            out[camera] = out.get(camera, 0) + len(mine)
    return out


if __name__ == "__main__":
    import sys

    from r4r.cli import dataset_root

    if len(sys.argv) != 4 or sys.argv[1] != "logs":
        raise SystemExit("python -m r4r.setup_episode_silhouette logs DATASET FOLDER")
    print(json.dumps(apply_logs(dataset_root(sys.argv[2]), Path(sys.argv[3]))))
