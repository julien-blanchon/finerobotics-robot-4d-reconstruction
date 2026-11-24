"""Setup stage `episode_mount` of `r4r produce`: a moving camera's mount corrected per episode
from SAM 3 masks of the robot's arms in its own view, written as the episode's recorded mount.

For a camera on a link whose pose relative to the arms changes between episodes by more than the
recorded joints say (Galbot G1's head camera, `priors/onboarding/galbot__g1.md`: the head's
recorded pitch does not follow the real head), one dataset mount does not fit. Per episode:

1. `frames` frames spread in time, never within 30 frames of either end
   (`setup_episode_silhouette.pick_frames`);
2. SAM 3 masks them (`r4r segment`, prompt `prompt`, through `r4r produce --gpu-run`); mask parts
   farther than `near_px` from the robot drawn at the start mount are dropped (other robots or
   people in the view);
3. the description's visual surface points of the bodies matching `bodies` (the arms and
   grippers), posed by the state, are expressed in the camera's link frame, so the camera is
   static there whatever the link does; the correction is a rotation `R` of the link frame about
   its origin (the head joints' axes meet there: an error of the recorded head angles is such a
   rotation) and, with `translation` > 0, a small shift `d` with that prior std (m): mount' =
   (R C R0, R C t0 + d) from the start mount (R0, t0) (`position` / `orientation`, else the
   priors' mount) and an optional fixed `bias` C. Loss: `setup_episode_silhouette`'s silhouette
   precision + recall at a quarter of the image size, `starts` starts jittered by `jitter_deg`
   around the start, Adam (CPU: ~3-20 s per episode);
4. gates, all needed: the loss at most `gate_loss`; the correction's angle at most `max_deg`;
   two-sample agreement: the fit repeated on the even and on the odd frames alone (from the full
   fit), their rotations within `agree_deg`; with `segments` > 1, a drift gate: the fit repeated
   on that many runs of consecutive frames, each within `segment_deg` of the full one (a head
   that leaves the recorded angles within the episode: deco50); with `turns`, a keyframe per run
   of that many frames instead (the mount interpolated between them, written as the camera's
   `turns`, `Options.turns`; `margin` 0 spreads the masked frames up to `EDGE` frames from
   either end, since the mount is held beyond the first and last keyframe); with
   `stereo_deg`, the stereo partner's own masks fitted alone, its correction within that of
   the camera's; with `tip_px`, an along-arm gate: at each keyframe (without turns, at each
   masked frame on the episode's one mount) the masks' far end along the drawn forearm against
   the drawn hand's (the bodies matching `hand`; forearm silhouettes leave that direction
   free); with `check_px`, `r4r check`'s estimate (`check`: `camera`, or
   `motion`, the motion shift alone: on a head view of an aligned robot the edge shift can latch
   onto scene edges) on the episode reconstructed with the new mount (the episode's one mount,
   without turns: the motion shift needs pairs of frames with the camera still) at most
   `check_px` at 512 px wide (`confirm`). A passing episode gets the mount as the camera's
   recorded pose in the episodes table (`x, y, z, qw, qx, qy, qz`: a moving camera's record is
   its mount on its link; held, the fast route), and so do the cameras of `with` (a stereo
   partner on the same link: the same link-frame correction applied to its own start,
   `with_positions`). Every tried episode gets `sil_loss.<camera>` (a later run does not try it
   again) and the attempt in `setup-episode-mount-<camera>.jsonl`. A failing episode keeps no
   record: with the camera's dataset block left without a mount the camera is NaN there
   (`--uncalibrated nan`).

Built for the Galbot G1 head cameras (`priors/onboarding/galbot__g1.md`, 'Head camera per
episode'; `experiments/galhead/`); tried on deco50 body35 (`experiments/deco50head/README.md`).
`r4r produce --masks DIR` keeps the masks in `DIR/<camera>`.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from r4r import setup_episode_silhouette as sil

if TYPE_CHECKING:
    import torch

    from r4r.produce import SetupContext


TIP_Q = 0.98  # the "far end" quantile of the along-arm gate (Options.tip_px)
TIP_EDGE = 6.0  # px at 512: a drawn hand closer to the image edge is not judged


@dataclass(frozen=True, slots=True)
class Options:
    """The stage's options in `priors/production.json` (`{"stage": "episode_mount", ...}`)."""

    camera: str
    # Stereo partners on the same link, given the same link-frame correction
    with_: tuple[str, ...] = ()
    # The start mount on the camera's link (position m, orientation w, x, y, z of the OpenCV
    # axes); empty: the priors' camera block
    position: tuple[float, ...] = ()
    orientation: tuple[float, ...] = ()
    # With `position`: each partner's start position (m, link frame), its orientation the
    # camera's (a stereo pair on a start-only link); else the partners' priors blocks
    with_positions: tuple[tuple[float, ...], ...] = ()
    # Regular expression over body names: the bodies drawn for the fit (the arms and grippers)
    bodies: str = r"^(left|right)_(arm|gripper|wrist)"
    prompt: str = "robot arm"
    frames: int = 10
    # The first and last masked frames at these quantiles of the interior frames
    # (`setup_episode_silhouette.pick_frames`); with `turns`, the mount is held beyond them, so
    # 0 puts keyframes up to `EDGE` frames from either end (deco50: the worst held-out clicks
    # were outside the masked span)
    margin: float = 0.05
    starts: int = 6
    jitter_deg: float = 4.0
    steps: int = 60
    translation: float = 0.0  # prior std of the shift (m); 0: rotation only
    # Link-frame rotation (deg, rotation vector) applied after the fitted one: mount = R C M0.
    # The silhouettes' systematic offset on a robot whose start mount is validated on clicks
    # (C = the inverse of the dataset's median fitted correction), so only an episode's
    # departure from it moves the camera
    bias: tuple[float, ...] = ()
    points: int = 1000
    samples: int = 150
    # Mask parts farther than this (px at 512 wide) from the robot drawn at the start are left
    # out (other robots in the view); 0: every part kept
    near_px: float = 40.0
    gate_loss: float = 3.0
    max_deg: float = 20.0
    agree_deg: float = 1.5
    # Drift gate: the fit repeated on `segments` runs of consecutive frames (from the full fit);
    # the episode is kept only when every run's rotation is within `segment_deg` of the full
    # one (a head that moves away from the recorded angles within the episode is not one
    # mount: deco50). 0: off
    segments: int = 0
    segment_deg: float = 8.0
    # Turns within the episode: the fit repeated on every run of `turns` consecutive masked
    # frames (from the full fit); each run's rotation relative to the full one is a keyframe at
    # the run's mean frame, written as the camera's `turns` (`EpisodeRecord.turns`: the mount
    # interpolated between keyframes). A run whose loss exceeds `turn_loss` gives no keyframe;
    # with fewer than `min_turns` of the runs left the episode is not kept. 0: off (one mount)
    turns: int = 0
    turn_loss: float = 4.0
    min_turns: float = 0.6
    # Stereo gate: the first partner of `with` (a stereo pair on the same link) masked on the
    # same frames and fitted alone from its own start; the episode is kept only when its
    # link-frame correction is within `stereo_deg` of the camera's. Silhouettes of a forearm
    # pin the view poorly along the arm's own axis, and the two views' masks fall into that
    # valley at different places (deco50: misses ~45 px along the forearm passed every other
    # gate). 0: off
    stereo_deg: float = 0.0
    # Along-arm gate: at each keyframe (with `turns`; else at each masked frame, on the
    # episode's one mount), per arm whose drawn hand (the bodies matching `hand`) is inside the
    # image, the mask's extent along the drawn forearm's axis (its far end, `TIP_Q`) minus the
    # drawn hand's, less the masks' usual overreach `tip_bias` (px at 512 wide); the episode is
    # kept only when the median offset over those arm-frames is within `tip_px` and at most
    # `tip_share` of them are beyond `tip_far`. Forearm silhouettes leave the along-arm
    # position free; the hand's end pins it. 0: off
    tip_px: float = 0.0
    tip_bias: float = 0.0
    tip_far: float = 30.0
    tip_share: float = 1.0
    # Regular expression over body names: the hand's bodies of the along-arm gate (deco50's
    # `L_` / `R_` hands; Galbot: `_gripper_`)
    hand: str = r"^[LR]_"
    check_px: float = 0.0
    # Write the fitted mount also where a gate fails (the row keeps `rejected_by`, the gates it
    # failed): no episode is left NaN when a fit exists (deco50: the gate-failing fits score
    # 11.4 px on fresh checked clicks, the start mount 23.6). Off: NaN where a gate fails
    write_rejected: bool = False
    # Which `r4r check` estimate the gate reads: `camera` (motion shift when its evidence holds,
    # else the edge shift) or `motion` (the motion shift alone). On a head view of an aligned
    # robot the motion evidence is weak by construction, and the edge shift then latches onto
    # scene edges (Galbot shelves: 178 px on episodes whose clicks are 3-30 px)
    check: str = "camera"
    batch: int = 50
    limit: int = 0
    # A route waiting for a decision: the stage does nothing (the camera stays as the priors
    # leave it); the Galbot lane04/108/105 heads (`priors/onboarding/galbot__g1.md`)
    held: bool = False
    note: str = ""

    @classmethod
    def parse(cls, raw: dict[str, object]) -> Options:
        values = {k: v for k, v in raw.items() if k != "stage"}
        if "with" in values:
            values["with_"] = tuple(values.pop("with"))  # type: ignore[arg-type]
        for key in ("position", "orientation", "bias"):
            if key in values:
                values[key] = tuple(float(v) for v in values[key])  # type: ignore[union-attr]
        if "with_positions" in values:
            values["with_positions"] = tuple(
                tuple(float(v) for v in p)
                for p in values["with_positions"]  # type: ignore[union-attr]
            )
        return cls(**values)  # type: ignore[arg-type]

    @property
    def cameras(self) -> tuple[str, ...]:
        return (self.camera, *self.with_)


def produce_stage(context: SetupContext, options: dict[str, object]) -> None:
    """`r4r produce`'s entry (`SETUP_STAGES["episode_mount"]`): this worker's episodes with no
    `sil_loss.<camera>` yet, in batches (mask, fit, gate, write)."""

    from r4r.produce import _locked

    o = Options.parse(options)
    if o.held:
        print(f"setup episode_mount {o.camera}: held (`held` in the stage options), nothing done")
        return
    todo = sil.untried(context.root, o.camera, context.episodes)[: o.limit or None]
    print(f"setup episode_mount {o.camera}: {len(todo)} episodes to fit")
    for start in range(0, len(todo), o.batch):
        rows = run_batch(context, o, todo[start : start + o.batch])
        with _locked(context.target / f".setup-episode-mount-{o.camera}.lock"):
            # The check gate reads the episode's one mount: turns move the camera in every
            # frame, and `r4r check`'s motion shift needs pairs of frames with the camera still
            write(context.root, o, rows, turns=False)
            if o.check_px > 0 and not context.masks_only:
                confirm(context, o, rows)
            write(context.root, o, rows)
            with (context.target / f"setup-episode-mount-{o.camera}.jsonl").open("a") as log:
                for row in rows:
                    log.write(json.dumps(row) + "\n")
        kept = sum(r.get("pose") is not None for r in rows)
        print(f"episode_mount {start + len(rows)}/{len(todo)}: {kept} of {len(rows)} kept")


def confirm(context: SetupContext, o: Options, rows: list[dict]) -> None:
    """The `r4r check` gate (module doc, step 4): the kept rows reconstructed with their mount
    (already in the episodes table) and checked; an estimate (`o.check`) above `check_px` at
    512 px wide, or none, moves the mount to `rejected`."""

    from r4r.checks.episode import CheckConfig, check_episode
    from r4r.checks.scene import scenes_from_shard
    from r4r.cli import Reconstruct
    from r4r.data.lerobot import frame_rate
    from r4r.reconstruction import shard_path

    kept = {r["episode"]: r for r in rows if r.get("pose") is not None}
    if not kept:
        return
    work = context.target / f".setup-episode-mount-check-{o.camera}-{min(kept)}"
    began = time.perf_counter()
    estimates: dict[int, float] = {}
    try:
        Reconstruct(
            context.dataset, work, episodes=tuple(sorted(kept)), shard_size=len(kept),
            uncalibrated="nan",
        ).run()  # fmt: skip
        shard = shard_path(work / context.root.parent.parent.name / context.root.name, 0)
        width = sil._width(context.root, o.camera)
        for scene in scenes_from_shard(shard, set(kept), context.dataset) if shard.exists() else ():
            try:
                found = check_episode(scene, context.root, frame_rate(context.root), CheckConfig())
            except Exception as error:  # one bad episode must not stop the batch
                print(f"episode {scene.episode}: check failed: {type(error).__name__}: {error}")
                continue
            mine = [r for r in found if r["camera"] == o.camera and r["method"] == o.check]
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
        row["gate"] += f", r4r check {o.check} <= {o.check_px} px at 512"
        if value is None or value > o.check_px:
            row["rejected"] = row["pose"]
            if o.write_rejected:
                row["rejected_by"] = "check"
            else:
                row["pose"] = None


def select(
    root: Path, episodes: list[int], count: int, margin: float = 0.05
) -> tuple[dict, dict[int, str]]:
    """`r4r segment`'s selection (`{"e<episode>": {"<episode>": frames}}`) and the episodes
    that could not be read (episode -> error)."""

    from r4r.data.lerobot import load_episode

    chosen: dict[str, dict[str, list[int]]] = {}
    errors: dict[int, str] = {}
    for e in episodes:
        try:
            state = load_episode(root, e, decode=()).state.numpy()
        except (FileNotFoundError, OSError, RuntimeError) as error:
            errors[e] = f"{type(error).__name__}: {error}"
            continue
        frames = sil.pick_frames(state, count, (), 0.0, margin)
        if frames:
            chosen[f"e{e}"] = {str(e): frames}
    return chosen, errors


def run_batch(context: SetupContext, o: Options, episodes: list[int]) -> list[dict]:
    """Mask and fit `episodes`; one row per episode (`pose` None when not kept)."""

    work = context.target / f".setup-episode-mount-{o.camera}-{episodes[0]}"
    masks = work / "masks" if context.masks is None else context.masks / o.camera
    work.mkdir(parents=True, exist_ok=True)  # the selection's folder, also with kept masks
    masks.mkdir(parents=True, exist_ok=True)
    chosen, errors = select(context.root, episodes, o.frames, o.margin)
    selection = work / "selection.json"
    selection.write_text(json.dumps(chosen))
    began = time.perf_counter()
    sam3 = os.environ.get("R4R_SAM3_PYTHON", "")
    # Masks a GPU pass already wrote (`r4r produce --masks DIR`) are read, not computed again:
    # a CPU machine without the SAM 3 environment then only fits
    folders = {o.camera: masks}
    if o.stereo_deg > 0 and o.with_:
        partner = o.with_[0]
        folders[partner] = (
            work / f"masks-{partner}" if context.masks is None else context.masks / partner
        )
        folders[partner].mkdir(parents=True, exist_ok=True)
    for name, folder in folders.items():
        if any(not (folder / f"{key}.npz").exists() for key in chosen):
            context.gpu(
                ["segment", context.dataset, name, str(selection), str(folder)]
                + ["--prompt", o.prompt]
                + (["--python", sam3] if sam3 else [])
            )
    mask_s = (time.perf_counter() - began) / max(len(chosen), 1)
    rows: list[dict] = []
    if context.masks_only:
        shutil.rmtree(work, ignore_errors=True)
        return rows
    from r4r.rago import segment

    fitters: dict[str | None, MountFitter] = {}
    group_of = sil._group_lookup(context.root, sil._priors(context.root))
    for e in episodes:
        if e in errors or f"e{e}" not in chosen:
            continue  # untried: a later run tries it again
        group = group_of(e)
        if group not in fitters:
            fitters[group] = MountFitter(context.root, o, context.device, e)
        others = {n: segment.read(f / f"e{e}.npz")[e] for n, f in folders.items() if n != o.camera}
        row = fitters[group].episode(e, segment.read(masks / f"e{e}.npz")[e], others)
        row["mask_s"] = round(mask_s, 2)
        rows.append(row)
    shutil.rmtree(work, ignore_errors=True)
    return rows


def _quaternion(q: tuple[float, ...] | np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    return sil._matrix(q / np.linalg.norm(q))


@dataclass
class Fit:
    rotation: np.ndarray  # link-frame correction R
    shift: np.ndarray  # d (m)
    loss: float
    precision: float
    recall: float


@dataclass
class MountFitter:
    """The arms' surface samples, the camera's lens and start mounts, built once per group."""

    root: Path
    o: Options
    device: str = "cpu"
    first_episode: int = 0
    starts: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        import torch

        from r4r.data.lerobot import load_episode
        from r4r.data.priors import pixel_scales
        from r4r.rago.robot import compile_model, load_robot
        from r4r.viz.overlay import surfaces

        first = load_episode(self.root, self.first_episode, decode=())
        o = self.o
        self.joints = first.joints
        self.robot = load_robot(first.robot).to("cpu", torch.float64)
        priors = {c.name: c.prior for c in first.cameras}
        prior = priors[o.camera]
        if prior.focal is None or prior.link is None:
            raise ValueError(f"episode_mount: {o.camera} needs a focal and a link in the priors")
        self.link = self.robot.body_names.index(prior.link)
        self.focal = float(prior.focal)
        self.aspect = float(prior.aspect or 1.0)
        self.k = tuple(prior.distortion or ()) + (0.0,) * (4 - len(prior.distortion or ()))
        self.fisheye = prior.lens == "fisheye"
        height, width = next(c.size for c in first.cameras if c.name == o.camera)
        self.size = (int(height), int(width))
        self.reduce = sil.SCALE * pixel_scales(self.root).get(o.camera, (1.0, 1.0))[0]
        model = compile_model(first.robot, visual=True)
        pattern = re.compile(o.bodies)
        parts = [p for p in surfaces(model, None) if pattern.search(model.body(p[0]).name)]
        import torch as _torch

        self.bias = sil.rotation(
            _torch.tensor(np.radians(o.bias or (0.0, 0.0, 0.0)), dtype=_torch.float64)
        ).numpy()
        if not parts:
            raise ValueError(f"episode_mount: no body matches {o.bodies!r}")
        self.samples = sil.surface_samples(model, parts, o.points)
        # Per sample point (in `link_points` order): its arm (0 left, 1 right, -1 neither) and
        # whether it is on the hand (the `[LR]_` bodies: hand base and fingers)
        side, hand = [], []
        for name, pts in self.samples.items():
            arm = (
                0
                if re.match(r"^(left_|L_)", name)
                else 1
                if re.match(r"^(right_|R_)", name)
                else -1
            )
            side += [arm] * len(pts)
            hand += [bool(re.search(o.hand, name))] * len(pts)
        self.side, self.hand = np.asarray(side), np.asarray(hand)
        for i, name in enumerate(o.cameras):
            p = priors[name]
            if name == o.camera and o.position and o.orientation:
                self.starts[name] = (_quaternion(o.orientation), np.asarray(o.position, float))
            elif i > 0 and o.orientation and len(o.with_positions) >= i:
                position = np.asarray(o.with_positions[i - 1], float)
                self.starts[name] = (_quaternion(o.orientation), position)
            elif p.position is not None and p.orientation is not None:
                self.starts[name] = (_quaternion(p.orientation), np.asarray(p.position, float))
            else:
                raise ValueError(f"episode_mount: {name} has no start mount (options or priors)")

    # `setup_episode_silhouette.Fitter`'s lens and loss, on the same attributes (focal, k,
    # fisheye, size, reduce)
    def project(self, local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return sil.Fitter.project(self, local)  # type: ignore[bad-argument-type]  # duck-typed

    def loss(
        self,
        points: torch.Tensor,
        distance: torch.Tensor,
        pixels: torch.Tensor,
        rot: torch.Tensor,
        t: torch.Tensor,
        cap: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return sil.Fitter.loss(self, points, distance, pixels, rot, t, cap)  # type: ignore[bad-argument-type]  # duck-typed

    def link_points(self, episode: int, frames: list[int]) -> torch.Tensor:
        """`[F, P, 3]` surface points of the fitted bodies in the camera link's frame."""

        import torch

        from r4r.data.lerobot import load_episode
        from r4r.rago.kinematics import corrected_qpos, forward_kinematics
        from r4r.rago.robot import qpos_from_state

        loaded = load_episode(self.root, episode, decode=())
        qpos = qpos_from_state(self.robot, loaded.state.to(torch.float64), self.joints)
        fitted = loaded.priors.kinematics
        if fitted is not None:
            qpos = corrected_qpos(
                self.robot, qpos, fitted.offsets, fitted.time_offset, fitted.joint_time_offsets
            )
        x = forward_kinematics(self.robot, qpos[frames])
        inverse = torch.linalg.inv(x[:, self.link])
        names = self.robot.body_names
        parts = []
        for name, points in self.samples.items():
            t = inverse @ x[:, names.index(name)]
            local = torch.as_tensor(points, dtype=torch.float64)
            parts.append(torch.einsum("fij,nj->fni", t[:, :3, :3], local) + t[:, None, :3, 3])
        return torch.cat(parts, 1)

    def fit(
        self,
        points: torch.Tensor,
        distance: torch.Tensor,
        pixels: torch.Tensor,
        starts: np.ndarray,
        steps: int,
        camera: str = "",
    ) -> Fit:
        """The correction of lowest loss from rotation-vector `starts` `[S, 3]` (link frame) of
        `camera`'s start mount (default: the stage's camera)."""

        import torch

        start = self.starts[camera or self.o.camera]
        r0, t0 = (torch.tensor(v, dtype=torch.float64) for v in start)
        w = torch.tensor(starts, dtype=torch.float64, requires_grad=True)
        d = torch.zeros(len(starts), 3, dtype=torch.float64, requires_grad=True)
        free = [w, d] if self.o.translation > 0 else [w]
        opt = torch.optim.Adam(free, lr=0.01)

        def pose(w: torch.Tensor, d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            turn = sil.rotation(w)
            return turn @ r0, torch.einsum("bij,j->bi", turn, t0) + d

        sigma = max(self.o.translation, 1e-9)
        for i in range(steps):
            cap = sil.CAP * (3 if i < steps // 3 else 1)
            rot, t = pose(w, d)
            loss = self.loss(points, distance, pixels, rot, t, cap)[0]
            if self.o.translation > 0:  # the shift's Gaussian prior, in loss units
                loss = loss + 0.5 * ((d / sigma) ** 2).sum(-1)
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
            if i == steps * 2 // 3:
                for g in opt.param_groups:
                    g["lr"] = 0.0025
        with torch.no_grad():
            rot, t = pose(w, d)
            loss, precision, recall = self.loss(points, distance, pixels, rot, t, sil.CAP)
        best = int(torch.argmin(loss))
        return Fit(
            sil.rotation(w[best].detach()).numpy(),
            d[best].detach().numpy(),
            float(loss[best]),
            float(precision[best]),
            float(recall[best]),
        )

    def episode(
        self,
        episode: int,
        masks: dict[int, np.ndarray],
        others: dict[str, dict[int, np.ndarray]] | None = None,
    ) -> dict:
        """Fit one episode, both halves, and the gates (module doc, steps 3-4); the stage's row.
        `others`: a partner camera's masks of the same frames (the stereo gate)."""

        import torch

        began = time.perf_counter()
        o = self.o
        frames = sorted(masks)
        points = self.link_points(episode, frames)
        if o.near_px > 0:
            masks = self.near(masks, frames, points)
        distance, pixels = sil.mask_terms(masks, frames, self.size, o.samples, self.reduce)
        rng = np.random.default_rng(episode)
        starts = rng.normal(size=(o.starts, 3)) * math.radians(o.jitter_deg)
        starts[0] = 0.0
        with torch.no_grad():  # the start mount's own loss: what the correction improves on
            r0, t0 = (torch.tensor(v, dtype=torch.float64)[None] for v in self.starts[o.camera])
            start_loss = float(self.loss(points, distance, pixels, r0, t0, sil.CAP)[0][0])
        full = self.fit(points, distance, pixels, starts, o.steps)
        start = rotation_vector(full.rotation)[None]
        halves = []
        for half in (slice(0, None, 2), slice(1, None, 2)):
            if len(frames[half]) == 0:
                continue
            with torch.no_grad():
                p, dist, pix = points[half], distance[half], pixels[half]
            halves.append(self.fit(p, dist, pix, start, o.steps // 2).rotation)
        agree = angle(halves[0], halves[1]) if len(halves) == 2 else math.inf
        drift = 0.0
        if o.segments > 1:
            runs = [r for r in np.array_split(np.arange(len(frames)), o.segments) if len(r)]
            drift = max(
                angle(
                    full.rotation,
                    self.fit(points[r], distance[r], pixels[r], start, o.steps // 2).rotation,
                )
                for r in (torch.as_tensor(r) for r in runs)
            )
        # The correction's size beyond the silhouettes' usual one on this robot (`bias`)
        size = math.degrees(np.linalg.norm(rotation_vector(full.rotation @ self.bias)))
        kept = full.loss <= o.gate_loss and size <= o.max_deg and agree <= o.agree_deg
        kept = kept and (o.segments <= 1 or drift <= o.segment_deg)
        stereo = self.stereo(frames, points, (others or {}), starts, full) if o.stereo_deg else {}
        kept = kept and (
            o.stereo_deg <= 0 or (bool(stereo) and stereo["stereo_deg"] <= o.stereo_deg)
        )
        keys: list[list[float]] = []
        tips: list[float] = []
        if o.turns > 0:
            runs = [
                r
                for r in np.array_split(np.arange(len(frames)), math.ceil(len(frames) / o.turns))
                if len(r)
            ]
            both = np.vstack([start, np.zeros((1, 3))])
            for r in runs:
                index = torch.as_tensor(r)
                part = self.fit(points[index], distance[index], pixels[index], both, o.steps)
                if o.tip_px > 0:
                    for i in r:
                        tips += self.tips(points[i], masks[frames[i]], part.rotation)
                if part.loss <= o.turn_loss:
                    relative = rotation_vector(part.rotation @ full.rotation.T)
                    keys.append(
                        [float(np.mean([frames[i] for i in r]))]
                        + [round(float(v), 6) for v in relative]
                    )
            kept = kept and len(keys) >= o.min_turns * len(runs)
        elif o.tip_px > 0:  # one mount: every masked frame judged at the episode's fit
            for i, f in enumerate(frames):
                tips += self.tips(points[i], masks[f], full.rotation)
        tip = along_arm(tips, o) if o.tip_px > 0 else {}
        kept = kept and (o.tip_px <= 0 or (tip["median"] <= o.tip_px and tip["far"] <= o.tip_share))
        poses = {n: self.mount(n, full) for n in o.cameras}
        return {
            "episode": episode,
            "camera": o.camera,
            "frames": frames,
            "loss": round(full.loss, 4),
            "start_loss": round(start_loss, 4),
            "precision": round(full.precision, 4),
            "recall": round(full.recall, 4),
            "correction": [round(float(v), 6) for v in rotation_vector(full.rotation)],
            "shift": [round(float(v), 5) for v in full.shift],
            "angle_deg": round(size, 3),
            "agree_deg": round(agree, 3),
            **({"segment_deg": round(drift, 3)} if o.segments > 1 else {}),
            **(
                {
                    "stereo_deg": round(stereo["stereo_deg"], 3) if stereo else None,
                    "stereo_loss": round(stereo["loss"], 4) if stereo else None,
                }
                if o.stereo_deg > 0
                else {}
            ),
            **({"turns": keys} if o.turns > 0 else {}),
            **(
                {
                    "tip_px": round(tip["median"], 2),
                    "tip_far": round(tip["far"], 3),
                    "tips": [round(v, 1) for v in tips],
                }
                if o.tip_px > 0
                else {}
            ),
            "pose": poses[o.camera] if kept or o.write_rejected else None,
            "rejected": None if kept else poses[o.camera],
            **({"rejected_by": "gates"} if not kept and o.write_rejected else {}),
            "poses": poses,
            "gate": f"loss <= {o.gate_loss}, angle <= {o.max_deg}, halves <= {o.agree_deg} deg"
            + (f", {o.segments} segments <= {o.segment_deg} deg" if o.segments > 1 else "")
            + (f", keyframes (loss <= {o.turn_loss}) >= {o.min_turns}" if o.turns > 0 else "")
            + (f", stereo <= {o.stereo_deg} deg" if o.stereo_deg > 0 else "")
            + (
                f", along-arm median <= {o.tip_px} px, > {o.tip_far} px <= {o.tip_share}"
                if o.tip_px > 0
                else ""
            ),
            "fit_s": round(time.perf_counter() - began, 2),
        }

    def near(
        self,
        masks: dict[int, np.ndarray],
        frames: list[int],
        points: torch.Tensor,
        camera: str = "",
    ) -> dict[int, np.ndarray]:
        """Each mask without its connected parts farther than `near_px` (at 512 px wide) from
        every point drawn at the start mount: other robots and people in the view."""

        import cv2
        import torch

        r0, t0 = self.starts[camera or self.o.camera]
        local = torch.einsum("ji,fpj->fpi", torch.tensor(r0), points - torch.tensor(t0))
        uv, front = self.project(local)
        h, w = self.size
        radius = max(round(self.o.near_px * w / 512), 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        out = {}
        for i, f in enumerate(frames):
            drawn = np.zeros((h, w), np.uint8)
            for u, v in uv[i][front[i]].numpy():
                if 0 <= u < w and 0 <= v < h:
                    drawn[int(v), int(u)] = 1
            drawn = cv2.dilate(drawn, kernel)
            mask = (masks[f] > 0).astype(np.uint8)
            _, labels = cv2.connectedComponents(mask)
            keep = np.unique(labels[(drawn > 0) & (mask > 0)])
            out[f] = np.isin(labels, keep[keep > 0]).astype(np.uint8) * 255
        return out

    def stereo(
        self,
        frames: list[int],
        points: torch.Tensor,
        others: dict[str, dict[int, np.ndarray]],
        starts: np.ndarray,
        full: Fit,
    ) -> dict[str, float]:
        """The stereo gate's values (Options.stereo_deg): the first partner's masks of the
        frames fitted alone from its own start, its angle to the camera's fit (empty: no
        partner masks)."""

        import torch

        o = self.o
        partner = o.with_[0] if o.with_ else ""
        theirs = others.get(partner)
        shared = sorted(set(frames) & set(theirs or ()))
        if not theirs or not shared:
            return {}
        index = torch.as_tensor([frames.index(f) for f in shared])
        mine = {f: theirs[f] for f in shared}
        p = points[index]
        if o.near_px > 0:
            mine = self.near(mine, shared, p, partner)
        dist, pix = sil.mask_terms(mine, shared, self.size, o.samples, self.reduce)
        other = self.fit(p, dist, pix, starts, o.steps, partner)
        return {"stereo_deg": angle(full.rotation, other.rotation), "loss": other.loss}

    def tips(self, points: torch.Tensor, mask: np.ndarray, rotation: np.ndarray) -> list[float]:
        """Along-arm offsets (px at 512 wide) of one frame, one per arm whose drawn hand is in
        the image: the far end (`TIP_Q` quantile) of the mask pixels nearest that arm along the
        drawn forearm-to-hand axis, minus the drawn hand's (Options.tip_px)."""

        import cv2
        import torch

        r0, t0 = self.starts[self.o.camera]
        rot, t = rotation @ r0, rotation @ t0
        local = torch.einsum("ji,pj->pi", torch.tensor(rot), points - torch.tensor(t))
        uv, front = (v.numpy() for v in self.project(local))
        h, w = self.size
        scale = 512.0 / w
        inside = front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        ys, xs = np.nonzero(mask > 0)
        if len(xs) == 0:
            return []
        pix = np.stack([xs, ys], 1).astype(float)
        # Each mask pixel to its nearest drawn arm (within `near_px` when set)
        arms = [a for a in (0, 1) if (inside & (self.side == a)).any()]
        if not arms:
            return []
        step = max(len(pix) // 4000, 1)
        sub = pix[::step]
        best = np.full(len(sub), np.inf)
        owner = np.full(len(sub), -1)
        for a in arms:
            drawn = uv[inside & (self.side == a)]
            d = cv2.batchDistance(
                sub.astype(np.float32), drawn.astype(np.float32), cv2.CV_32F, K=1
            )[0][:, 0]
            closer = d < best
            best[closer], owner[closer] = d[closer], a
        if self.o.near_px > 0:
            owner[best * scale > self.o.near_px] = -1
        out = []
        margin = TIP_EDGE / scale
        for a in arms:
            handed = inside & (self.side == a) & self.hand
            forearm = inside & (self.side == a) & ~self.hand
            full = front & (self.side == a) & self.hand
            if handed.sum() < 10 or forearm.sum() < 10 or handed.sum() < 0.9 * full.sum():
                continue  # the hand leaves the image: its end is not seen
            hu = uv[handed]
            if (hu[:, 0] < margin).any() or (hu[:, 0] > w - margin).any():
                continue
            if (hu[:, 1] < margin).any() or (hu[:, 1] > h - margin).any():
                continue
            axis = hu.mean(0) - uv[forearm].mean(0)
            if np.linalg.norm(axis) < 1e-6:
                continue
            axis /= np.linalg.norm(axis)
            mine = sub[owner == a]
            if len(mine) < 20:
                continue
            drawn_end = np.quantile(uv[inside & (self.side == a)] @ axis, TIP_Q)
            mask_end = np.quantile(mine @ axis, TIP_Q)
            out.append(float((mask_end - drawn_end) * scale))
        return out

    def mount(self, camera: str, fit: Fit) -> list[float]:
        """`camera`'s corrected mount `[x, y, z, qw, qx, qy, qz]` on the link."""

        r0, t0 = self.starts[camera]
        turn = fit.rotation @ self.bias
        return sil.pose_of(turn @ r0, turn @ t0 + fit.shift)


def along_arm(tips: list[float], o: Options) -> dict[str, float]:
    """The along-arm gate's values (Options.tip_px): the median offset less `tip_bias`
    (magnitude; inf without any judged arm-frame) and the share beyond `tip_far`."""

    a = np.asarray(tips) - o.tip_bias
    if not len(a):
        return {"median": math.inf, "far": 1.0, "count": 0}
    far = float(np.mean(np.abs(a) > o.tip_far))
    return {"median": float(abs(np.median(a))), "far": far, "count": len(a)}


def rotation_vector(r: np.ndarray) -> np.ndarray:
    """The rotation vector (axis × angle, rad) of a rotation matrix."""

    c = float(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if math.pi - th < 1e-6:  # a half turn: the axis from the symmetric part
        k = np.sqrt(np.clip((np.diag(r) + 1) / 2, 0, None))
        return k * th
    return v / (2 * math.sin(th)) * th


def angle(a: np.ndarray, b: np.ndarray) -> float:
    """The angle (deg) between two rotations."""

    c = float(np.clip((np.trace(a.T @ b) - 1) / 2, -1.0, 1.0))
    return math.degrees(math.acos(c))


def write(root: Path, o: Options, rows: list[dict], turns: bool = True) -> None:
    """The rows into the episodes table: every camera of `o.cameras` gets the row's mount where
    kept, `sil_loss.<camera>` on each (`setup_episode_silhouette.write`)."""

    for name in o.cameras:
        mine = [
            {
                "episode": r["episode"],
                "loss": r["loss"],
                "pose": None if r["pose"] is None else r["poses"][name],
                **({"check_px": r["check_px"]} if "check_px" in r else {}),
            }
            for r in rows
        ]
        sil.write(root, name, mine)
        if o.turns > 0:
            keys = {r["episode"]: r.get("turns") if r["pose"] and turns else None for r in rows}
            write_turns(root, name, keys)


def write_turns(root: Path, camera: str, turns: dict[int, list[list[float]] | None]) -> None:
    """The episodes' keyframes into the camera's rows of the episodes table (`turns`: flat
    frame, rotation vector, ...; null where not kept), after `setup_episode_silhouette.write`
    added the rows."""

    from r4r.data.priors import episode_table_lock, episode_table_path

    path = episode_table_path(root)
    if not turns:  # nothing kept to key (a masks-only pass writes no rows and no table)
        return
    with episode_table_lock(path):
        if path.exists():
            _write_turns(path, camera, turns)


def _write_turns(path: Path, camera: str, turns: dict[int, list[list[float]] | None]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    old = table["turns"].to_pylist() if "turns" in table.column_names else [None] * len(table)
    values = [
        ([v for k in turns[e] for v in k] if turns[e] else None)
        if c == camera and e in turns
        else v
        for e, c, v in zip(
            table["episode"].to_pylist(), table["camera"].to_pylist(), old, strict=True
        )
    ]
    array = pa.array(values, pa.list_(pa.float64()))
    if "turns" in table.column_names:
        table = table.set_column(table.column_names.index("turns"), "turns", array)
    else:
        table = table.append_column("turns", array)
    tmp = path.with_suffix(f".parquet.{os.getpid()}.tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)
