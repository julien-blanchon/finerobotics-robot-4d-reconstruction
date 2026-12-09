"""`r4r`: one subcommand per tool and pipeline stage.

Datasets are named by their delivery root, absolute or relative to `DELIVERY`
(e.g. `agibot-world/datasets/g2-cohort-01`).
"""

from __future__ import annotations

import dataclasses
import errno
import functools
import os
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import tyro

if TYPE_CHECKING:
    from collections.abc import Callable

    import pyarrow as pa
    from torch import Tensor

    from r4r.checks.parts import Correction, PartModel, PartsConfig
    from r4r.checks.scene import Scene
    from r4r.data.episode import CameraStream, Episode
    from r4r.data.priors import CameraPrior, DatasetPriors, JsonObject
    from r4r.matching import RoMaV2
    from r4r.rago.calibrate import FitConfig
    from r4r.rago.lens import Lens
    from r4r.rago.rig import KinematicFreedom
    from r4r.rago.robot import BodyMount, CameraMount, Robot
    from r4r.rago.stages import RigConfig, RigEpisode, RigFit
    from r4r.rago.transfer import Reference
    from r4r.types import Mat3x3, Mat4x4
    from r4r.viz.overlay import SavedSolution, Solution

DELIVERY = Path("/e/data1/datasets/playground/mmlaion/guybrush/delivery")


def dataset_root(name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else DELIVERY / path


def pinhole_guess(focal: float, aspect: float, width: int, height: int) -> list[list[float]]:
    """`K = [[f, 0, (W − 1)/2], [0, a·f, (H − 1)/2], [0, 0, 1]]`: a focal guess `f` (pixels),
    pixel aspect `a = fy / fx`, the principal point at the image centre."""

    return [[focal, 0, (width - 1) / 2], [0, focal * aspect, (height - 1) / 2], [0, 0, 1]]


# Ranges written for a fitted mount without a measured spread (m, deg): indicative
INDICATIVE_RANGES = (0.005, 1.0)


def range_fields(metres: float, degrees: float) -> dict[str, float]:
    """Priors ranges for a fitted pose from the spread of independent fits, floored at 2 mm
    and 0.2 deg (what a fit can resolve)."""

    return {
        "position_range": round(max(metres, 0.002), 4),
        "orientation_range_deg": round(max(degrees, 0.2), 3),
    }


def pose_fields(pose: Tensor[[*Mat4x4]]) -> dict[str, list[float]]:
    """A pose as priors fields: `position` (m) and `orientation` (quaternion w, x, y, z)."""

    from r4r.geometry import se3

    return {
        "position": [round(v, 5) for v in pose[:3, 3].tolist()],
        "orientation": [round(v, 6) for v in se3.matrix_to_quaternion(pose[:3, :3]).tolist()],
    }


@dataclass(frozen=True, slots=True)
class Inspect:
    """Cameras, joint mapping and how the robot's bodies move in one episode."""

    dataset: tyro.conf.Positional[str]
    episode: int = 0
    stride: int = 1

    def run(self) -> None:
        from r4r.data.lerobot import load_episode
        from r4r.inspect import inspect_episode

        root = dataset_root(self.dataset)
        episode = load_episode(root, self.episode, self.stride, decode=())
        print(inspect_episode(episode, root).text())


@dataclass(frozen=True, slots=True)
class Links:
    """Evidence about which body each camera rides on (still share, rotation residuals)."""

    dataset: tyro.conf.Positional[str]
    episode: int = 0
    cameras: tuple[str, ...] = ()  # default: all
    # Focal length guess in pixels (searched ×0.2..1.5); default 0.7 × image width
    focal: float | None = None
    top: int = 4

    def run(self) -> None:
        import torch

        from r4r.data.lerobot import load_episode
        from r4r.rago.kinematics import forward_kinematics
        from r4r.rago.klt import KLTConfig, require_tracks, track_video
        from r4r.rago.links import body_evidence
        from r4r.rago.robot import load_robot, qpos_from_state

        root = dataset_root(self.dataset)
        episode = load_episode(root, self.episode, decode=self.cameras or None)
        robot = load_robot(episode.robot).to("cpu", torch.float64)
        world_from_body = forward_kinematics(
            robot, qpos_from_state(robot, episode.state, episode.joints)
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for camera in episode.cameras:
            if self.cameras and camera.name not in self.cameras:
                continue
            height, width = camera.frames.shape[-2:]
            focal = self.focal or 0.7 * width
            k = torch.tensor(
                pinhole_guess(focal, 1.0, width, height), dtype=torch.float64, device=device
            )
            found = track_video(camera.frames, KLTConfig())
            require_tracks(found.track, camera.name, self.episode)
            evidence = body_evidence(found, world_from_body, k)
            groups = "; ".join(
                f"{residual:.2f}° "
                + ", ".join(robot.body_names[b] for b in group[:3])
                + (f" (+{len(group) - 3})" if len(group) > 3 else "")
                for group, residual in zip(
                    evidence.groups[: self.top], evidence.residual, strict=False
                )
            )
            declared = (
                f"declared {'moving' if camera.moving else 'static'} on {camera.mount or '?'}"
            )
            print(f"{camera.name}: still share {evidence.still_share:.2f} ({declared})\n  {groups}")


@dataclass(frozen=True, slots=True)
class Fit:
    """Fit a moving camera's body (among candidates), mount and focal length.

    Several episodes are one setup: fitted one by one, their consensus kept, then pooled.
    """

    dataset: tyro.conf.Positional[str]
    camera: tyro.conf.Positional[str]
    episodes: tuple[int, ...] = (0,)
    # Candidate bodies (default: the camera's prior or declared link)
    bodies: tuple[str, ...] = ()
    # Focal length guess in pixels when the priors give none (searched ×0.2..1.5);
    # default 0.7 × image width
    focal: float | None = None
    # Video/joint-state offsets to test (frames), on top of the priors' state_shift
    shifts: tuple[int, ...] = (0,)
    # Episodes agreeing within (metres, degrees) of the consensus are pooled; large values
    # pool every episode
    agreement: tuple[float, float] | None = None
    # Store the result in the camera's priors (mount, focal, ranges from episode agreement)
    write: bool = False

    def _config(self) -> FitConfig:
        import math
        from dataclasses import replace

        from r4r.rago.calibrate import FitConfig

        config = replace(FitConfig(), shifts=self.shifts)
        if self.agreement is not None:
            config = replace(config, agreement=(self.agreement[0], math.radians(self.agreement[1])))
        return config

    def run(self) -> None:
        import math

        import torch

        from r4r.data.lerobot import load_episode
        from r4r.data.priors import write_camera
        from r4r.geometry import se3
        from r4r.rago.calibrate import (
            MountFit,
            fit_moving_camera,
            fit_setup,
            refine,
            video_tracks,
            without_lost_frames,
        )
        from r4r.rago.klt import require_tracks
        from r4r.rago.lens import lens_from_priors
        from r4r.rago.robot import CameraMount, body_mounts, load_robot, qpos_from_state

        root = dataset_root(self.dataset)
        loaded = [load_episode(root, e, decode=(self.camera,)) for e in self.episodes]
        stream = next(c for c in loaded[0].cameras if c.name == self.camera)
        bodies = self.bodies or ((stream.mount,) if stream.mount else ())
        assert bodies, f"{self.camera}: no candidate body (give --bodies)"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        mount = CameraMount.from_prior(self.camera, stream.prior, bodies[0], moving=True)
        free = body_mounts(loaded[0].priors)
        robot = load_robot(loaded[0].robot, cameras=(mount,), bodies=free).to(device, torch.float64)
        height, width = stream.frames.shape[-2:]
        focal = stream.prior.focal or self.focal or 0.7 * width
        k = torch.tensor(
            pinhole_guess(focal, stream.prior.aspect, width, height),
            dtype=torch.float64,
            device=device,
        )
        if stream.intrinsics is not None:  # known for this episode (per-episode table)
            k = stream.intrinsics.to(device)
        config = self._config()
        lens = lens_from_priors((stream.prior,), k)
        episodes = []
        for number, e in zip(self.episodes, loaded, strict=True):
            frames = next(c for c in e.cameras if c.name == self.camera).frames
            qpos = qpos_from_state(robot, e.state.to(device), e.joints)
            tracks = video_tracks(frames, k, config.klt, lens=lens)
            qpos, tracks = without_lost_frames(qpos, tracks)
            require_tracks(tracks.track, self.camera, number)
            episodes.append((qpos, tracks))
        ids = tuple(robot.body(b) for b in bodies)
        focal_range = stream.prior.focal_range if stream.prior.focal else None
        if stream.intrinsics is not None:
            focal_range = 0.0

        def describe(fit: MountFit) -> str:
            t = [round(v, 4) for v in fit.body_from_camera[:3, 3].tolist()]
            axis = [round(v, 3) for v in fit.body_from_camera[:3, 2].tolist()]
            quat = [
                round(v, 4) for v in se3.matrix_to_quaternion(fit.body_from_camera[:3, :3]).tolist()
            ]
            return (
                f"on {robot.body_names[fit.body]}: position {t} m, optical axis {axis}, "
                f"quaternion {quat}, focal {float(fit.intrinsics[0, 0]):.1f} px; "
                f"score {fit.score:.3f}, median {fit.median_error:.2f} px, "
                f"inliers {fit.inlier_fraction:.0%}"
            )

        spread = INDICATIVE_RANGES
        if mount.body_from_camera is not None:
            # Known mount (priors): refine within its ranges, no search
            start = robot.body_from_camera[robot.camera(self.camera)]
            body = robot.camera_body[robot.camera(self.camera)]
            fit = refine(robot, episodes, self.camera, body, start, k, config, k[0, 0], focal_range)
        elif len(episodes) == 1:
            fit = fit_moving_camera(robot, episodes, self.camera, ids, k, config, focal_range)
            for b, score in zip(bodies, fit.body_scores.tolist(), strict=True):
                print(f"  search score on {b}: {score:.3f}")
        else:
            setup = fit_setup(robot, episodes, self.camera, ids, k, config, focal_range)
            for e, single, agree in zip(
                self.episodes, setup.episodes, setup.agree.tolist(), strict=True
            ):
                print(f"  episode {e} {'agrees' if agree else 'DISAGREES'}: {describe(single)}")
            fit = setup.fit
            deviation = [
                se3.inverse(fit.body_from_camera) @ single.body_from_camera
                for single, agree in zip(setup.episodes, setup.agree.tolist(), strict=True)
                if agree and single.body == fit.body
            ]
            if len(deviation) > 1:
                d = torch.stack(deviation)
                spread = (
                    float(d[:, :3, 3].norm(dim=-1).max()),
                    math.degrees(float(se3.so3_log(d[:, :3, :3]).norm(dim=-1).max())),
                )
        print(f"{self.camera} {describe(fit)}")
        if len(self.shifts) > 1:
            scores = ", ".join(
                f"{s:+d}: {v:.3f}"
                for s, v in zip(self.shifts, fit.shift_scores.tolist(), strict=True)
            )
            print(
                f"  state shift scores ({scores}): best {fit.shift:+d} -> set state_shift in priors"
            )
        if self.write:
            values = {
                "mount": "moving",
                "link": robot.body_names[fit.body],
                **pose_fields(fit.body_from_camera.cpu()),
                **range_fields(*spread),
                "focal": round(float(fit.intrinsics[0, 0]), 2),
                "focal_range": focal_range if focal_range is not None else 0.0,
                **distortion_values(fit.lens, 0, stream.prior),
                "fitted": {
                    "episodes": list(self.episodes),
                    "median_px": round(fit.median_error, 3),
                    "score": round(fit.score, 4),
                },
            }
            refusal = write_refusal(fit.median_error)
            print(
                f"not written: {refusal}"
                if refusal
                else f"wrote {write_camera(root, self.camera, values, *write_target(loaded))}"
            )


def focal_ranges(streams: tuple[CameraStream[int, int, int], ...]) -> tuple[float, ...]:
    """Per camera, how far the bundles may refine a focal the priors give (relative std): its
    `focal_range`; 0 (held) for focals recorded per episode or given without a range."""

    return tuple(
        0.0 if c.intrinsics is not None else float(c.prior.focal_range or 0.0) for c in streams
    )


def write_refusal(median_error: float) -> str | None:
    """Why a fitted mount must not be written to the priors (None: it may be). A NaN median
    means no reprojection measured the fit (e.g. a head camera still on the parked spans the
    search uses): writing would store an unchecked mount with tightened ranges."""

    import math

    if not math.isfinite(median_error):
        return "no reprojection error measured (median NaN): the mount is not determined"
    return None


@dataclass(frozen=True, slots=True)
class _RigInputs:
    root: Path
    loaded: list[Episode[int, int]]
    streams: tuple[CameraStream[int, int, int], ...]
    names: tuple[str, ...]
    robot: Robot[int, int, int]
    device: str
    intrinsics: Tensor[[int, *Mat3x3]]
    episodes: list[RigEpisode]
    known_focal: tuple[bool, ...]
    known_mount: tuple[bool, ...]
    lens: Lens | None


def rig_config(
    every: int,
    groups: int,
    kinematic: KinematicFreedom | None,
    ranges: tuple[float, ...] | None,
    picks_weight: float = 10.0,
) -> RigConfig:
    """`r4r rig`'s stage settings: RoMa links every `every` timesteps, `groups` agreement
    groups, the kinematic freedom and focal ranges, and the picks' weight in the bundles."""

    from dataclasses import replace

    from r4r.rago.stages import RigConfig

    config = RigConfig()
    return replace(
        config,
        link_every=every,
        groups=groups,
        kinematic=kinematic,
        focal_ranges=ranges,
        bundle=replace(config.bundle, keypoint_weight=picks_weight),
    )


def _prepare_rig(
    dataset: str,
    numbers: tuple[int, ...],
    stride: int,
    focal: float,
    decode: tuple[str, ...] | None = None,
    device: str | None = None,
    picks: Path | None = None,
) -> _RigInputs:
    """Load episodes of one station and build what `calibrate_rig` needs from the priors (and
    robot keypoints from a `picks` file, if given).

    `decode`: the cameras whose frames are read (None: all); `device`: default CUDA if any.
    """

    import torch

    from r4r.data.lerobot import load_episode
    from r4r.data.priors import read_picks
    from r4r.rago.keypoints import picked
    from r4r.rago.kinematics import corrected_qpos
    from r4r.rago.lens import lens_from_priors
    from r4r.rago.robot import CameraMount, body_mounts, qpos_from_state
    from r4r.rago.stages import RigEpisode

    root = dataset_root(dataset)
    loaded = [load_episode(root, e, stride=stride, decode=decode) for e in numbers]
    streams = loaded[0].cameras
    names = tuple(c.name for c in streams)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    mounts = tuple(CameraMount.from_prior(c.name, c.prior, c.mount, c.moving) for c in streams)
    if len({tuple(sorted(e.priors.bodies.items())) for e in loaded}) > 1:
        raise SystemExit(
            "episodes have different root corrections (episodes table `root.<body>`): one "
            "robot per rig (pick episodes that share them)"
        )
    bodies = body_mounts(loaded[0].priors)
    robot = _robot(loaded[0].robot, mounts, bodies).to(device, torch.float64)
    groups = {e.priors.group for e in loaded}
    if len(groups) > 1:
        raise SystemExit(
            f"episodes come from several priors groups {sorted(map(str, groups))}: each group "
            "has its own robot and cameras (pick episodes of one)"
        )
    stations = {e.station for e in loaded}
    if len(stations) > 1:
        raise SystemExit(
            f"episodes come from several stations {sorted(map(str, stations))}: a rig is "
            "calibrated per station (pick episodes of one)"
        )
    for name in names:
        own = {e.camera_stations.get(name) for e in loaded}
        if len(own) > 1:
            raise SystemExit(
                f"episodes come from several {name} stations {sorted(map(str, own))}: a rig "
                "is calibrated per station (pick episodes of one)"
            )
    k = []
    for c in streams:
        height, width = c.size
        if c.intrinsics is not None:  # known for this episode (per-episode table)
            k.append(c.intrinsics.tolist())
            continue
        k.append(pinhole_guess(c.prior.focal or focal * width, c.prior.aspect, width, height))
    intrinsics = torch.tensor(k, dtype=torch.float64, device=device)
    points, clicks = loaded[0].priors.robot_points, ()
    if picks is not None:
        named, clicks = read_picks(picks)
        points = {**points, **named}
    keypoints = [
        picked([p for p in clicks if p.episode == number], points, robot, names, stride)
        for number in numbers
    ]
    # Each episode's fitted kinematics: the priors' joint and time offsets, plus its own joint
    # offsets (episodes table `offset.<joint>`, already added to its priors)
    fitted = [e.priors.kinematics for e in loaded]
    episodes = [
        RigEpisode(
            corrected_qpos(
                robot,
                qpos_from_state(robot, e.state.to(device), e.joints),
                {} if k is None else k.offsets,
                0.0 if k is None else k.time_offset / stride,
                {} if k is None else {g: v / stride for g, v in k.joint_time_offsets.items()},
            ),
            {c.name: c.frames for c in e.cameras if c.name in names},
            None if e.base_motion is None else e.base_motion.to(device),
            {c.name: c.pose.to(device) for c in e.cameras if c.pose is not None},
            {
                c.name: c.intrinsics.to(device)
                for c in e.cameras
                if c.name in names and c.intrinsics is not None
            },
            None if found is None else found.to(intrinsics),
            {
                c.name: tuple((f / stride, *v) for f, *v in c.turns)
                for c in e.cameras
                if c.name in names and c.turns
            },
            {
                c.name: c.pose_shift
                for c in e.cameras
                if c.name in names and c.pose_shift
            },
        )
        for e, found, k in zip(loaded, keypoints, fitted, strict=True)
    ]
    return _RigInputs(
        root=root,
        loaded=loaded,
        streams=streams,
        names=names,
        robot=robot,
        device=device,
        intrinsics=intrinsics,
        episodes=episodes,
        known_focal=tuple(c.intrinsics is not None or c.prior.focal is not None for c in streams),
        known_mount=tuple(m.body_from_camera is not None for m in mounts),
        lens=lens_from_priors([c.prior for c in streams], intrinsics),
    )


@functools.cache
def _robot(
    path: Path, mounts: tuple[CameraMount, ...], bodies: tuple[BodyMount, ...]
) -> Robot[int, int, int]:
    """A description compiled once per process for each set of camera and body mounts."""

    from r4r.rago.robot import load_robot

    return load_robot(path, cameras=mounts, bodies=bodies)


@dataclass(frozen=True, slots=True)
class Rig:
    """Calibrate a whole rig in stages: moving mounts, then free bodies (arm bases) and static
    cameras over pooled episodes, checked by agreement between groups of episodes.

    Cameras, links, focals and free bodies come from the priors (see
    docs/dataset-onboarding.md, step 4).
    """

    dataset: tyro.conf.Positional[str]
    episodes: tuple[int, ...] = (0, 1, 2, 3)
    # Groups for the agreement check (episodes dealt round-robin)
    groups: int = 2
    # Frame stride when decoding (1: every frame)
    stride: int = 1
    # RoMa links between cameras every this many (strided) timesteps
    every: int = 10
    # Focal guess (× image width) for cameras the priors give none
    focal: float = 0.7
    # Store fitted mounts and focals in the camera priors
    write: bool = False
    # Save the whole solution (per-timestep camera and body poses, intrinsics) to this file,
    # e.g. for `research/overlay_video.py`
    save: Path | None = None
    # Robot points clicked in a few frames (`r4r.data.priors.read_picks`): they start and pin
    # cameras the scene cannot (a static-only rig, a head camera, a wrist seeing the other arm)
    picks: Path | None = None
    # Weight of a pick relative to a track observation in the bundles: a handful of picks
    # against ~10^5 track residuals barely moves the solve at the default (robomind2 ark)
    picks_weight: float = 10.0

    def run(self) -> None:
        from dataclasses import replace

        import torch

        from r4r.matching import RoMaV2
        from r4r.rago.stages import calibrate_rig, spread

        rig = _prepare_rig(self.dataset, self.episodes, self.stride, self.focal, picks=self.picks)
        loaded, streams, names, robot = rig.loaded, rig.streams, rig.names, rig.robot
        model = RoMaV2.from_checkpoint(device=rig.device)
        config = replace(
            rig_config(
                self.every,
                self.groups,
                kinematic_freedom(loaded[0].priors, robot, self.stride),
                focal_ranges(streams),
                self.picks_weight,
            ),
            refined=frozenset(c.name for c in streams if c.moving and c.prior.refine),
        )
        fit = calibrate_rig(
            robot,
            rig.episodes,
            names,
            rig.intrinsics,
            rig.known_focal,
            rig.known_mount,
            model,
            config,
            rig.lens,
        )

        free = sorted(robot.free_bodies, key=robot.body)
        disagreement = spread(fit.group_corrections)
        _print_rig(fit, streams, robot, self.episodes, free, disagreement)
        if config.kinematic is not None:
            _print_kinematics(fit, robot, self.stride)
        if self.save is not None:
            solution: SavedSolution = {
                "dataset": self.dataset,
                "episodes": list(self.episodes),
                "stride": self.stride,
                "names": names,
                "lengths": [len(e.qpos) for e in rig.episodes],
                "intrinsics": fit.intrinsics.cpu(),
                "episode_intrinsics": fit.episode_intrinsics.detach().cpu(),
                "world_from_body": fit.world_from_body.detach().float().cpu(),
                "mounts_at": fit.mounts_at.detach().cpu(),
                "camera_body": [robot.camera_body[robot.camera(n)] for n in names],
                "median_error": fit.median_error,
            }
            if fit.lens is not None:
                solution["distortion"] = fit.lens.distortion.detach().cpu()
                solution["fisheye"] = fit.lens.fisheye.cpu()
            torch.save(solution, self.save)
            print(f"saved {self.save}")
        if self.write:
            _write_rig(fit, rig, free, disagreement, self.episodes, self.groups)
            if config.kinematic is not None:
                _write_kinematics(fit, rig, self.stride, self.episodes)


def _write_rig(
    fit: RigFit,
    rig: _RigInputs,
    free: list[str],
    disagreement: list[tuple[float, float]],
    episodes: tuple[int, ...],
    groups: int,
) -> None:
    """Store a rig's fitted focals, lenses, static poses, unknown mounts and dataset-scope body
    corrections in the priors, noting the `episodes` and agreement `groups` they come from."""

    import torch

    from r4r.data.priors import load_episode_record, write_body, write_camera
    from r4r.geometry import se3

    records = [load_episode_record(rig.root, e) for e in episodes]
    own = [
        e
        for e, r in zip(episodes, records, strict=True)
        if r is not None and (r.joint_offsets or r.body_corrections)
    ]
    if own:  # their priors include their own values: those would leak into the shared ones
        raise SystemExit(
            f"episodes {own} have their own joint offsets or root corrections (episodes table "
            "`offset.<joint>`, `root.<body>`): rig --write would add them to the shared "
            "priors; pick episodes without"
        )
    robot, streams = rig.robot, rig.streams
    target = write_target(rig.loaded)
    for c, stream in enumerate(streams):
        values: dict[str, object] = {
            "focal": round(float(fit.intrinsics[c, 0, 0]), 2),
            "focal_range": stream.prior.focal_range if rig.known_focal[c] else 0.0,
            **distortion_values(fit.lens, c, stream.prior),
        }
        if _focal_varies(fit, c):  # recorded per episode: no single focal to write
            del values["focal"], values["focal_range"]
        prior = robot.free_cameras.get(stream.name)
        if not stream.moving and prior is not None and prior.scope == "dataset":
            # A static camera fixed for the dataset: its pose in the base frame
            known = stream.prior.position is not None
            values |= {
                "mount": "static",
                **pose_fields(fit.camera_poses[0, c].cpu()),
                "position_range": stream.prior.position_range if known else 0.02,
                "orientation_range_deg": stream.prior.orientation_range_deg if known else 2.0,
            }
        if stream.moving and not rig.known_mount[c]:
            values |= {
                "mount": "moving",
                "link": robot.body_names[robot.camera_body[robot.camera(stream.name)]],
                **pose_fields(fit.mounts[c].cpu()),
                # No per-group mounts to measure a spread from: the indicative ranges
                **range_fields(*INDICATIVE_RANGES),
            }
        elif stream.moving and stream.prior.refine:  # a known mount the bundles refined
            values |= {"mount": "moving", **pose_fields(fit.mounts[c].cpu())}
        own = rig.loaded[0].camera_stations.get(stream.name)  # one per rig (`_prepare_rig`)
        where = target if own is None else (own, None)
        print(f"wrote {write_camera(rig.root, stream.name, values, *where)}")
    checked = len(fit.group_corrections) > 1
    for b, (name, (cm, deg)) in enumerate(zip(free, disagreement, strict=True)):
        if robot.free_bodies[name].scope != "dataset":
            continue
        prior = rig.loaded[0].priors.bodies[name]
        # The range left: how much independent groups disagree; without two groups to compare,
        # the priors' ranges stand
        ranges = (
            range_fields(cm / 100, deg)
            if checked
            else {
                "position_range": prior.position_range,
                "orientation_range_deg": prior.orientation_range_deg,
            }
        )
        # The rig started from the priors' correction (its kinematics apply it): the bundle's
        # correction is on top of it, so the whole correction is their composition
        correction = fit.body_corrections[b].cpu()
        if prior.position is not None and prior.orientation is not None:
            start = se3.from_rotation_translation(
                se3.quaternion_to_matrix(torch.tensor(prior.orientation, dtype=correction.dtype)),
                torch.tensor(prior.position, dtype=correction.dtype),
            )
            correction = start @ correction
        body = {
            **pose_fields(correction),
            **ranges,
            "fitted": {"episodes": list(episodes), "groups": groups},
        }
        print(f"wrote {write_body(rig.root, name, body, *target)}")
    _write_odometry(fit, rig, episodes)


def _write_kinematics(fit: RigFit, rig: _RigInputs, stride: int, episodes: tuple[int, ...]) -> None:
    """Store the bundle's joint and time offsets in the priors (`kinematics.offsets`,
    `time_offset`), on top of those already applied to the episodes' joint positions."""

    import json

    from r4r.data.priors import priors_path

    # (`_write_rig`, run first, refuses episodes with their own offsets or root corrections)
    spec = rig.loaded[0].priors.kinematics
    assert spec is not None
    offsets = dict(spec.offsets)
    for j, name in enumerate(rig.robot.joint_names):
        value = float(fit.joint_offset[j])
        if value:
            offsets[name] = round(offsets.get(name, 0.0) + value, 6)
    path = priors_path(rig.root)
    raw = json.loads(path.read_text())
    target = kinematics_target(raw, rig.loaded[0].priors.group, station_of(rig.loaded))
    target["kinematics"] |= {
        "offsets": offsets,
        "time_offset": round(spec.time_offset + fit.time_offset * stride, 4),
        "fitted": {"episodes": list(episodes)},
    }
    path.write_text(json.dumps(raw, indent=2) + "\n")
    print(f"wrote {path}")


def kinematics_target(raw: JsonObject, group: str | None, station: str | None = None) -> JsonObject:
    """The raw priors block whose `kinematics` a rig's fit goes into: the episodes' station's
    when the priors have `stations` (only the fitted `offsets` and `time_offset`, set on top of
    the dataset's stds), else the dataset's, or a priors group's (a dataset mixing robots),
    started from the dataset's when the group has none (either may be absent)."""

    if station is not None and "stations" in raw:
        target = raw["stations"].setdefault(str(station), {})
        target.setdefault("kinematics", {})
        return target
    if group is None:
        raw.setdefault("kinematics", {})
        return raw
    target = raw["groups"][group]
    target["kinematics"] = dict(target.get("kinematics") or raw.get("kinematics", {}))
    return target


def _write_odometry(fit: RigFit, rig: _RigInputs, episodes: tuple[int, ...]) -> None:
    """Fit the recorded base motion's dataset-level correction to the bundle's free base
    (`odometry.fit_gain`) and store it, on top of any correction already applied."""

    from r4r.data.priors import write_odometry_correction
    from r4r.rago.odometry import fit_gain
    from r4r.rago.stages import solved_base_motion

    spec = rig.loaded[0].priors.base_odometry
    if spec is None:
        return
    solved = solved_base_motion(rig.robot, rig.episodes, fit.world_from_body.detach())
    if not solved:
        return
    motions = [e.base_motion for e in rig.episodes if e.base_motion is not None]
    gain = fit_gain([m.cpu() for m in motions], [s.cpu() for s in solved], 1 / rig.loaded[0].fps)
    if spec.correction is not None:
        gain = spec.correction.then(gain)
    values = {
        "scale": round(gain.scale, 5),
        "heading_gain": round(gain.heading_gain, 5),
        "yaw_rate": round(gain.yaw_rate, 6),
        "fitted": {"episodes": list(episodes)},
    }
    print(f"wrote {write_odometry_correction(rig.root, values)}")


def _focal_varies(fit: RigFit, camera: int) -> bool:
    """Whether the camera's intrinsics differ between the solved episodes."""

    k = fit.episode_intrinsics[:, camera]
    return bool((k != k[:1]).any())


def station_of(loaded: list[Episode[int, int]]) -> str | None:
    """Where fitted values go: the station all the episodes share (the episodes table's
    `station`), else the dataset level (None: no station, or episodes of several, e.g. a wrist
    mount fitted across setups). The first station written starts the priors' `stations`."""

    stations = {e.station for e in loaded}
    return stations.pop() if len(stations) == 1 else None


def write_target(loaded: list[Episode[int, int]]) -> tuple[str | None, str | None]:
    """Where fitted values go, as (station, group): the episodes' station (`station_of`), else
    their priors group (a dataset mixing robots), else the dataset level."""

    station = station_of(loaded)
    return station, None if station is not None else loaded[0].priors.group


def distortion_values(
    lens: Lens | None, camera: int, prior: CameraPrior
) -> dict[str, list[float] | float]:
    """Priors fields of a camera's fitted distortion (none for an ideal pinhole): held from
    now on unless its prior gave the coefficients with a range."""

    if lens is None or not (bool(lens.fisheye[camera]) or bool(lens.distortion[camera].any())):
        return {}
    size = 4 if bool(lens.fisheye[camera]) else 3
    known = prior.distortion is not None
    return {
        "distortion": [round(v, 6) for v in lens.distortion[camera, :size].tolist()],
        "distortion_range": (prior.distortion_range or 0.0) if known else 0.0,
    }


def kinematic_freedom(
    priors: DatasetPriors, robot: Robot[int, int, int], stride: int
) -> KinematicFreedom | None:
    """The priors' `kinematics` block as a `KinematicFreedom` for `robot` (None if absent):
    hinge offsets in degrees, slide offsets in millimetres, the time offset in frames at the
    dataset's rate (converted to strided timesteps)."""

    import math

    from r4r.rago.rig import KinematicFreedom
    from r4r.rago.robot import HINGE

    spec = priors.kinematics
    if spec is None:
        return None
    only = set(robot.joint_names if spec.joints is None else spec.joints)
    unknown = only - set(robot.joint_names)
    if unknown:
        raise ValueError(f"priors kinematics.joints: {sorted(unknown)} are not robot joints")
    stds = []
    for name, kind in zip(robot.joint_names, robot.joint_kind, strict=True):
        if name not in only:
            stds.append(0.0)
        elif kind == HINGE:
            stds.append(math.radians(spec.joint_offset_deg))
        else:
            stds.append(spec.joint_offset_mm / 1000)
    return KinematicFreedom(joint_std=tuple(stds), time_std=spec.time_offset_frames / stride)


def _print_kinematics(fit: RigFit, robot: Robot[int, int, int], stride: int) -> None:
    """Fitted joint and time offsets, with each group's value (their spread is the check)."""

    import math

    from r4r.rago.robot import HINGE

    groups = fit.group_time_offsets
    print(
        f"time offset: {fit.time_offset * stride:+.2f} frames (groups "
        + ", ".join(f"{t * stride:+.2f}" for t in groups)
        + ") on top of state_shift"
    )
    for j, name in enumerate(robot.joint_names):
        value = float(fit.joint_offset[j])
        if value == 0.0:
            continue
        scale, unit = (math.degrees(1), "deg") if robot.joint_kind[j] == HINGE else (1000, "mm")
        each = ", ".join(f"{float(g[j]) * scale:+.2f}" for g in fit.group_joint_offsets)
        print(f"joint offset {name}: {value * scale:+.2f} {unit} (groups {each})")


def _print_rig(
    fit: RigFit,
    streams: tuple[CameraStream[int, int, int], ...],
    robot: Robot[int, int, int],
    episodes: tuple[int, ...],
    free: list[str],
    disagreement: list[tuple[float, float]],
) -> None:
    """What `r4r rig` found, per camera, mobile-base episode and free body."""

    import math

    from r4r.geometry import se3

    if math.isnan(fit.median_error):
        print("no track constrains the rig (a static-only rig is placed by robot keypoints)")
    else:
        print(f"median {fit.median_error:.2f} px, inliers {fit.inlier_fraction:.0%}")
    if not math.isnan(fit.keypoint_error):
        print(f"robot keypoints: median {fit.keypoint_error:.2f} px")
    for c, agree in enumerate(fit.mount_agreement):
        if agree is not None:
            print(f"{streams[c].name}: mount search, {agree[0]}/{agree[1]} episodes agree")
    for e, (median, worst, deg) in zip(episodes, fit.base_departure, strict=False):
        print(
            f"episode {e}: base departs from its record by {median:.1f} cm median, "
            f"{worst:.1f} cm / {deg:.2f} deg at most"
        )
    for c, stream in enumerate(streams):
        pose = fit.mounts[c].cpu()
        where = robot.body_names[robot.camera_body[robot.camera(stream.name)]]
        lens = distortion_values(fit.lens, c, stream.prior).get("distortion")
        focal = fit.episode_intrinsics[:, c, 0, 0]
        print(
            f"{stream.name} on {where}: position "
            f"{[round(v, 4) for v in pose[:3, 3].tolist()]} m, "
            f"focal {float(fit.intrinsics[c, 0, 0]):.1f} px"
            + (
                f" (per episode {float(focal.min()):.1f}-{float(focal.max()):.1f})"
                if _focal_varies(fit, c)
                else ""
            )
            + ("" if lens is None else f", {stream.prior.lens} distortion {lens}")
        )
    for b, (name, (cm, deg)) in enumerate(zip(free, disagreement, strict=True)):
        if robot.free_bodies[name].scope == "frame":
            continue  # held at each episode's first frame: see the departure above
        offset = fit.body_corrections[b]
        # Groups check dataset-scope bodies only (an episode-scope one differs by design)
        checked = robot.free_bodies[name].scope == "dataset" and len(fit.group_corrections) > 1
        print(
            f"{name}: correction {[round(v, 4) for v in offset[:3, 3].tolist()]} m, "
            f"{math.degrees(float(se3.so3_log(offset[:3, :3]).norm())):.2f} deg"
            + (f"; groups disagree by {cm:.1f} cm / {deg:.2f} deg" if checked else "")
        )


@dataclass(frozen=True, slots=True)
class Picks:
    """Robot keypoints of a static camera transferred from calibrated frames by RoMa v2: a picks
    file for `r4r rig --picks`, without clicks (`r4r.rago.transfer`).

    References are episodes where the camera's pose is known: recorded for the episode
    (per-episode table, pose column) or held by the priors.
    """

    dataset: tyro.conf.Positional[str]
    output: tyro.conf.Positional[Path]
    camera: str
    # Episodes to place the camera in (targets)
    episodes: tuple[int, ...]
    # Calibrated episodes to transfer from (of `reference_dataset`, default this dataset)
    references: tuple[int, ...]
    reference_dataset: str | None = None
    # Bodies whose surface is sampled (default: all but the world); leave out parts whose
    # geometry is not the real robot's (a different gripper)
    bodies: tuple[str, ...] = ()
    # Target frames per episode, spread over its joint configurations
    frames: int = 16
    # Surface points per reference frame
    points: int = 96
    # Decoding strides of the target and reference videos
    stride: int = 1
    reference_stride: int = 3
    certainty: float = 0.1
    # Forward-backward tolerance (reference pixels)
    cycle: float = 3.0
    # Reference crop margin around its points (fraction; inf: whole frames)
    margin: float = 0.5

    def run(self) -> None:
        import json

        import torch

        from r4r.data.lerobot import load_episode
        from r4r.rago.robot import body_mounts, compile_model, qpos_from_state
        from r4r.rago.transfer import TransferConfig, as_picks, spread_frames, transfer

        config = TransferConfig(
            certainty=self.certainty,
            cycle=self.cycle,
            margin=self.margin,
            frames=self.frames,
            points=self.points,
        )
        source = dataset_root(self.reference_dataset or self.dataset)
        first = load_episode(source, self.references[0], decode=())
        mounts = body_mounts(first.priors)
        robot = _robot(first.robot, (), mounts).to("cpu", torch.float64)
        model = compile_model(first.robot, None, (), mounts, visual=True)
        bodies = {robot.body(b) for b in self.bodies} or set(range(1, len(robot.body_names)))
        reference = _transfer_reference(
            source, self.references, self.camera, self.reference_stride, robot
        )
        matcher = _matcher("cuda" if torch.cuda.is_available() else "cpu")
        root = dataset_root(self.dataset)
        points, picks = {}, []
        for number in self.episodes:
            episode = load_episode(root, number, stride=self.stride, decode=(self.camera,))
            stream = next(c for c in episode.cameras if c.name == self.camera)
            qpos = qpos_from_state(robot, episode.state, episode.joints)
            chosen = spread_frames(qpos, config.frames)
            moved = transfer(
                matcher,
                model,
                robot,
                reference,
                stream.frames[chosen],
                qpos[chosen],
                bodies,
                config,
            )
            named, found = as_picks(
                moved, robot.body_names, number, self.camera, (chosen * self.stride).tolist()
            )
            points |= named
            picks += found
            print(f"episode {number}: {len(named)} points in {len(found)} of {len(chosen)} frames")
        raw = {
            "points": {n: {"body": p.body, "offset": list(p.offset)} for n, p in points.items()},
            "picks": [
                {"episode": p.episode, "camera": p.camera, "frame": p.frame, "pixels": p.pixels}
                for p in picks
            ],
        }
        self.output.write_text(json.dumps(raw))
        print(f"wrote {self.output} ({len(points)} points in {len(picks)} frames)")


def _transfer_reference(
    root: Path, numbers: tuple[int, ...], name: str, stride: int, robot: Robot[int, int, int]
) -> Reference[int, int]:
    """Frames of camera `name` in calibrated episodes: its pose recorded for the episode, else
    the priors'; its intrinsics recorded, else from the priors' focal."""

    import torch

    from r4r.data.lerobot import load_episode
    from r4r.geometry import se3
    from r4r.rago.robot import qpos_from_state
    from r4r.rago.transfer import Reference

    frames, qpos, poses, intrinsics = [], [], [], []
    for number in numbers:
        episode = load_episode(root, number, stride=stride, decode=(name,))
        stream = next(c for c in episode.cameras if c.name == name)
        prior = stream.prior
        if stream.moving or prior.distortion:
            raise SystemExit(f"{name}: references are static ideal-pinhole cameras")
        pose = stream.pose
        if pose is None and prior.position is not None and prior.orientation is not None:
            rotation = se3.quaternion_to_matrix(
                torch.tensor(prior.orientation, dtype=torch.float64)
            )
            pose = se3.from_rotation_translation(rotation, torch.tensor(prior.position).double())
        if pose is None or (stream.intrinsics is None and prior.focal is None):
            raise SystemExit(f"{name} in episode {number}: no known pose or focal to transfer from")
        height, width = stream.size
        k = stream.intrinsics
        if k is None:
            k = torch.tensor(
                pinhole_guess(prior.focal or 0.0, prior.aspect, width, height), dtype=torch.float64
            )
        steps = len(stream.frames)
        frames.append(stream.frames)
        qpos.append(qpos_from_state(robot, episode.state, episode.joints))
        poses.append(pose.double().expand(steps, 4, 4))
        intrinsics.append(k.double().expand(steps, 3, 3))
    return Reference(torch.cat(frames), torch.cat(qpos), torch.cat(poses), torch.cat(intrinsics))


@dataclass(frozen=True, slots=True)
class Sheet:
    """Contact sheet: camera frames next to the robot skeleton (top, side, front views)."""

    dataset: tyro.conf.Positional[str]
    output: tyro.conf.Positional[Path]
    episode: int = 0
    moments: int = 4

    def run(self) -> None:
        import cv2
        import torch

        from r4r.data.lerobot import load_episode
        from r4r.rago.robot import load_robot
        from r4r.viz.sheet import contact_sheet

        episode = load_episode(dataset_root(self.dataset), self.episode)
        robot = load_robot(episode.robot).to("cpu", torch.float64)
        image = contact_sheet(episode, robot, self.moments)
        cv2.imwrite(str(self.output), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(f"wrote {self.output} ({image.shape[1]}x{image.shape[0]})")


@dataclass(frozen=True, slots=True)
class Export:
    """The robot description (MJCF) with every camera whose mount the priors know placed."""

    dataset: tyro.conf.Positional[str]
    output: tyro.conf.Positional[Path]

    def run(self) -> None:
        from r4r.data.lerobot import load_episode
        from r4r.rago.robot import CameraMount, body_mounts, describe

        episode = load_episode(dataset_root(self.dataset), 0, decode=())
        mounts = tuple(
            CameraMount.from_prior(c.name, c.prior, c.mount, c.moving)
            for c in episode.cameras
            if c.prior.position is not None and c.prior.orientation is not None
        )
        self.output.write_text(describe(episode.robot, mounts, body_mounts(episode.priors)))
        print(f"wrote {self.output} ({len(mounts)} cameras placed)")


@dataclass(frozen=True, slots=True)
class Overlay:
    """The robot (description meshes, solved kinematics) drawn over every camera with a solution
    saved by `r4r rig --save`: a video (`.mp4`) of one solved episode, or a still grid (`.png`)
    of a few moments of every solved episode. The visual check of a calibration."""

    solution: tyro.conf.Positional[Path]
    output: tyro.conf.Positional[Path]
    # Video: which solved episode (index among them), every n-th timestep
    episode: int = 0
    every: int = 1
    # Still: moments per solved episode
    moments: int = 3
    height: int = 360

    def run(self) -> None:
        import cv2
        import numpy as np
        import torch

        from r4r.data.lerobot import load_episode
        from r4r.rago.robot import CameraMount, body_mounts, compile_model
        from r4r.viz.overlay import overlay_frames, write_video

        solution: SavedSolution = torch.load(self.solution, weights_only=False)
        root = dataset_root(solution["dataset"])
        names, model, rows = solution["names"], None, []
        still = self.output.suffix.lower() == ".png"
        indices = range(len(solution["episodes"])) if still else [self.episode]
        fps = 1.0
        for index in indices:
            number = solution["episodes"][index]
            episode = load_episode(root, number, stride=solution["stride"], decode=names)
            if model is None:
                mounts = tuple(
                    CameraMount.from_prior(c.name, c.prior, c.mount, c.moving)
                    for c in episode.cameras
                )
                model = compile_model(
                    episode.robot, None, mounts, body_mounts(episode.priors), visual=True
                )
            videos = {
                c.name: c.frames.permute(0, 2, 3, 1).numpy()
                for c in episode.cameras
                if c.name in names
            }
            steps = solution["lengths"][index]
            if still:
                times = np.linspace(0, steps - 1, self.moments).round().astype(int).tolist()
            else:
                times = list(range(0, steps, self.every))
            label = (
                f"{solution['dataset']}  episode {number}  fit median "
                f"{solution['median_error']:.2f} px"
            )
            frames = overlay_frames(solution, videos, model, index, times, self.height, label)
            if not still:
                fps = episode.fps / self.every
                count = write_video(frames, self.output, fps)
                print(f"wrote {self.output} ({count} frames, {fps:.1f} fps)")
                return
            rows.append(np.vstack(list(frames)))
        image = np.vstack(rows)
        cv2.imwrite(str(self.output), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(f"wrote {self.output} ({image.shape[1]}x{image.shape[0]})")


@dataclass(frozen=True, slots=True)
class Preview:
    """The robot drawn over every camera from the priors alone (no solve): the description at
    the recorded joint states, each camera where the priors (or the description) put it, with
    the priors' focal (else `--focal` × width). The agent's first tool on a new dataset: place
    cameras, check joints, signs, timing and focal by eye, then calibrate. `.png`: a grid of
    moments; `.mp4`: the episode."""

    dataset: tyro.conf.Positional[str]
    output: tyro.conf.Positional[Path]
    episode: int = 0
    moments: int = 4
    stride: int = 1
    focal: float = 0.7
    height: int = 360

    def run(self) -> None:
        import cv2
        import numpy as np
        import torch

        from r4r.data.lerobot import load_episode
        from r4r.rago.kinematics import corrected_qpos, forward_kinematics
        from r4r.rago.lens import lens_from_priors
        from r4r.rago.robot import (
            CameraMount,
            body_mounts,
            compile_model,
            load_robot,
            qpos_from_state,
        )
        from r4r.viz.overlay import overlay_frames, write_video

        episode = load_episode(dataset_root(self.dataset), self.episode, stride=self.stride)
        streams = episode.cameras
        mounts = tuple(CameraMount.from_prior(c.name, c.prior, c.mount, c.moving) for c in streams)
        bodies = body_mounts(episode.priors)
        robot = load_robot(episode.robot, cameras=mounts, bodies=bodies).to("cpu", torch.float64)
        # The priors' fitted kinematics (joint offsets, lag), as every solve applies them
        fitted = episode.priors.kinematics
        qpos = qpos_from_state(robot, episode.state, episode.joints)
        if fitted is not None:
            qpos = corrected_qpos(
                robot,
                qpos,
                fitted.offsets,
                fitted.time_offset / self.stride,
                {g: v / self.stride for g, v in fitted.joint_time_offsets.items()},
            )
        names = tuple(c.name for c in streams)
        index = [robot.camera(n) for n in names]
        k = []
        for c in streams:
            height, width = c.frames.shape[-2:]
            if c.intrinsics is not None:
                k.append(c.intrinsics.tolist())
                continue
            k.append(
                pinhole_guess(c.prior.focal or self.focal * width, c.prior.aspect, width, height)
            )
        steps = len(qpos)
        placed = robot.body_from_camera[index].clone()
        for c, stream in enumerate(streams):  # a static camera's recorded pose this episode
            if stream.pose is not None:
                placed[c] = stream.pose.to(placed)
        solution: Solution = {
            "dataset": self.dataset,
            "names": names,
            "lengths": [steps],
            "world_from_body": forward_kinematics(robot, qpos),
            "mounts_at": placed[:, None].expand(-1, steps, 4, 4),
            "camera_body": [robot.camera_body[i] for i in index],
            "intrinsics": torch.tensor(k, dtype=torch.float64),
        }
        lens = lens_from_priors([c.prior for c in streams], solution["intrinsics"])
        if lens is not None:
            solution["distortion"], solution["fisheye"] = lens.distortion, lens.fisheye
        model = compile_model(episode.robot, None, mounts, bodies, visual=True)
        videos = {c.name: c.frames.permute(0, 2, 3, 1).numpy() for c in streams}
        label = f"{self.dataset}  episode {self.episode}  PRIORS ONLY (no solve)"
        still = self.output.suffix.lower() == ".png"
        times = (
            np.linspace(0, steps - 1, self.moments).round().astype(int).tolist()
            if still
            else list(range(steps))
        )
        frames = overlay_frames(solution, videos, model, 0, times, self.height, label)
        if still:
            image = np.vstack(list(frames))
            cv2.imwrite(str(self.output), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            print(f"wrote {self.output} ({image.shape[1]}x{image.shape[0]})")
        else:
            count = write_video(frames, self.output, episode.fps)
            print(f"wrote {self.output} ({count} frames)")


@dataclass(frozen=True, slots=True)
class Focal:
    """A camera's focal length from ARROW (gen2 adapter): a draft when nothing is recorded."""

    dataset: tyro.conf.Positional[str]
    camera: tyro.conf.Positional[str]
    episodes: tuple[int, ...] = (0, 1, 2)
    # Frames per episode, spread over it
    frames: int = 64
    adapter: Path = Path("/e/scratch/reformo/blanchon1/r4r-cache/arrow_gen2.safetensors")

    def run(self) -> None:
        import torch

        from r4r.arrow.adapter import load_adapter
        from r4r.arrow.focal import self_drafted_focal
        from r4r.arrow.models.arrow import ARROW
        from r4r.data.episode import spread_steps
        from r4r.data.lerobot import load_episode

        model = ARROW.from_pretrained(device="cuda")
        encoder = load_adapter(model, self.adapter)
        root = dataset_root(self.dataset)
        estimates = []
        for e in self.episodes:
            cameras = load_episode(root, e, decode=(self.camera,)).cameras
            stream = next(c for c in cameras if c.name == self.camera)
            pick = spread_steps(len(stream.frames), self.frames)
            first, drafted = self_drafted_focal(model, encoder, stream.frames[pick])
            estimates.append(drafted)
            known = stream.intrinsics
            recorded = "" if known is None else f", recorded {float(known[0, 0]):.1f}"
            print(f"episode {e}: fx {drafted:.1f} px (no draft {first:.1f}{recorded})")
        width = int(stream.frames.shape[-1])
        pooled = float(torch.tensor(estimates).median())
        spread = (max(estimates) - min(estimates)) / pooled
        print(
            f"{self.camera}: fx {pooled:.1f} px = {pooled / width:.3f} × width {width};"
            f" spread over episodes {spread:.1%}"
        )


@dataclass(frozen=True, slots=True)
class _Routed:
    """One episode after its route (`Reconstruct.route`): camera poses `[C, T]` and body poses
    `[T, B]` in the world frame, the corrected joints, intrinsics and lens, the summary, and the
    cameras (indices) left uncalibrated (written as NaN)."""

    rig: _RigInputs
    number: int
    qpos: Tensor[[int, int]]
    poses: Tensor[[int, int, *Mat4x4]]
    world: Tensor[[int, int, *Mat4x4]]
    intrinsics: Tensor[[int, *Mat3x3]]
    lens: Lens | None
    summary: dict[str, object]
    uncalibrated: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Reconstruct:
    """Every episode with the dataset's frozen priors (after `r4r rig --write`), by the path its
    unknowns allow (`r4r.plan`): fast (every value held or recorded: the priors and forward
    kinematics, no video read), light (episode-scope unknowns fitted on a few keyframes, CPU:
    `r4r.rago.light`) or full (something never calibrated: the whole rig per episode).

    Writes `<out>/<family>/<dataset>/shard-<k>.parquet`, one per `--shard-size` episodes of the
    selection: one row per frame in the columns of docs/output-spec.md (`r4r.output`: camera
    poses, intrinsics and distortion, end effectors, base, aligned state, in the episode
    frame); per episode (schema metadata `r4r.episodes`, JSON) its route, fit check and errors,
    or the error that stopped it; the dataset's layout (`r4r.layout`: feature info). Shards
    already written are skipped. `r4r merge` turns them into a LeRobot dataset. `--plan` only
    counts the routes and estimates the cost (`r4r.plan`)."""

    dataset: tyro.conf.Positional[str]
    out: tyro.conf.Positional[Path] = Path("reconstruction")
    # Episodes to process (default: every episode of the dataset)
    episodes: tuple[int, ...] = ()
    # Episodes per output file
    shard_size: int = 1000
    # This worker's part, `i/n`: the shards k with k mod n = i (e.g. a Slurm array task)
    shard: str = "0/1"
    # Solve every episode in full, also those the priors determine
    solve: bool = False
    # The fit check on keyframes: `auto` for real (not simulated) episodes holding an
    # episode-scope camera at its record
    check: Literal["auto", "on", "off"] = "auto"
    # Count each route and estimate CPU / GPU hours, without reconstructing
    plan: bool = False
    # Episodes whose setup leaves a camera uncalibrated: `solve` the whole rig (full path), or
    # write that camera as NaN (`nan`) and the rest by their own route (an episode whose robot is
    # not calibrated, a body or the odometry, then fails with the reason: no full solve)
    uncalibrated: Literal["solve", "nan"] = "solve"
    # Every `stride`-th frame (1 for `r4r merge`: every video frame)
    stride: int = 1
    # RoMa links between cameras every this many (strided) timesteps (full path)
    every: int = 10
    # Focal guess (× image width) for cameras the priors give none (full path)
    focal: float = 0.7
    # Only these cameras (empty: all); the others are written NaN, as not calibrated (the
    # silhouette stage's check of one held camera: no other camera is decoded or solved)
    cameras: tuple[str, ...] = ()

    def run(self) -> None:
        import time

        from r4r.data.lerobot import episode_count
        from r4r.reconstruction import (limit_threads, shard_members, shard_path, shards,
                                        write_shard)  # fmt: skip

        root = dataset_root(self.dataset)
        if self.plan:
            from r4r.plan import dataset_plan, describe

            print(describe([dataset_plan(root, self.episodes or None)]))
            return
        threads = limit_threads()
        if threads is not None:
            print(f"{threads} CPU threads (set OMP_NUM_THREADS to choose)")
        selection = list(self.episodes) or list(range(episode_count(root)))
        worker, workers = (int(v) for v in self.shard.split("/"))
        if not 0 <= worker < workers:
            raise SystemExit(f"--shard {self.shard}: expected i/n with 0 <= i < n")
        target = self.out / root.parent.parent.name / root.name
        target.mkdir(parents=True, exist_ok=True)
        size = self.shard_size
        for k in shards(selection, size, worker, workers):
            path = shard_path(target, k)
            if path.exists():
                print(f"shard {k}: done, skipped ({path})")
                continue
            start = time.perf_counter()
            tables, summary, layout = [], [], None
            for number in shard_members(root, selection, k, size):
                began = time.perf_counter()
                try:
                    table, record, layout = retry_transient(lambda: self._episode(number))
                except Exception as error:  # one bad episode must not stop the others
                    record: dict[str, object] = {
                        "episode": number,
                        "error": f"{type(error).__name__}: {error}",
                    }
                    print(f"episode {number}: failed: {record['error']}")
                else:
                    tables.append(table)
                record["seconds"] = round(time.perf_counter() - began, 3)
                summary.append(record)
            write_shard(path, tables, summary, layout)
            routes = Counter(str(r.get("route", "failed")) for r in summary)
            flagged = sum(bool(r.get("flagged")) for r in summary)
            print(
                f"shard {k}: {len(summary)} episodes ({dict(routes)}, {flagged} flagged) -> "
                f"{path} ({time.perf_counter() - start:.1f} s)"
            )

    def _episode(self, number: int) -> tuple[pa.Table, dict[str, object], str]:
        """One episode's frame table, summary and the dataset's layout (JSON), by its route
        (class doc)."""

        return self._written(self.route(number))

    def _wanted(self, rig: object) -> tuple[str, ...]:
        return self.cameras or tuple(rig.names)  # type: ignore[attr-defined]

    def route(self, number: int) -> _Routed:
        """One episode solved by its route (class doc): cameras, bodies and joints per frame,
        before they are written as a table (`r4r show` draws them)."""

        import torch

        from r4r.data.lerobot import simulated
        from r4r.data.priors import load_episode_record
        from r4r.plan import episode_unknowns
        from r4r.rago.light import LightConfig
        from r4r.rago.stages import moved_kinematics
        from r4r.reconstruction import held_poses, keyframe_episode, uncalibrated_cameras

        rig = _prepare_rig(self.dataset, (number,), self.stride, self.focal, (), "cpu")
        episode = rig.episodes[0]
        priors = rig.loaded[0].priors
        moving = {s.name for s in rig.streams if s.moving}
        unknowns = episode_unknowns(
            priors, rig.names, moving, set(episode.poses), set(episode.intrinsics)
        )
        summary: dict[str, object] = {"episode": number, "route": unknowns.route}
        record = load_episode_record(rig.root, number)
        if record is not None and record.joint_offsets:  # on top of the layout's `offset`
            summary["joint_offsets"] = record.joint_offsets
        if record is not None and record.body_corrections:
            summary["root_corrections"] = {k: list(v) for k, v in record.body_corrections.items()}
        if record is not None and record.time_offset:  # on top of the layout's `lag`
            summary["time_offset"] = record.time_offset
        if record is not None and record.invalid:  # written not valid (`r4r/valid` false)
            summary["invalid"] = record.invalid
        if record is not None and record.flag:  # flagged, still valid (`r4r/arm_flag`)
            summary["arm_flag"] = record.flag
        if record is not None and record.check_limits:  # valid only if these checks pass
            summary["check_limits"] = record.check_limits
        lacking = uncalibrated_cameras(unknowns, rig.names)
        if self.solve or (unknowns.route == "full" and self.uncalibrated == "solve"):
            return self._solved(number, summary | {"missing": list(unknowns.missing)})
        if lacking is None:  # `nan`: a body or the odometry is not calibrated, not a camera
            reasons = "; ".join((*unknowns.setup, *unknowns.missing))
            raise ValueError(f"not calibrated (no camera alone): {reasons}")
        # Cameras not calibrated for this episode are written as NaN; the others take the
        # route their own unknowns allow
        # Cameras not calibrated, or not asked for (`cameras`)
        lacking = tuple(n for n in rig.names if n in (lacking or ()) or n not in self._wanted(rig))
        index = [c for c, n in enumerate(rig.names) if n not in lacking]
        names = tuple(rig.names[c] for c in index)
        if lacking:
            unknowns = episode_unknowns(
                priors, names, moving, set(episode.poses), set(episode.intrinsics)
            )
            summary |= {"route": unknowns.route, "uncalibrated": list(lacking)}
        check = self.check == "on" or (self.check == "auto" and simulated(rig.root) is False)
        checked = unknowns.recorded if check else ()
        poses = held_poses(rig.robot, episode, rig.names)
        world = moved_kinematics(rig.robot, episode)
        if unknowns.free or checked:
            found_poses, world, found = keyframe_episode(
                rig.root,
                number,
                rig.robot,
                episode,
                names,
                rig.intrinsics[index],
                None if rig.lens is None else rig.lens.select(torch.tensor(index)),
                self.stride,
                unknowns.free,
                checked,
                LightConfig(
                    **({} if priors.light_bursts is None else {"bursts": priors.light_bursts}),
                    **({} if priors.fit_check is None else {"confirm": priors.fit_check}),
                ),
                {n: b.agreement for n, b in priors.bodies.items() if b.agreement},
            )
            poses[index] = found_poses
            summary |= found
            if found.get("flagged"):
                summary["route"] = "light"
        # Frames where a camera has no pose: its body's record was lost (a floating chain's
        # zero quaternion, `r4r.data.lerobot._floating`); those rows are written NaN
        lost = {
            n: int((~poses[c].flatten(1).isfinite().all(1)).sum())
            for c, n in enumerate(rig.names)
            if n not in lacking
        }
        if any(lost.values()):
            summary["lost_frames"] = {n: k for n, k in lost.items() if k}
        # Short lost-tracking gaps interpolated between two recorded poses (`_floating`): runs
        # (first timestep, count) per floating pose; those frames have a pose, not a record
        if rig.loaded[0].filled:
            filled = rig.loaded[0].filled
            summary["filled_frames"] = {n: [list(r) for r in v] for n, v in filled.items()}
        light = set(unknowns.free) | (set(checked) if summary.get("flagged") else set())
        if light - set(names):  # a body solved (a re-placed robot base): every camera with it
            light |= set(names)
        summary["cameras"] = {
            n: "not calibrated"
            if n in lacking
            else "light solve"
            if n in light
            else "recorded"
            if n in episode.poses
            else "held calibration"
            for n in rig.names
        }
        missing = tuple(c for c, n in enumerate(rig.names) if n in lacking)
        return _Routed(
            rig, number, episode.qpos, poses, world, rig.intrinsics, rig.lens, summary, missing
        )

    def _written(self, routed: _Routed) -> tuple[pa.Table, dict[str, object], str]:
        """The episode's frame table in the spec's columns (`r4r.output`); `uncalibrated`
        cameras (indices) are written as NaN."""

        from dataclasses import replace

        from r4r.output import frame_table
        from r4r.reconstruction import dataset_layout, episode_output, replay_record

        rig, number, qpos, poses, world = (
            routed.rig, routed.number, routed.qpos, routed.poses, routed.world
        )  # fmt: skip
        intrinsics, lens, summary, uncalibrated = (
            routed.intrinsics, routed.lens, routed.summary, routed.uncalibrated
        )  # fmt: skip
        loaded = rig.loaded[0]
        layout = dataset_layout(
            rig.root, rig.robot, loaded.priors, rig.streams, loaded.joints, loaded.state.shape[1]
        )
        values = episode_output(
            rig.root,
            number,
            layout,
            rig.robot,
            loaded.joints,
            qpos,
            self.stride,
            poses,
            world,
            intrinsics,
            lens,
        )
        values = replace(
            values, uncalibrated=uncalibrated, base_unknown=not loaded.priors.base_pose
        )
        skip = {n for _, _, n, _ in layout.devices} | {str(layout.base_link)}
        replay = replay_record(rig.robot, loaded.priors, qpos, world.double(), skip)
        solve = summary.get("solve") or {}
        replay["time_offset_solve"] = float(solve.get("time_offset", 0.0))
        for joint, value in solve.get("joint_offsets", {}).items():
            replay["joint_offsets"][joint] = replay["joint_offsets"].get(joint, 0.0) + value
        turned = {c.name: [list(k) for k in c.turns] for c in loaded.cameras if c.turns}
        if turned:  # frames at the dataset's rate (spec `r4r/camera/<cam>/link_turns`)
            replay["camera_turns"] = turned
        shifted = {c.name: int(c.pose_shift) for c in loaded.cameras if c.pose_shift}
        if shifted:  # frames at the dataset's rate (spec `r4r/camera/<cam>/pose_shift`)
            replay["camera_pose_shifts"] = shifted
        summary["replay"] = replay
        return frame_table(layout, values), summary, layout.to_json()

    def _solved(self, number: int, summary: dict[str, object]) -> _Routed:
        """The full path: the whole rig on this episode (free values within their ranges)."""

        import time
        from dataclasses import replace

        import torch

        from r4r.rago.kinematics import corrected_qpos
        from r4r.rago.stages import RigConfig, calibrate_rig

        start = time.perf_counter()
        rig = _prepare_rig(self.dataset, (number,), self.stride, self.focal)
        kinematic = kinematic_freedom(rig.loaded[0].priors, rig.robot, self.stride)
        unknown = [
            n
            for n, s, k in zip(rig.names, rig.streams, rig.known_mount, strict=True)
            if s.moving and not k
        ]
        if unknown:
            print(f"warning: mounts of {unknown} are not in the priors: searched per episode")
        config = replace(RigConfig(), link_every=self.every, groups=0, kinematic=kinematic)
        fit = calibrate_rig(
            rig.robot,
            rig.episodes,
            rig.names,
            rig.intrinsics,
            rig.known_focal,
            rig.known_mount,
            _matcher(rig.device),
            config,
            rig.lens,
        )
        world = fit.world_from_body.detach().cpu().double()
        mounts = fit.mounts_at.detach().cpu().double()
        bodies = [rig.robot.camera_body[rig.robot.camera(n)] for n in rig.names]
        poses = torch.stack([world[:, b] @ mounts[c] for c, b in enumerate(bodies)])
        # The joint state as the bundle saw it: its joint and time offsets on top
        offsets = {
            name: float(v)
            for name, v in zip(rig.robot.joint_names, fit.joint_offset.tolist(), strict=True)
            if v
        }
        robot = rig.robot.to("cpu")
        qpos = corrected_qpos(robot, rig.episodes[0].qpos.cpu(), offsets, fit.time_offset)
        print(
            f"episode {number}: median {fit.median_error:.2f} px, inliers "
            f"{fit.inlier_fraction:.0%} ({time.perf_counter() - start:.0f} s)"
        )
        summary |= {
            "route": "full",
            "median_px": round(fit.median_error, 4),
            "inliers": round(fit.inlier_fraction, 4),
            "cameras": dict.fromkeys(rig.names, "full solve"),
            # The bundle's own kinematics on top of the priors' (the published replay)
            "solve": {"time_offset": float(fit.time_offset), "joint_offsets": offsets},
        }
        cpu = replace(rig, robot=robot)
        # One episode: its own intrinsics
        return _Routed(
            cpu, number, qpos, poses, world, fit.episode_intrinsics[0], fit.lens, summary
        )


def _missing_videos(root: Path, episode: int) -> list[str]:
    """The episode's video files that are not on disk (delivery subsets hold a few)."""

    from r4r.data.lerobot import _root

    videos = _root(root).tables.files(episode).videos
    return [str(paths[0]) for paths in videos.values() if not Path(paths[0]).exists()]


@dataclass(frozen=True, slots=True)
class Show:
    """One episode as production gives it: solved by its route exactly as `r4r reconstruct`
    does (fast, light or full; `--uncalibrated nan` by default, so nothing is solved on the
    GPU), then the description's meshes drawn over every camera, in a short video (`.mp4`, at
    most `--seconds` long and `--width` pixels wide, sped up for long episodes) or a still grid
    of a few moments (`.png`).

    `--random`: an episode drawn with `--seed` among those no calibration or validation used
    (rigs, fits, picks, station fits, click sets: `r4r.viz.episode.used_episodes`); one that
    cannot be shown (a camera or the robot not calibrated) is replaced by the next draw, and
    the replaced draws are recorded. Every run appends what it showed and the route's cost
    (wall, CPU seconds) to `--log` (default `shows.jsonl` beside the output)."""

    dataset: tyro.conf.Positional[str]
    output: tyro.conf.Positional[Path]
    episode: int | None = None
    # Draw the episode at random among those no calibration or click set used
    random: bool = False
    seed: int = 0
    seconds: float = 20.0
    width: int = 512
    # Moments of a still (`.png`), spread evenly, or the timesteps given by `--at`
    moments: int = 4
    at: tuple[int, ...] = ()
    uncalibrated: Literal["solve", "nan"] = "nan"
    check: Literal["auto", "on", "off"] = "auto"
    # Draws tried before giving up (`--random`)
    tries: int = 20
    log: Path | None = None

    def run(self) -> None:
        import json
        import resource
        import time

        from r4r.data.lerobot import episode_count
        from r4r.data.priors import PRIORS, priors_path
        from r4r.reconstruction import limit_threads
        from r4r.viz.episode import USED_SOURCES, missing_data, pick_order, used_episodes

        if (self.episode is None) == (not self.random):
            raise SystemExit("give --episode N or --random [--seed S]")
        limit_threads()
        root = dataset_root(self.dataset)
        record: dict[str, object] = {"dataset": self.dataset, "output": str(self.output)}
        if self.random:
            sources = (*USED_SOURCES, PRIORS / "onboarding")
            used = used_episodes(self.dataset, [priors_path(root)], sources)
            # A partial delivery: draw among the episodes whose data file is present
            missing = missing_data(root)
            order = pick_order(episode_count(root), self.seed, used | missing)
            record |= {"mode": "random", "seed": self.seed, "used_excluded": len(used)}
            if missing:
                record["missing_data_excluded"] = len(missing)
        else:
            assert self.episode is not None
            order = [self.episode]
            record["mode"] = "given"
        steps = Reconstruct(self.dataset, check=self.check, uncalibrated=self.uncalibrated)
        skipped: list[dict[str, object]] = []
        routed = None
        for number in order[: self.tries]:
            missing = self.random and _missing_videos(root, number)
            if missing:  # subsets hold a few video files: a draw without its videos is replaced
                skipped.append({"episode": number, "error": f"videos not local: {missing[:2]}"})
                print(f"episode {number}: not shown: {skipped[-1]['error']}")
                continue
            clock, usage = time.perf_counter(), resource.getrusage(resource.RUSAGE_SELF)
            try:
                found = steps.route(number)
            except Exception as error:  # a draw that cannot be shown: the next one
                skipped.append({"episode": number, "error": f"{type(error).__name__}: {error}"})
                print(f"episode {number}: not shown: {skipped[-1]['error']}")
                continue
            after = resource.getrusage(resource.RUSAGE_SELF)
            cpu = after.ru_utime - usage.ru_utime + after.ru_stime - usage.ru_stime
            wall = time.perf_counter() - clock
            if self.random and found.uncalibrated:
                names = [found.rig.names[c] for c in found.uncalibrated]
                skipped.append({"episode": number, "error": f"not calibrated: {names}"})
                print(f"episode {number}: not shown: cameras {names} not calibrated")
                continue
            routed = found
            record |= {"route_wall_s": round(wall, 3), "route_cpu_s": round(cpu, 3)}
            break
        if routed is None:
            raise SystemExit(f"no episode shown after {len(skipped)} tries: {skipped[-3:]}")
        record |= {"episode": routed.number, "skipped": skipped, "summary": routed.summary}
        start = time.perf_counter()
        record |= self._render(routed)
        record["render_s"] = round(time.perf_counter() - start, 1)
        record["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        log = self.log or self.output.parent / "shows.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as file:
            file.write(json.dumps(record, default=str) + "\n")
        print(
            f"episode {routed.number}: route {routed.summary.get('route')} "
            f"({record['route_wall_s']} s wall, {record['route_cpu_s']} s CPU), "
            f"{len(skipped)} draws replaced; logged in {log}"
        )

    def _render(self, routed: _Routed) -> dict[str, object]:
        """Draw `routed` into the output; returns what was drawn (frames, rate, step)."""

        import cv2
        import numpy as np

        from r4r.data.lerobot import load_episode
        from r4r.rago.robot import CameraMount, body_mounts, compile_model
        from r4r.viz.episode import grid_frames, schedule
        from r4r.viz.overlay import write_video

        rig, names = routed.rig, routed.rig.names
        loaded = rig.loaded[0]
        steps = routed.poses.shape[1]
        still = self.output.suffix.lower() == ".png"
        if still:
            times = [min(max(int(t), 0), steps - 1) for t in self.at] or (
                np.linspace(0, steps - 1, self.moments).round().astype(int).tolist()
            )
            every, rate = 1, 1.0
            episode = load_episode(rig.root, routed.number, decode=names)
            videos = {c.name: c.frames[times].permute(0, 2, 3, 1).numpy() for c in episode.cameras}
        else:
            every, rate = schedule(steps, loaded.fps, self.seconds)
            episode = load_episode(rig.root, routed.number, stride=every, decode=names)
            videos = {c.name: c.frames.permute(0, 2, 3, 1).numpy() for c in episode.cameras}
            shown = min(len(v) for v in videos.values())
            times = list(range(0, steps, every))[:shown]
        cameras = routed.poses.detach().cpu().double().numpy().copy()
        cameras[list(routed.uncalibrated)] = np.nan
        lens = routed.lens
        lenses = [
            None
            if lens is None
            else (lens.distortion[c].detach().cpu().double().numpy(), bool(lens.fisheye[c]))
            for c in range(len(names))
        ]
        mounts = tuple(
            CameraMount.from_prior(c.name, c.prior, c.mount, c.moving) for c in rig.streams
        )
        model = compile_model(loaded.robot, None, mounts, body_mounts(loaded.priors), visual=True)
        summary = routed.summary
        sources = summary.get("cameras", {})
        assert isinstance(sources, dict)
        short = {"held calibration": "held", "light solve": "light", "recorded": "rec"}
        speed = f"  x{every * loaded.fps / rate:.1f} speed" if every > 1 else ""
        label = (
            f"{self.dataset}  ep {routed.number}  route {summary.get('route')}"
            + ("  (fit check flagged)" if summary.get("flagged") else "")
            + "\n"
            + " ".join(f"{n}:{short.get(str(v), v)}" for n, v in sources.items())
            + speed
        )
        frames = grid_frames(
            names,
            videos,
            routed.world.detach().cpu().double().numpy(),
            cameras,
            routed.intrinsics.detach().cpu().double().numpy(),
            lenses,
            model,
            times,
            self.width,
            label,
            {n: str(v) for n, v in sources.items()},
        )
        if still:
            image = np.vstack(list(frames))
            cv2.imwrite(str(self.output), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            print(f"wrote {self.output} ({image.shape[1]}x{image.shape[0]})")
            return {"frames": len(times)}
        count = write_video(frames, self.output, rate)
        print(f"wrote {self.output} ({count} frames, {rate:.1f} fps, every {every})")
        return {"frames": count, "every": every, "fps": round(rate, 2)}


@dataclass(frozen=True, slots=True)
class Stations:
    """Setups (stations) of a dataset from two thumbnails per episode of a camera that is not on
    the robot (`r4r.data.setups`, CPU): runs of episodes with the camera in one place. Prints
    the runs; `--write` sets each episode's `station` in the episodes table (a run takes the
    label most of its labelled episodes carry, else `auto-<first episode>`), or with
    `--per-camera` the camera's own setup key `station.<camera>` (runs named
    `<camera>-auto-<first episode>`): for static cameras re-placed independently of each other.
    `--group` keeps a priors group's episodes only (a dataset mixing robots: setups within each
    robot). `--compare A B …` only prints, for each pair of these episodes, the static
    background's pixel shift and its inlier count (`r4r.data.placements`): do two setups share
    the camera's placement? A diagnostic; nothing is written."""

    dataset: tyro.conf.Positional[str]
    camera: tyro.conf.Positional[str]
    # First and last episode (inclusive; default: every episode)
    first: int = 0
    last: int | None = None
    # Only the episodes of this priors group (`groups`; `-` for those of no group)
    group: str | None = None
    # Write the camera's own setup key (`station.<camera>`) instead of the common `station`
    per_camera: bool = False
    write: bool = False
    # Episodes whose background shifts are printed pairwise (instead of finding runs)
    compare: tuple[int, ...] = ()

    def run(self) -> None:
        import time

        from r4r.data.lerobot import episode_count, episode_group
        from r4r.data.priors import episode_table_path
        from r4r.data.setups import SetupConfig, labelled, setups, thumbnails, write_stations

        root = dataset_root(self.dataset)
        if self.compare:
            from itertools import combinations

            from r4r.data.placements import REPORT_WIDTH, backgrounds, shift

            found = backgrounds(root, self.compare, self.camera)
            for a, b in combinations(self.compare, 2):
                moved, inliers = shift(found[a], found[b])
                print(
                    f"{a} - {b}: background shift {moved:.1f} px (at {REPORT_WIDTH} px width), "
                    f"{inliers} inliers"
                )
            return
        last = episode_count(root) - 1 if self.last is None else self.last
        episodes = list(range(self.first, last + 1))
        if self.group is not None:
            wanted = None if self.group == "-" else self.group
            episodes = [e for e in episodes if episode_group(root, e) == wanted]
        start = time.perf_counter()
        found = thumbnails(root, episodes, self.camera)
        runs = setups(found, SetupConfig())
        took = time.perf_counter() - start
        print(f"{len(runs)} runs in {len(episodes)} episodes ({took:.0f} s)")
        path = episode_table_path(root)
        column = f"station.{self.camera}" if self.per_camera else "station"
        known = {}
        if path.exists():
            import pyarrow.parquet as pq

            if column in pq.read_schema(path).names:
                table = pq.read_table(path, columns=["episode", column]).to_pylist()
                known = {int(r["episode"]): str(r[column]) for r in table if r[column]}
        prefix = f"{self.camera}-" if self.per_camera else ""
        stations, relabelled = labelled(runs, known, episodes, prefix)
        for first, end in runs:
            count = sum(first <= e <= end for e in stations)
            print(f"{first}-{end}: {stations[first]} ({count} episodes)")
        if relabelled:
            print(f"labelled episodes another run claims: {relabelled}")
        if self.write:
            write_stations(path, stations, relabelled, self.camera if self.per_camera else None)
            print(f"wrote {path} ({column})")


@dataclass(frozen=True, slots=True)
class Station:
    """Calibrate one static camera per station from its neighbour station
    (`r4r.rago.station`): for each station of the episodes table (`r4r stations --write`)
    whose camera has no pose and focal yet, in episode order, the previous calibrated station's
    values are the start and everything else is held; starts from PnP and from transferred
    robot points follow if the fit check fails. RoMa links and transfer run on a GPU when
    there is one (~20 GPU s per station), the rest on the CPU. `--write` stores the station's
    camera (and the neighbour's other values) under `stations.<name>`; failed checks are
    flagged in the station's `fitted` record for reading its overlay. When the episodes table
    gives the camera its own setup key (`station.<camera>`, `r4r stations --per-camera`), its
    stations are those keys and only the camera's values are written (`--only` implied)."""

    dataset: tyro.conf.Positional[str]
    camera: tyro.conf.Positional[str]
    # Only these stations (default: every uncalibrated one with at least 10 episodes)
    stations: tuple[str, ...] = ()
    # Episodes per station used (spread over it)
    samples: int = 3
    # Stop after this many stations (0: all)
    limit: int = 0
    # Prior std of the camera's log focal around its start (0 holds the neighbour's focal: one
    # camera model in every station, whose focal a full rig measured)
    focal_std: float = 0.3
    # Store each station's camera under `stations.<name>`
    write: bool = False
    # Write only this camera's values to each station: its other static cameras are placed by
    # their own `r4r station` pass (several cameras re-placed per setup)
    only: bool = False
    # Fit again the stations a previous run flagged (default: skip them, read their overlays)
    retry: bool = False
    # Seeds from up to this many calibrated stations, nearest first, each placement at least
    # 5 cm / 5 deg from the seeds already taken (0: the nearest on each side of the robot); for
    # a camera moved between a few placements
    seeds: int = 0

    def run(self) -> None:
        import copy

        import pyarrow.parquet as pq
        import torch

        from r4r.data.lerobot import _root, episode_group
        from r4r.data.priors import episode_table_path
        from r4r.plan import MIN_SETUP
        from r4r.rago.station import (
            StationConfig,
            by_side,
            calibrate_station,
            distinct,
            samples,
            station_data,
        )

        root = dataset_root(self.dataset)
        priors = _root(root).priors
        path = episode_table_path(root)
        own = f"station.{self.camera}" in pq.read_schema(path).names
        column = f"station.{self.camera}" if own else "station"
        only = self.only or own
        table = pq.read_table(path, columns=["episode", column])
        runs: dict[str, list[int]] = {}
        for episode, name in zip(
            table["episode"].to_pylist(), table[column].to_pylist(), strict=True
        ):
            if name is not None and episode not in runs.setdefault(name, []):
                runs[name].append(episode)
        order = sorted(runs, key=lambda n: min(runs[n]))
        done = [n for n in order if _placed(priors.stations.get(n, {}), self.camera)]
        if not done:
            raise SystemExit(f"no station has {self.camera} calibrated: rig one first")
        tried = {  # stations whose camera a previous run fitted and flagged
            n
            for n in order
            if priors.stations.get(n, {}).get("cameras", {}).get(self.camera, {}).get("fitted")
        }
        todo = [
            n
            for n in (self.stations or order)
            if n not in done
            and len(runs[n]) >= MIN_SETUP
            and (self.retry or self.stations or n not in tried)
        ][: self.limit or None]
        matcher = _matcher("cuda") if torch.cuda.is_available() else None
        config = StationConfig(focal_std=self.focal_std)
        # A dataset mixing robots: neighbours come from the station's own priors group
        group = {n: episode_group(root, min(runs[n])) for n in order}
        for name in todo:
            # The nearest calibrated station in episode order gives the held values; the
            # nearest on each side of the robot (facing it, behind it) a seed for the camera
            kin = [n for n in done if group[n] == group[name]]
            if not kin:
                print(f"{name}: no calibrated station in its group {group[name]}, skipped")
                continue
            nearest = sorted(kin, key=lambda n: abs(min(runs[n]) - min(runs[name])))
            neighbour = nearest[0]
            placed = [(n, *_station_camera(priors.stations[n], self.camera)) for n in nearest]
            seeds = distinct(placed, self.seeds) if self.seeds else by_side(placed)
            block = copy.deepcopy(priors.stations[neighbour])
            if own:  # the camera's own setup: only its entry is read from the block
                block = {"cameras": {self.camera: block["cameras"][self.camera]}}
            values = block["cameras"][self.camera]
            values |= {
                "scope": "dataset",
                "position_range": config.position_range,
                "orientation_range_deg": config.orientation_range_deg,
            }
            priors.stations[name] = block
            numbers = tuple(samples(sorted(runs[name]), self.samples))
            rig = _prepare_rig(self.dataset, numbers, 1, 0.7, (), "cpu")
            # The cameras placed there (other static cameras with their own setups may not be
            # calibrated yet: left out, not held at a missing pose)
            use = [
                i
                for i, s in enumerate(rig.streams)
                if s.name == self.camera
                or s.moving
                or s.pose is not None
                or s.prior.position is not None
            ]
            names = tuple(rig.names[i] for i in use)
            index = torch.tensor(use)
            intrinsics = rig.intrinsics[index]
            lens = None if rig.lens is None else rig.lens.select(index)
            static = [rig.robot.camera_body[rig.robot.camera(n)] == 0 for n in names]
            data = station_data(
                root,
                numbers,
                rig.episodes,
                names,
                static,
                self.camera,
                intrinsics,
                lens,
                1,
                config,
                matcher,
            )
            fit = calibrate_station(
                data, rig.robot, names, intrinsics, lens, self.camera, config, seeds
            )
            print(
                f"{name} ({len(runs[name])} episodes), held values of {neighbour}: "
                f"from {fit.start}, "
                f"focal {fit.focal:.0f} px, check {fit.check.median_px:.2f} px"
                + (" FLAGGED: read its overlay" if fit.flagged else "")
            )
            values |= {
                **pose_fields(fit.pose.cpu()),
                "focal": round(fit.focal, 2),
                "focal_range": 0.0,
                "position_range": 0.02,
                "orientation_range_deg": 2.0,
                "fitted": {
                    "episodes": list(numbers),
                    "from": f"r4r station from {neighbour} ({fit.start})",
                    "check_px": round(fit.check.median_px, 3),
                    "flagged": fit.flagged,
                },
            }
            if self.write:
                _write_station(root, name, {"cameras": {self.camera: values}} if only else block)
            if not fit.flagged:
                done.append(name)
                done.sort(key=lambda n: min(runs[n]))


@dataclass(frozen=True, slots=True)
class Silhouette:
    """Calibrate one static camera per setup from the robot's silhouette
    (`r4r.rago.silhouette`, CPU, 10-50 s per setup): for a camera re-placed between setups that
    scene matches and neighbour seeds cannot place. Per setup of the episodes table (the
    camera's own key `station.<camera>` when present, else `station`), `samples` episodes fit
    the camera's pose (the focal held when the priors give one) to robot masks, from the
    setup's own prior and up to `seeds` calibrated setups; `held` other episodes score it.
    Masks: SAM 3 (`--select` writes the frames, `python -m r4r.rago.segment` masks them on a
    GPU, `--masks` reads them), else background subtraction. A setup under the config's pass
    values (IoU, precision, two arms seen or one spread across the image) is flagged and
    written as a start only (orientation range 180°: `--uncalibrated nan` leaves it NaN).
    `--write` stores the camera alone under `stations.<name>`."""

    dataset: tyro.conf.Positional[str]
    camera: tyro.conf.Positional[str]
    # Only these setups (default: every one with at least 10 episodes and no calibrated camera)
    stations: tuple[str, ...] = ()
    samples: int = 10
    held: int = 2
    # Calibrated setups used as extra starts (distinct placements, nearest in episode order)
    seeds: int = 3
    # Fit the focal too (default: only when the priors give none)
    free_focal: bool = False
    # The focal (px) held for the fit when the priors give none (a dataset whose uncalibrated
    # setups must stay NaN: a dataset-level focal with no pose would solve them per episode)
    focal: float = 0.0
    # Bodies (regex on names, e.g. 'gripper') that only explain mask pixels: an uncertain
    # gripper whose real shape differs from the drawn one
    exclude: str = ""
    # A body whose subtree is refit per setup with the camera (a second arm's base, e.g.
    # 'right_base_link'): written under the setup's `bodies`
    free_body: str = ""
    # A body (name, e.g. a gripper's base) whose subtree slides along the body's own z by an
    # offset fitted per setup with the camera (a gripper's distance from the flange: an adapter
    # or a camera housing mounted or not): written under the setup's `bodies`
    free_tool: str = ""
    # Bound of the `free_tool` offset (m, either way)
    max_tool: float = 0.08
    # Fit from a second sample of episodes, disjoint from the first (agreement check; use
    # with `--report` and without `--write`)
    second_sample: bool = False
    # Also start from each seed's mirror across the table (180 deg about the vertical through the
    # robot's middle): for setups whose camera faces the robot from the other side
    mirror: bool = False
    # Gate the per-episode scatter in pixels (the drawn robot's median displacement between an
    # episode's own camera and the setup's) instead of the 3 cm centre distance: far cameras
    scatter_px: float = 0.0
    # Use the masks' robot probability (`segment --soft`): mask pixels sampled in proportion
    soft_masks: bool = False
    # Seedless: this many starts all around the robot (0.5-3 m, robot in view) instead of the
    # priors' and neighbour setups' cameras (0: seeds as usual)
    grid: int = 0
    # Append each setup's fit (pose, focal, body correction, scores) to this JSONL file
    report: Path | None = None
    # Stop after this many setups (0: all)
    limit: int = 0
    # Fit again the setups a previous run flagged
    retry: bool = False
    write: bool = False
    # Write the frames a segmentation model should mask, per setup and episode, to this JSON
    # and stop (`python -m r4r.rago.segment` masks them on a GPU)
    select: Path | None = None
    # Robot masks of a segmentation model: `<setup>.npz` files in this folder
    # (`r4r.rago.segment`), used instead of background subtraction
    masks: Path | None = None

    def run(self) -> None:
        import json
        import time

        import pyarrow.parquet as pq

        from r4r.data.lerobot import _root
        from r4r.data.priors import episode_table_path
        from r4r.plan import MIN_SETUP
        from r4r.rago import segment, silhouette
        from r4r.rago.station import distinct

        root = dataset_root(self.dataset)
        priors = _root(root).priors
        path = episode_table_path(root)
        column = f"station.{self.camera}"
        if column not in pq.read_schema(path).names:
            column = "station"
        table = pq.read_table(path, columns=["episode", column])
        runs: dict[str, list[int]] = {}
        for episode, name in zip(
            table["episode"].to_pylist(), table[column].to_pylist(), strict=True
        ):
            if name is not None and episode not in runs.setdefault(name, []):
                runs[name].append(episode)
        order = sorted(runs, key=lambda n: min(runs[n]))
        done = [n for n in order if _placed(priors.stations.get(n, {}), self.camera)]
        tried = {
            n
            for n in order
            if priors.stations.get(n, {}).get("cameras", {}).get(self.camera, {}).get("fitted")
        }
        todo = [
            n
            for n in (self.stations or order)
            if self.stations
            or (n not in done and len(runs[n]) >= MIN_SETUP and (self.retry or n not in tried))
        ][: self.limit or None]
        config = silhouette.SilhouetteConfig(
            exclude=self.exclude,
            free_body=self.free_body,
            free_tool=self.free_tool,
            pass_scatter_px=self.scatter_px,
            max_tool=self.max_tool,
        )
        chosen: dict[str, dict[str, list[int]]] = {}
        for name in todo:
            start = time.perf_counter()
            numbers = _setup_sample(runs[name], self.samples + self.held, self.second_sample)
            held = numbers[1::3][: self.held] if len(numbers) > self.samples else []
            if self.select is not None:
                chosen[name] = {
                    str(e): frames
                    for e in numbers
                    if (frames := silhouette.segment_frames(root, e, config))
                }
                self.select.write_text(json.dumps(chosen))
                print(f"{name}: frames selected")
                continue
            masks = (
                {}
                if self.masks is None
                else segment.read(self.masks / f"{name}.npz", soft=self.soft_masks)
            )
            loaded = {
                e: silhouette.load(root, e, self.camera, config, masks.get(e))
                for e in numbers
                if self.masks is None or e in masks
            }
            fitting = [x for e, x in loaded.items() if x and x.frames.masks and e not in held]
            scoring = [x for e, x in loaded.items() if x and x.frames.masks and e in held]
            if not fitting:
                print(f"{name}: no usable episode, skipped")
                continue
            pose, focal, focal_range = fitting[0].prior
            if focal is None and self.focal > 0:
                focal, focal_range = self.focal, 0.0
            if focal is None:
                raise SystemExit(
                    f"{self.camera}: no focal in the priors (give one, then --free-focal)"
                )
            nearest = sorted(done, key=lambda n: abs(min(runs[n]) - min(runs[name])))
            placed = [(n, *_station_camera(priors.stations[n], self.camera)) for n in nearest]
            starts = ([] if pose is None else [(pose, focal)]) + [
                (p, f) for _, p, f in distinct(placed, self.seeds)
            ]
            free = self.free_focal or focal_range is None
            views = silhouette.stacked([x.frames for x in fitting], config)
            starts = _silhouette_starts(starts, views, focal, self.grid, self.mirror)
            fit = silhouette.fit(
                views,
                starts,
                free,
                # Seedless starts: no departure prior (it would hold each start near itself)
                dataclasses.replace(config, prior_weight=0.0) if self.grid else config,
                perturb=not self.grid,
            )
            # Each episode alone, refined from the setup's camera: how far apart they land
            scatter, scatter_px, scatter_tips = silhouette.scatters(
                [x.frames for x in fitting], fit, config
            )
            checked = scoring or fitting
            found = silhouette.scored(
                [silhouette.with_tool(x.frames, fit.tool) for x in checked],
                fit.pose,
                fit.focal,
                checked[0].geoms,
                config,
                fit.body,
            )
            arms, spread = silhouette.arms_seen(
                [silhouette.with_tool(x.frames, fit.tool) for x in fitting + scoring],
                fitting[0].arm,
                fit.pose,
                fit.focal,
                config,
                fit.body,
            )
            flagged = (
                found.precision < config.pass_precision
                or found.iou < config.pass_iou
                or (arms < 2 and spread < config.pass_spread)
                or (
                    scatter_px > config.pass_scatter_px
                    if config.pass_scatter_px > 0
                    else scatter > config.pass_scatter
                )
            )
            took = time.perf_counter() - start
            print(
                f"{name} ({len(runs[name])} episodes): precision {found.precision:.2f}, "
                f"IoU {found.iou:.2f} on {found.frames} {'held-out' if scoring else 'fitted'} "
                f"frames, {arms} arm(s) seen over {spread:.2f} of the diagonal, episodes "
                f"{100 * scatter:.1f} cm / {scatter_px:.1f} px from the setup's camera, "
                f"focal {fit.focal:.0f} px, "
                + ("" if fit.tool is None else f"tool {100 * fit.tool:+.1f} cm, ")
                + f"{took:.0f} s"
                + (" FLAGGED: read its overlay" if flagged else "")
            )
            values = {
                **pose_fields(fit.pose),
                "focal": round(fit.focal, 2),
                "focal_range": 0.0,
                # A flagged camera is only a start: its setup stays uncalibrated
                **(
                    {"position_range": 1.0, "orientation_range_deg": 180.0}
                    if flagged
                    # A passing camera is the setup's: held for its episodes (fast route), not
                    # re-solved per episode from the family's `scope: episode`
                    else {"position_range": 0.02, "orientation_range_deg": 2.0, "scope": "dataset"}
                ),
                "fitted": {
                    "episodes": [e for e in numbers if e not in held],
                    "held": held,
                    "from": "r4r silhouette",
                    "precision": round(found.precision, 3),
                    "iou": round(found.iou, 3),
                    "arms": arms,
                    "spread": round(spread, 3),
                    "scatter_cm": round(100 * scatter, 2),
                    "scatter_px": round(scatter_px, 2),
                    "scatter_tips_px": round(scatter_tips, 2),
                    **({} if fit.tool is None else {"tool_cm": round(100 * fit.tool, 2)}),
                    "flagged": flagged,
                },
            }
            block: JsonObject = {"cameras": {self.camera: values}}
            body = _fitted_bodies(fit, fitting[0], self)
            if not flagged and body:
                block["bodies"] = body
            if self.write:
                _write_station(root, name, block)
            # The report keeps a flagged setup's body too (scoring its camera needs it)
            _append_report(self.report, {"setup": name, **block, "bodies": body or {}})
            if not flagged:
                done.append(name)
                priors.stations.setdefault(name, {}).setdefault("cameras", {})[self.camera] = values


@dataclass(frozen=True, slots=True)
class Segment:
    """Robot masks for `r4r silhouette --masks` (`r4r.rago.segment`, SAM 3 on a GPU), run in
    the SAM 3 environment (`--python`, default `$R4R_SAM3_PYTHON`): its `transformers` is not
    an r4r dependency. `selection` is what `r4r silhouette --select` writes."""

    dataset: tyro.conf.Positional[str]
    camera: tyro.conf.Positional[str]
    selection: tyro.conf.Positional[Path]
    out: tyro.conf.Positional[Path]
    python: str = ""
    prompt: str = "robot arm"

    def run(self) -> None:
        import os
        import subprocess

        python = self.python or os.environ.get("R4R_SAM3_PYTHON", "")
        if not python:
            raise SystemExit("segment: give --python or set R4R_SAM3_PYTHON (the SAM 3 env)")
        src = str(Path(__file__).resolve().parents[1])
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]))
        args = [python, "-m", "r4r.rago.segment", str(dataset_root(self.dataset)), self.camera]
        args += [str(self.selection), str(self.out), "--prompt", self.prompt]
        subprocess.run(args, env=env, check=True)


@dataclass(frozen=True, slots=True)
class Hands:
    """SAM 3 instance centroids, areas and boxes of a prompt ("hand") on chosen frames of a
    camera (`r4r.rago.hands`: one model load for the whole selection, batched across episodes,
    decoding overlapped), for the setup stage `hand_rotation`; run in the SAM 3 environment
    (`--python`, default `$R4R_SAM3_PYTHON`). `selection`: episode -> frames (JSON); `out`: one
    parquet, timings beside it (`.json`)."""

    dataset: tyro.conf.Positional[str]
    camera: tyro.conf.Positional[str]
    selection: tyro.conf.Positional[Path]
    out: tyro.conf.Positional[Path]
    python: str = ""
    prompt: str = "hand"
    size: int = 336
    batch: int = 128
    # Decode threads (`r4r.sam3_engine.stream`)
    workers: int = 32

    def run(self) -> None:
        import os
        import subprocess

        python = self.python or os.environ.get("R4R_SAM3_PYTHON", "")
        if not python:
            raise SystemExit("hands: give --python or set R4R_SAM3_PYTHON (the SAM 3 env)")
        src = str(Path(__file__).resolve().parents[1])
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]))
        args = [python, "-m", "r4r.rago.hands", str(dataset_root(self.dataset)), self.camera]
        args += [str(self.selection), str(self.out), "--prompt", self.prompt]
        args += ["--size", str(self.size), "--batch", str(self.batch)]
        args += ["--workers", str(self.workers)]
        subprocess.run(args, env=env, check=True)


@dataclass(frozen=True, slots=True)
class Mount:
    """One camera mount per setup from the robot's own parts in the image
    (`r4r.rago.parts`: DINOv2 part offsets pooled over each setup's episodes). Use it for a
    camera that is re-seated or differs per robot unit, session or station by a small
    rotation (≲ 5°) the scene cannot pin, while the robot's parts are in view: a head seeing
    its hands, a wrist camera seeing its fingers, a static camera seeing the arms. Setups:
    the episodes table's `--by` column (default `station.<camera>`, else `station`). The
    rotation is fitted on top of the current priors (station blocks included), and the roll
    about the optical axis is not fitted. Setups whose even and odd episodes agree within
    `--gate-deg` are written (`--write`) as `stations.<setup>.cameras.<camera>`.

    Three stages share `--cache`, each adding its part: the shots (CPU, ~2 s an episode;
    `--gather-only` stops there), the DINOv2 features (`--device cuda`: ~1 min for 7,000
    crops; ~0.1 s a crop on CPU) and the fit (CPU, ~2 min a round for 50 setups)."""

    dataset: tyro.conf.Positional[str]
    camera: tyro.conf.Positional[str]
    # Episodes-table column naming each episode's setup (default station.<camera>, else station)
    by: str | None = None
    # Only these setups (default: every setup with at least `min_episodes` episodes)
    setups: tuple[str, ...] = ()
    min_episodes: int = 4
    # Episodes never sampled (e.g. those of held-out validation clicks)
    holdout: tuple[int, ...] = ()
    # Measured bodies (substrings of body names): the distal parts (hand, fingers). Links near
    # the camera hardly move between setups and pull the rotation to zero
    bodies: tuple[str, ...] = ("hand", "wrist", "finger", "gripper")
    # Bodies left out of the label maps (substrings)
    exclude: tuple[str, ...] = ()
    # Episodes per setup (even and odd ones make the two chains) and frames per episode
    episodes: int = 24
    frames: int = 6
    # Crop around the drawn parts (frame pixels; 0: the whole frame), resized to 448
    crop: int = 192
    rounds: int = 3
    # The even and the odd chains must agree within this to write a setup
    gate_deg: float = 1.0
    # Model-bias groups: setups sharing this many first characters (0: one group, -1: none)
    group_prefix: int = 0
    device: str = "cpu"
    # Shots and features kept here between stages (and reruns)
    cache: Path | None = None
    gather_only: bool = False
    # Per-setup results as JSON
    report: Path | None = None
    write: bool = False

    def run(self) -> None:
        import json
        import time

        import torch

        from r4r.data.priors import write_camera
        from r4r.rago import parts

        root = dataset_root(self.dataset)
        runs, column = parts.setup_episodes(root, self.camera, self.by, set(self.holdout))
        if self.write and column not in (f"station.{self.camera}", "station"):
            raise SystemExit(f"--write needs the camera's station column, not {column}")
        todo = set(self.setups) or {n for n, e in runs.items() if len(e) >= self.min_episodes}
        config = parts.PartsConfig(
            bodies=self.bodies, exclude=self.exclude, episodes=self.episodes, frames=self.frames,
            crop=self.crop, rounds=self.rounds, gate_deg=self.gate_deg,
            group_prefix=self.group_prefix,
        )  # fmt: skip
        started = time.perf_counter()
        cached = self.cache is not None and self.cache.exists()
        stored = torch.load(self.cache, weights_only=False) if cached else None
        if stored is None:
            chosen = {n: runs[n] for n in sorted(todo)}
            setups, info = parts.gather_setups(root, chosen, self.camera, config)
            stored = {"setups": setups, "info": info}
            self._save(stored, f"shots: {time.perf_counter() - started:.0f} s")
        if self.gather_only:
            return
        if any(sh.features is None for s in stored["setups"] for sh in s.shots):
            parts.add_features(stored["setups"], config, self.device)
            self._save(stored, f"features: {time.perf_counter() - started:.0f} s")
        setups = [s for s in stored["setups"] if s.name in todo]
        info = stored["info"]
        fits = parts.fit_mounts(setups, info["surfaces"], info["names"], config)
        for fit in fits:
            print(
                f"{fit.name}: rotation {list(fit.degrees)} deg, halves {fit.halves_deg:.2f} deg, "
                f"{len(fit.episodes)} episodes / {fit.frames} frames"
                + ("" if fit.passed else f"  NOT WRITTEN (halves > {self.gate_deg} deg)")
            )
            if self.write and fit.passed:
                path = write_camera(root, self.camera, parts.mount_fields(fit), fit.name)
                print(f"wrote {path} station {fit.name}")
        passed = sum(f.passed for f in fits)
        print(f"{passed} of {len(fits)} setups agree within {self.gate_deg} deg")
        if self.report is not None:
            self.report.write_text(json.dumps({f.name: parts.report(f) for f in fits}, indent=1))

    def _save(self, stored: dict, message: str) -> None:
        if self.cache is not None:
            import torch

            torch.save(stored, self.cache)
        print(message)


def _silhouette_starts(seeds: list, views: object, focal: float, grid: int, mirror: bool) -> list:
    """The starts of a setup's silhouette fit: `grid` seedless starts around the robot's
    middle, else the seeds (and their mirrors across the table with `mirror`)."""

    from r4r.rago import silhouette

    middle = views.now.reshape(-1, 3).mean(0)  # type: ignore[attr-defined]
    if grid:
        return silhouette.grid(middle, focal, grid)
    return silhouette.mirrored(seeds, middle) if mirror else seeds


def _setup_sample(episodes: list[int], count: int, second: bool) -> list[int]:
    """`count` episodes spread over a setup; with `second`, as many from the rest (disjoint)."""

    from r4r.rago.station import samples

    numbers = samples(sorted(episodes), count)
    return samples(sorted(set(episodes) - set(numbers)), count) if second else numbers


def _append_report(path: Path | None, record: JsonObject) -> None:
    """One JSON line per fitted setup (none without a path)."""

    import json

    if path is not None:
        with path.open("a") as out:
            out.write(json.dumps(record) + "\n")


def _fitted_bodies(fit: object, first: object, command: Silhouette) -> JsonObject:
    """The `bodies` block of a silhouette fit: its `free_body` correction and `free_tool`
    offset, each when fitted (empty without either)."""

    return {
        **(_fitted_body(fit, first, command.free_body) or {}),
        **(_fitted_tool(fit, first, command.free_tool) or {}),
    }


def _fitted_tool(fit: object, first: object, name: str) -> JsonObject | None:
    """The `bodies` block of a silhouette fit's `free_tool` offset: the priors correction
    `C' = C @ T(0, 0, s)` (the body slid by `s` along its own z, `parent_from_body = offset @ C`),
    or None without one."""

    import torch

    offset, prior = fit.tool, first.tool_prior  # type: ignore[attr-defined]
    if offset is None or prior is None:
        return None
    slide = torch.eye(4, dtype=torch.float64)
    slide[2, 3] = offset
    return {
        name: {
            **pose_fields(prior.double() @ slide),
            "position_range": 0.0,
            "orientation_range_deg": 0.0,
        }
    }


def _fitted_body(fit: object, first: object, name: str) -> JsonObject | None:
    """The `bodies` block of a silhouette fit's `free_body` correction: the priors correction
    `C' = C @ W⁻¹ @ B @ W` (`parent_from_body = offset @ C`, `W` the body's world pose, `B` the
    fitted world correction), or None without one."""

    import math

    import torch

    from r4r.geometry import se3

    body, world, prior = fit.body, first.free_world, first.free_prior  # type: ignore[attr-defined]
    if body is None or world is None or prior is None:
        return None
    world = world.double()
    corrected = prior @ torch.linalg.inv(world) @ body @ world
    moved = float(torch.linalg.norm(body[:3, 3]))
    turned = math.degrees(float(se3.so3_log(body[:3, :3]).norm()))
    print(f"  {name}: moved {moved * 100:.1f} cm, turned {turned:.1f} deg")
    return {
        name: {
            **pose_fields(corrected),
            "position_range": 0.01,
            "orientation_range_deg": 1.0,
            "fitted": {
                "from": "r4r silhouette --free-body",
                "moved_cm": round(moved * 100, 2),
                "turned_deg": round(turned, 2),
            },
        }
    }


def _placed(block: JsonObject, camera: str) -> bool:
    """Whether a station block gives `camera` a pose and a focal (and was not flagged)."""

    values = block.get("cameras", {}).get(camera, {})
    return (
        values.get("position") is not None
        and values.get("focal") is not None
        and not values.get("fitted", {}).get("flagged")
    )


def _station_camera(block: JsonObject, camera: str) -> tuple[Tensor[[*Mat4x4]], float]:
    """A calibrated station's camera: its `base_from_camera` and focal."""

    import torch

    from r4r.geometry import se3

    values = block["cameras"][camera]
    rotation = se3.quaternion_to_matrix(torch.tensor(values["orientation"], dtype=torch.float64))
    position = torch.tensor(values["position"], dtype=torch.float64)
    return se3.from_rotation_translation(rotation, position), float(values["focal"])


def _write_station(root: Path, name: str, block: JsonObject) -> None:
    """Store a whole station block (cameras, bodies) under `stations.<name>`."""

    from r4r.data.priors import write_body, write_camera

    for camera, values in block.get("cameras", {}).items():
        print(f"wrote {write_camera(root, camera, values, name)} station {name}: {camera}")
    for body, values in block.get("bodies", {}).items():
        print(f"wrote {write_body(root, body, values, name)} station {name}: {body}")


@dataclass(frozen=True, slots=True)
class Check:
    """Per-episode checks of a reconstruction against its video, independent of the solve
    (CPU, `r4r.checks`): per calibrated camera the sync `ρ` (does the image change when the
    state says the robot or the camera moves?), per scene camera an estimate of its pixel
    error (the 2D shift that best puts the drawn robot on the image's edges and motion), and
    the frozen arm state (`r4r.checks.frozen`: the arms' state never moves while the video
    does). An episode whose mean `ρ` is low is flagged: its state does not match its video; a
    frozen one draws a still arm. Both are not valid in `meta/r4r.json`. Reads
    `<out>/<family>/<dataset>/shard-*.parquet` (`r4r reconstruct`) and writes the result table
    `checks.parquet` beside them, which `r4r merge` folds into `meta/r4r.json`."""

    dataset: tyro.conf.Positional[str]
    out: tyro.conf.Positional[Path] = Path("reconstruction")
    # Episodes to check (default: every episode of the shards)
    episodes: tuple[int, ...] = ()
    # Second stage on flagged episodes (`r4r.checks.windows`, ~0.1 CPU-s per second of video):
    # a windowed time offset from the wrist cameras; an episode in sync over enough windows is
    # cleared, one that no offset fits stays flagged
    sync_windows: bool = False
    # Frozen arm state instead (`r4r.checks.frozen`): from the delivered episodes, no shards
    # needed; writes `frozen.parquet` (per episode: arm spreads, video change, `frozen`)
    frozen: bool = False
    # With --frozen and no --episodes: this many random episodes (seeded), 0 for all
    sample: int = 20
    seed: int = 0

    def run(self) -> None:
        if self.frozen:
            self._frozen()
            return
        from r4r.checks import windows
        from r4r.checks.episode import CheckConfig, check_episode, episode_frozen, episode_sync
        from r4r.checks.eval import write_rows
        from r4r.checks.frozen import check_row
        from r4r.checks.scene import scenes_from_shard
        from r4r.data.lerobot import frame_rate
        from r4r.reconstruction import limit_threads

        limit_threads()
        root = dataset_root(self.dataset)
        target = self.out / root.parent.parent.name / root.name
        shards = sorted(target.glob("shard-*.parquet"))
        if not shards:
            raise SystemExit(f"no shards in {target}: run r4r reconstruct first")
        config, fps, rows, flagged, frozen = CheckConfig(), frame_rate(root), [], 0, 0
        wanted = set(self.episodes) or None
        for shard in shards:
            for scene in scenes_from_shard(shard, wanted, self.dataset):
                found = check_episode(scene, root, fps, config)
                rho, bad = episode_sync(found, config)
                second = ""
                if bad and self.sync_windows:
                    row = windows.check(scene, root, fps)
                    found.append(row)
                    rho, bad = episode_sync(found, config)
                    second = (
                        f"; windows: {row['detail']} over {row['confidence']:.0f}"
                        f" ({row['score']:+.1f} s){', cleared' if not bad else ''}"
                    )
                found.append(check_row(root, scene.episode, self.dataset))
                still = bool(episode_frozen(found))
                rows += found
                flagged += bad
                frozen += still
                errors = ", ".join(
                    f"{r['camera']} {r['estimate_px']:.0f} px"
                    for r in found
                    if r["method"] == "camera"
                )
                seconds = found[0].get("seconds", 0.0)
                print(
                    f"episode {scene.episode}: sync rho {rho:+.2f}"
                    + (" FLAGGED (state and video disagree)" if bad else "")
                    + second
                    + ("; FROZEN arm state (the video moves, the state does not)" if still else "")
                    + (f"; camera error estimates {errors}" if errors else "")
                    + f" ({seconds:.1f} s)"
                )
        write_rows(rows, target / "checks.parquet")
        print(
            f"{flagged} flagged, {frozen} frozen; {len(rows)} rows -> {target / 'checks.parquet'}"
        )

    def _frozen(self) -> None:
        import json

        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq

        from r4r.checks.frozen import check_episode
        from r4r.data.lerobot import episode_count
        from r4r.reconstruction import limit_threads

        limit_threads()
        root = dataset_root(self.dataset)
        count = episode_count(root)
        chosen = list(self.episodes)
        if not chosen:
            rng = np.random.default_rng(self.seed)
            size = count if self.sample <= 0 else min(self.sample, count)
            chosen = sorted(rng.choice(count, size=size, replace=False).tolist())
        rows = []
        for number in chosen:
            try:
                row = check_episode(root, number)
            except Exception as error:  # one bad episode must not stop the others
                row = {"episode": number, "error": f"{type(error).__name__}: {error}"[:300]}
            print(
                f"episode {number}: "
                + (
                    row["error"]
                    if "error" in row
                    else ("FROZEN " if row["frozen"] else "idle " if row["idle"] else "")
                    + f"spreads {json.dumps({k: round(v, 4) for k, v in row['spreads'].items()})}"
                    + f", video change {row['video_change']:.1f}"
                )
            )
            rows.append(row)
        target = self.out / root.parent.parent.name / root.name
        target.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(
            [
                {k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()}
                for r in rows
            ]
        )
        pq.write_table(table, target / "frozen.parquet")
        done = [r for r in rows if "error" not in r]
        frozen = [r for r in done if r["frozen"]]
        frames = sum(r["frames"] for r in done) or 1
        print(
            f"{len(frozen)} of {len(done)} episodes frozen "
            f"({sum(r['frames'] for r in frozen) / frames:.0%} of frames), "
            f"{len(rows) - len(done)} failed -> {target / 'frozen.parquet'}"
        )


def shard_index(path: Path) -> int:
    """`k` of a `shard-k.parquet` written by `r4r reconstruct`."""

    return int(path.stem.rsplit("-", 1)[1])


@dataclass(frozen=True, slots=True)
class Correct:
    """A per-episode rotation of one moving camera from the robot parts its images show
    (`r4r.checks.parts`): for a camera whose orientation changes by a few degrees from episode
    to episode (AgiBot G1 top_head). Reads `<out>/<family>/<dataset>/shard-*.parquet`
    (`r4r reconstruct`). The dataset's part classifier is trained once on `--train` episodes
    of the shards and cached as `parts-<camera>.pt` beside them. Each episode's correction that
    passes the gate (enough parts, at most `max_rotation` degrees) rotates the camera's pose
    column in its shard; every episode's record gets `corrections.<camera>` (degrees, parts,
    applied or why not), which `r4r merge` copies into `meta/r4r.json`. Episodes already
    corrected are skipped. The DINO features run on `--device` (GPU: ~0.3 ms per frame)."""

    dataset: tyro.conf.Positional[str]
    out: tyro.conf.Positional[Path] = Path("reconstruction")
    camera: str = "top_head"
    # Episodes to correct (default: every episode of the shards)
    episodes: tuple[int, ...] = ()
    # Episodes (spread over the shards) the classifier is trained on, when it is not cached
    train: int = 30
    # Device of the DINO features
    device: str = "cuda"
    # Largest rotation applied (degrees)
    max_rotation: float = 6.0
    # Other cameras rigid on the corrected camera's link, moved with it (AgiBot G1: the head
    # fisheyes beside top_head; `r4r.checks.parts.rotated_cameras`), in the episodes whose
    # applied rotation is at least `--carry-min` degrees (smaller ones are mostly the corrected
    # camera's own error, larger ones the head's). Not with `--arms`
    carry: tuple[str, ...] = ()
    carry_min: float = 0.0
    # Smallest rotation applied (degrees): smaller corrections are left out (0: none)
    min_rotation: float = 0.0
    # Compute and report, without rewriting the shards
    dry_run: bool = False
    # This worker's part, `i/n`: it corrects the shards k (`shard-k.parquet`) with k mod n = i.
    # With n > 1 the classifier must be cached first (`--train-only`), so workers do not race
    shard: str = "0/1"
    # Train and cache the part classifier, then stop
    train_only: bool = False
    # CPU worker processes (decode, body maps, alignment) feeding one GPU feature server in
    # this process (`r4r.checks.correct_pool`); 1: everything in this process
    workers: int = 1
    # Episodes per DINO pass on the GPU (with `--workers`)
    batch: int = 16
    # Per-episode shift of the other arm seen from a wrist camera (`r4r.checks.arms`), as
    # `CAMERA:ARM` pairs (G1: hand_left:right hand_right:left); each wrist camera gets its own
    # cached classifier `parts-<CAMERA>.pt`; the arm's bodies are those named `*_<a>_*` (a: the
    # arm name's first letter). Always run by the worker pool (`--workers`, 1 is fine)
    arms: tuple[str, ...] = ()
    # Also the head camera's rotation (`--no-head`: only the `--arms` shifts)
    head: bool = True
    # Largest arm shift applied (m), with `--arm-mode shift`
    max_shift: float = 0.04
    # `rotate`: turn each wrist camera with its own gripper from the other arm's parts (default);
    # `shift`: move the other arm's end effector (`r4r.checks.arms`)
    arm_mode: Literal["rotate", "shift"] = "rotate"

    def run(self) -> None:
        import json

        import pyarrow.parquet as pq
        import torch

        from r4r.checks import parts
        from r4r.data.lerobot import keyframes
        from r4r.reconstruction import EPISODES_KEY, limit_threads

        limit_threads()
        root = dataset_root(self.dataset)
        target = self.out / root.parent.parent.name / root.name
        shards = sorted(target.glob("shard-*.parquet"))
        if not shards:
            raise SystemExit(f"no shards in {target}: run r4r reconstruct first")
        config = parts.PartsConfig(max_rotation=self.max_rotation, min_rotation=self.min_rotation)
        held = {s: pq.read_schema(s).metadata or {} for s in shards}
        records = {s: json.loads(m.get(EPISODES_KEY, b"[]")) for s, m in held.items()}
        done = {s: [int(r["episode"]) for r in rs if "error" not in r] for s, rs in records.items()}
        first = next(e for es in done.values() for e in es)
        names = _prepare_rig(self.dataset, (first,), 1, 0.7, (), "cpu").robot.body_names

        def frames_of(
            scene: Scene, camera: str | None = None
        ) -> tuple[list[int], torch.Tensor] | None:
            camera = camera or self.camera
            view = scene.views.get(camera)
            if view is None or scene.effectors is None:
                return None
            steps = parts.view_steps(scene, view, scene.effectors, config)
            if len(steps) < config.min_frames:
                return None
            wanted = [int(scene.frames[t]) for t in steps]
            images = keyframes(root, scene.episode, wanted, [camera])[camera]
            return steps, parts.fine_features(images, config, self.device)

        worker, workers = (int(v) for v in self.shard.split("/"))
        if self.arms:
            self._with_arms(
                target, shards, held, records, done, frames_of, names, config, worker, workers
            )
            return
        cached = target / f"parts-{self.camera}.pt"
        model = self._model(
            cached, workers, lambda: self._trained(shards, done, frames_of, names, config)
        )
        if model is None:
            return
        wanted = set(self.episodes) or None
        totals = Counter()
        mine = [s for s in shards if shard_index(s) % workers == worker]
        todo_by = {
            shard: sorted(
                int(r["episode"])
                for r in records[shard]
                if "error" not in r
                and self.camera not in (r.get("corrections") or {})
                and (wanted is None or int(r["episode"]) in wanted)
            )
            for shard in mine
        }
        if self.workers > 1:
            self._pooled(todo_by, held, records, model, names, config, totals)
        else:
            for shard in mine:
                self._serial(
                    shard, todo_by[shard], held, records, frames_of, model, names, config, totals
                )
        print(f"{dict(totals)} ({'dry run, ' if self.dry_run else ''}{target})")

    def _serial(
        self,
        shard: Path,
        todo: list[int],
        held: dict[Path, dict[bytes, bytes]],
        records: dict[Path, list[dict[str, object]]],
        frames_of: Callable[..., tuple[list[int], Tensor] | None],
        model: PartModel,
        names: tuple[str, ...],
        config: PartsConfig,
        totals: Counter,
    ) -> None:
        """One shard's corrections in this process, then the shard written again."""

        from r4r.checks.scene import scenes_from_shard

        if not todo:
            return
        found_by: dict[int, dict[str, object]] = {}
        matrices: dict[int, object] = {}
        for scene in scenes_from_shard(shard, set(todo), self.dataset):
            result = self._corrected(scene, frames_of, model, names, config)
            if result.applied:
                matrices[scene.episode] = result.matrix
            found_by[scene.episode] = result.record()
            totals["applied" if result.applied else "kept"] += 1
        if not self.dry_run:
            self._rewritten(shard, held[shard], records[shard], found_by, matrices)

    def _pooled(
        self,
        todo_by: dict[Path, list[int]],
        held: dict[Path, dict[bytes, bytes]],
        records: dict[Path, list[dict[str, object]]],
        model: PartModel,
        names: tuple[str, ...],
        config: PartsConfig,
        totals: Counter,
    ) -> None:
        """The corrections by `--workers` CPU processes and one GPU feature server."""

        import time

        from r4r.checks import correct_pool
        from r4r.checks.arms import ArmConfig

        began = time.perf_counter()
        jobs = [(str(s), es) for s, es in todo_by.items() if es]
        found, stats = correct_pool.run(
            self.dataset,
            [correct_pool.Task(self.camera)],
            config,
            ArmConfig(),
            {self.camera: model},
            names,
            jobs,
            self.workers,
            self.batch,
            self.device,
        )
        found = {k: (v[0][self.camera], v[1]) for k, v in found.items()}
        for shard, episodes in todo_by.items():
            found_by, matrices = {}, {}
            for episode in episodes:
                if (str(shard), episode) not in found:
                    continue
                result, seconds = found[(str(shard), episode)]
                print(
                    f"episode {episode}: {self.camera} {result.degrees:.2f} deg from "
                    f"{result.parts} parts on {result.frames} frames, "
                    + ("applied" if result.applied else f"not applied ({result.reason})")
                    + f" ({seconds:.1f} s)"
                )
                if result.applied:
                    matrices[episode] = result.matrix
                found_by[episode] = result.record()
                totals["applied" if result.applied else "kept"] += 1
            if found_by and not self.dry_run:
                self._rewritten(shard, held[shard], records[shard], found_by, matrices)
        count = max(1, len(found))
        print(
            f"{len(found)} episodes in {time.perf_counter() - began:.0f} s wall "
            f"({self.workers} workers): GPU busy {stats['gpu_s']:.2f} s "
            f"({stats['gpu_s'] / count:.4f} s per episode, {stats['launches']:.0f} DINO passes, "
            f"{stats['episodes_per_launch']:.1f} episodes each)"
        )

    def _with_arms(
        self,
        target: Path,
        shards: list[Path],
        held: dict[Path, dict[bytes, bytes]],
        records: dict[Path, list[dict[str, object]]],
        done: dict[Path, list[int]],
        frames_of: Callable[..., tuple[list[int], Tensor] | None],
        names: tuple[str, ...],
        config: PartsConfig,
        worker: int,
        workers: int,
    ) -> None:
        """The head rotation (unless `--no-head`) and the `--arms` shifts, by the worker pool.
        Episodes already corrected for any of these are skipped."""

        import json
        import time

        from r4r.checks import correct_pool
        from r4r.checks.arms import ArmConfig
        from r4r.output import LAYOUT_KEY

        tasks: list[correct_pool.Task] = [correct_pool.Task(self.camera)] if self.head else []
        layout = json.loads(next(iter(held.values()))[LAYOUT_KEY])
        arm_names = sorted(
            k.split(".")[2]
            for k in layout["features"]
            if k.startswith("observation.ee.") and k.endswith(".pose")
        )
        for pair in self.arms:
            camera, arm = pair.split(":")
            # AgiBot G1 names its arms' bodies `*_l_*` / `*_r_*`, Unitree G1 `left_*` / `right_*`
            bodies = frozenset(
                i for i, n in enumerate(names) if f"_{arm[0]}_" in n or n.startswith(f"{arm}_")
            )
            own = next(a for a in arm_names if a != arm)
            tasks.append(correct_pool.Task(camera, arm, arm_names.index(arm), bodies, own))
        models = {}
        for camera in dict.fromkeys(t.camera for t in tasks):
            model = self._model(
                target / f"parts-{camera}.pt",
                workers,
                lambda c=camera: self._trained(shards, done, frames_of, names, config, c),
            )
            if model is None:
                return
            models[camera] = model
        keys = {t.key for t in tasks}
        wanted = set(self.episodes) or None
        todo_by = {
            s: sorted(
                int(r["episode"])
                for r in records[s]
                if "error" not in r
                and not keys & set(r.get("corrections") or {})
                and (wanted is None or int(r["episode"]) in wanted)
            )
            for s in shards
            if shard_index(s) % workers == worker
        }
        began = time.perf_counter()
        found, stats = correct_pool.run(
            self.dataset,
            tasks,
            config,
            ArmConfig(max_shift=self.max_shift, mode=self.arm_mode),
            models,
            names,
            [(str(s), es) for s, es in todo_by.items() if es],
            self.workers,
            self.batch,
            self.device,
        )
        totals: Counter = Counter()
        for shard, episodes in todo_by.items():
            self._arms_written(shard, episodes, found, held, records, totals)
        count = max(1, len(found))
        print(
            f"{len(found)} episodes in {time.perf_counter() - began:.0f} s wall "
            f"({self.workers} workers): GPU busy {stats['gpu_s']:.2f} s "
            f"({stats['gpu_s'] / count:.4f} s per episode, {stats['launches']:.0f} DINO passes)"
        )
        print(f"{dict(totals)} ({'dry run, ' if self.dry_run else ''}{target})")

    def _arms_written(
        self,
        shard: Path,
        episodes: list[int],
        found: dict,
        held: dict[Path, dict[bytes, bytes]],
        records: dict[Path, list[dict[str, object]]],
        totals: Counter,
    ) -> None:
        """One shard's results printed, and (unless `--dry-run`) the shard written again with
        the applied head rotations and arm shifts and each episode's records."""

        import pyarrow.parquet as pq

        from r4r.checks.arms import shifted_arms, turned_wrists
        from r4r.checks.parts import rotated_cameras
        from r4r.output import LAYOUT_KEY
        from r4r.reconstruction import write_shard

        matrices, shifts, turns, found_by = {}, {}, {}, {}
        for episode in episodes:
            if (str(shard), episode) not in found:
                continue
            results, seconds = found[(str(shard), episode)]
            line = []
            for key, result in results.items():
                if not hasattr(result, "arm"):
                    if result.applied:
                        matrices[episode] = result.matrix
                    line.append(f"{key} {result.degrees:.2f} deg")
                else:
                    if result.applied and result.matrix is not None:
                        turns.setdefault((result.camera, result.own), {})[episode] = result.matrix
                    elif result.applied:
                        shifts.setdefault(episode, {})[result.arm] = result.shift
                    line.append(f"{key} {result.summary()}")
                line[-1] += " applied" if result.applied else f" kept ({result.reason})"
                totals[f"{key} {'applied' if result.applied else 'kept'}"] += 1
            found_by[episode] = {k: r.record() for k, r in results.items()}
            print(f"episode {episode}: " + "; ".join(line) + f" ({seconds:.1f} s)")
        if not found_by or self.dry_run:
            return
        table = rotated_cameras(pq.read_table(shard), self.camera, matrices)
        table = shifted_arms(table, shifts)
        for (camera, own), by_episode in turns.items():
            table = turned_wrists(table, camera, own, by_episode)
        for r in records[shard]:
            if int(r["episode"]) in found_by:
                r["corrections"] = (r.get("corrections") or {}) | found_by[int(r["episode"])]
        layout = held[shard].get(LAYOUT_KEY)
        write_shard(shard, [table], records[shard], None if layout is None else layout.decode())

    def _model(
        self, cached: Path, workers: int, train: Callable[[], PartModel]
    ) -> PartModel | None:
        """The cached part classifier, or a newly trained one (None after `--train-only`)."""

        from r4r.checks import parts

        if cached.exists() and not self.train_only:
            return parts.PartModel.load(cached)
        if workers > 1 and not self.train_only:
            raise SystemExit(f"no {cached}: run with --train-only once before the sharded runs")
        model = train()
        model.save(cached)
        print(f"-> {cached}")
        return None if self.train_only else model

    def _rewritten(
        self,
        shard: Path,
        metadata: dict[bytes, bytes],
        records: list[dict[str, object]],
        found: dict[int, dict[str, object]],
        matrices: dict[int, object],
    ) -> None:
        """The shard written again with the applied rotations and each episode's record."""

        import pyarrow.parquet as pq

        from r4r.checks import parts
        from r4r.output import LAYOUT_KEY
        from r4r.reconstruction import write_shard

        table = parts.rotated_cameras(pq.read_table(shard), self.camera, matrices)
        big = {e: m for e, m in matrices.items() if float(found[e]["degrees"]) >= self.carry_min}
        if self.carry and big:  # the carried cameras move with the head in those episodes
            table = parts.rotated_cameras(
                pq.read_table(shard), self.camera, big, self.carry
            ).set_column(
                table.schema.get_field_index(f"observation.camera.{self.camera}.pose"),
                table.schema.field(f"observation.camera.{self.camera}.pose"),
                table.column(f"observation.camera.{self.camera}.pose"),
            )
        for r in records:
            if int(r["episode"]) in found:
                own = found[int(r["episode"])]
                # A carried camera gets the same record, so its verdict reads the same gate;
                # `applied` says whether it was moved
                moved = int(r["episode"]) in big
                carried = {
                    c: own | {"with": self.camera, "applied": bool(own["applied"]) and moved}
                    for c in self.carry
                }
                r["corrections"] = (r.get("corrections") or {}) | {self.camera: own} | carried
        layout = metadata.get(LAYOUT_KEY)
        write_shard(shard, [table], records, None if layout is None else layout.decode())

    def _trained(
        self,
        shards: list[Path],
        done: dict[Path, list[int]],
        frames_of: Callable[..., tuple[list[int], Tensor] | None],
        names: tuple[str, ...],
        config: PartsConfig,
        camera: str | None = None,
    ) -> PartModel:
        """The part classifier of `camera` (default `--camera`) from `train` episodes spread over
        the shards."""

        import time

        import numpy as np

        from r4r.checks import parts
        from r4r.checks.scene import scenes_from_shard

        began = time.perf_counter()
        every = sorted(e for es in done.values() for e in es)
        picks = np.linspace(0, len(every) - 1, self.train).round().astype(int)
        chosen = {every[i] for i in picks}
        cells, used = [], []
        for shard in shards:
            for scene in scenes_from_shard(shard, chosen & set(done[shard]), self.dataset):
                found = frames_of(scene, camera)
                if found is not None:
                    view = scene.views[camera or self.camera]
                    cells.append(parts.training_cells(scene, view, *found, names))
                    used.append(scene.episode)
        if not cells:
            raise SystemExit(f"{camera or self.camera}: no training episode shows an end effector")
        model = parts.fit_model(cells, names, tuple(used), config)
        print(
            f"part classifier: {len(model.bodies)} bodies from {len(used)} episodes "
            f"({time.perf_counter() - began:.0f} s)"
        )
        return model

    def _corrected(
        self,
        scene: Scene,
        frames_of: Callable[[Scene], tuple[list[int], Tensor] | None],
        model: PartModel,
        names: tuple[str, ...],
        config: PartsConfig,
    ) -> Correction:
        """One episode's correction (identity when no end effector is in view), printed."""

        import time

        import numpy as np

        from r4r.checks import parts

        began = time.perf_counter()
        seen = frames_of(scene)
        if seen is None:
            result = parts.Correction(np.eye(4), 0.0, 0, 0, False, "end effector not in view")
        else:
            view = scene.views[self.camera]
            result = parts.correct_view(scene, view, *seen, model, names, config)
        print(
            f"episode {scene.episode}: {self.camera} {result.degrees:.2f} deg from "
            f"{result.parts} parts on {result.frames} frames, "
            + ("applied" if result.applied else f"not applied ({result.reason})")
            + f" ({time.perf_counter() - began:.1f} s)"
        )
        return result


@dataclass(frozen=True, slots=True)
class Merge:
    """The dataset with r4r's outputs as a LeRobot v3 dataset `<dest>/<dataset>` (`r4r.merge`,
    docs/output-spec.md): r4r's features in the data parquet, `r4r/*` columns in
    `meta/episodes`, `meta/robot.json` + the URDF, every kinematic value written by the
    published replayer. `--verify` replays every episode from the written files."""

    dataset: tyro.conf.Positional[str]
    reconstruction: tyro.conf.Positional[Path]
    dest: tyro.conf.Positional[Path]
    verify: bool = False

    def run(self) -> None:
        from r4r.merge import MergeConfig, merge

        target = merge(dataset_root(self.dataset), self.reconstruction, self.dest, MergeConfig())
        print(f"wrote {target}")
        if self.verify:
            from r4r.replay import main as replay

            replay([str(target)])


@dataclass(frozen=True, slots=True)
class Ik:
    """Joint states from recorded end-effector poses (the priors' `ik`, `r4r.ik`): one side
    table file per data file of the root, written into the priors' `side_table` directory
    (resumable). `--check N` solves the first data file's first N episodes and prints the
    errors, writing nothing."""

    dataset: tyro.conf.Positional[str]
    # This process's share of the data files, `i/n`
    files: str = "0/1"
    check: int = 0
    threads: int = 8

    def run(self) -> None:
        import time

        import numpy as np
        import torch

        from r4r.data.lerobot import _description, robot_record
        from r4r.data.priors import load_priors
        from r4r.ik import (
            IkArm,
            arm_model,
            episode_states,
            ik_arms,
            solve_episodes,
            write_side_file,
        )
        from r4r.rago.ik import IkConfig

        torch.set_num_threads(self.threads)
        root = dataset_root(self.dataset)
        priors = load_priors(root)
        robot = robot_record(root)
        arms = ik_arms(priors.ik)
        description = _description(root, robot, priors)
        models = {name: arm_model(description, arm) for name, arm in arms.items()}
        config = IkConfig()
        paths = sorted((root / "data").glob("*/*.parquet"))

        def seeds(path: Path, arm: IkArm) -> list[torch.Tensor] | None:
            return None if arm.seed is None else episode_states(path, arm.seed[0])[1]

        if self.check:
            for name, arm in arms.items():
                episodes, states = episode_states(paths[0], arm.feature)
                seed = seeds(paths[0], arm)
                solved = list(
                    solve_episodes(
                        models[name],
                        arm,
                        states[: self.check],
                        config,
                        None if seed is None else seed[: self.check],
                    )
                )
                errors = np.concatenate([e for _, e in solved])
                joints = np.concatenate([j for j, _ in solved])
                print(f"{name}: {len(solved)} episodes, {len(errors)} frames")
                for label, column in (("position mm", 0), ("rotation deg", 1)):
                    p50, p90, p99 = np.percentile(errors[:, column], [50, 90, 99])
                    print(
                        f"  {label}: median {p50:.3f}, p90 {p90:.3f}, p99 {p99:.3f}, "
                        f"max {errors[:, column].max():.3f}"
                    )
                steps = np.concatenate([np.abs(np.diff(j, axis=0)).max(1) for j, _ in solved])
                print(
                    f"  largest joint step per frame: median {np.median(steps):.4f}, "
                    f"max {steps.max():.4f} rad"
                )
                for joint, low, high in zip(arm.joints, joints.min(0), joints.max(0), strict=True):
                    print(f"  {joint}: {low:+.3f} .. {high:+.3f}")
            return
        out = priors.side_directory
        assert out is not None, "the priors need a `side_table` directory to write into"
        out.mkdir(parents=True, exist_ok=True)
        share, count = (int(v) for v in self.files.split("/"))
        for path in paths[share::count]:
            target = out / f"{path.parent.name}-{path.stem}.parquet"
            if target.exists():
                continue
            start = time.time()
            columns: dict[str, list[np.ndarray]] = {}
            episodes, lengths = None, None
            for name, arm in arms.items():
                found, states = episode_states(path, arm.feature)
                solved = list(solve_episodes(models[name], arm, states, config, seeds(path, arm)))
                columns[f"ik.{name}"] = [j for j, _ in solved]
                columns[f"ik.{name}.error"] = [e for _, e in solved]
                episodes, lengths = found, [len(s) for s in states]
            assert episodes is not None and lengths is not None
            write_side_file(target, episodes, lengths, columns)
            worst = {
                n: float(np.concatenate(v)[:, 0].max())
                for n, v in columns.items()
                if n.endswith(".error")
            }
            print(
                f"{target.name}: {len(episodes)} episodes in {time.time() - start:.0f} s, "
                f"max position error (mm) {worst}",
                flush=True,
            )


@dataclass
class FkCheck:
    """Recorded end-effector poses against forward kinematics (`r4r.fkcheck`): per arm of the
    priors' `ee_record`, the model test, the residuals as configured, with the record's frame
    and tool fitted, and with joint-zero offsets (std, identifiability, agreement between
    groups of episodes). `--block` checks a JSON `ee_record` instead of the priors'."""

    dataset: tyro.conf.Positional[str]
    # Episodes spread over the dataset (or `--episode-list`)
    episodes: int = 8
    episode_list: tuple[int, ...] = ()
    # Samples per episode
    frames: int = 150
    # Disjoint groups of episodes refitted for the joint offsets' agreement
    groups: int = 2
    # Also fit with the record shifted by -lags .. +lags frames
    lags: int = 0
    arms: tuple[str, ...] = ()
    block: str | None = None
    # Apply the priors' fitted joint offsets (`kinematics.offsets`); off: the description alone
    kinematics: bool = True
    json: str | None = None
    seed: int = 0
    threads: int = 4

    def run(self) -> None:
        import json

        import torch

        from r4r.data.lerobot import episode_count
        from r4r.fkcheck import check_dataset, format_report, sample_episodes

        torch.set_num_threads(self.threads)
        root = dataset_root(self.dataset)
        chosen = list(self.episode_list) or sample_episodes(
            episode_count(root), self.episodes, self.seed
        )
        blocks = None if self.block is None else json.loads(Path(self.block).read_text())
        results = check_dataset(
            root, chosen, self.frames, self.groups, self.lags, self.arms, blocks, self.kinematics
        )
        print(f"{self.dataset}: episodes {chosen}")
        for record, report in results.values():
            print(format_report(report, record))
        if self.json:
            payload = {
                "dataset": self.dataset,
                "episodes": chosen,
                "arms": {n: dataclasses.asdict(r) for n, (_, r) in results.items()},
            }
            Path(self.json).write_text(json.dumps(payload, indent=1))


from r4r.checks.integrity import Integrity  # noqa: E402  # its own module
from r4r.data.video_order import VideoOrder  # noqa: E402  # its own module
from r4r.lines import Lines  # noqa: E402  # its own module; imports `dataset_root` lazily
from r4r.produce import Produce  # noqa: E402  # its own module; imports `r4r.cli` lazily


@functools.cache
def _matcher(device: str) -> RoMaV2:
    """RoMa v2, loaded once per process and device."""

    from r4r.matching import RoMaV2

    return RoMaV2.from_checkpoint(device=device)


type Command = (
    Annotated[Inspect, tyro.conf.subcommand("inspect")]
    | Annotated[Links, tyro.conf.subcommand("links")]
    | Annotated[Fit, tyro.conf.subcommand("fit")]
    | Annotated[Rig, tyro.conf.subcommand("rig")]
    | Annotated[Picks, tyro.conf.subcommand("picks")]
    | Annotated[Sheet, tyro.conf.subcommand("sheet")]
    | Annotated[Export, tyro.conf.subcommand("export")]
    | Annotated[Overlay, tyro.conf.subcommand("overlay")]
    | Annotated[Preview, tyro.conf.subcommand("preview")]
    | Annotated[Focal, tyro.conf.subcommand("focal")]
    | Annotated[Reconstruct, tyro.conf.subcommand("reconstruct")]
    | Annotated[Stations, tyro.conf.subcommand("stations")]
    | Annotated[Station, tyro.conf.subcommand("station")]
    | Annotated[Silhouette, tyro.conf.subcommand("silhouette")]
    | Annotated[Segment, tyro.conf.subcommand("segment")]
    | Annotated[Hands, tyro.conf.subcommand("hands")]
    | Annotated[Mount, tyro.conf.subcommand("mount")]
    | Annotated[Merge, tyro.conf.subcommand("merge")]
    | Annotated[Ik, tyro.conf.subcommand("ik")]
    | Annotated[FkCheck, tyro.conf.subcommand("fkcheck")]
    | Annotated[Check, tyro.conf.subcommand("check")]
    | Annotated[Show, tyro.conf.subcommand("show")]
    | Annotated[Correct, tyro.conf.subcommand("correct")]
    | Annotated[Lines, tyro.conf.subcommand("lines")]
    | Annotated[VideoOrder, tyro.conf.subcommand("video-order")]
    | Annotated[Integrity, tyro.conf.subcommand("integrity")]
    | Annotated[Produce, tyro.conf.subcommand("produce")]
)


TRANSIENT_ERRNO = (errno.EIO, errno.EAGAIN, errno.ETIMEDOUT, errno.ESTALE)


def retry_transient[T](call: Callable[[], T], tries: int = 3, wait: float = 2.0) -> T:
    """`call()`, again after `wait`, 2x`wait`, ... seconds when it raises a transient OS error
    (EIO and the like: the lazy Hub mount, molmobot franka-15.15 episode 370000 on 2026-11-19);
    any other error, or the last try's, is raised."""

    for attempt in range(tries):
        try:
            return call()
        except OSError as error:
            transient = error.errno in TRANSIENT_ERRNO or "Input/output error" in str(error)
            if not transient or attempt == tries - 1:
                raise
            print(f"transient {type(error).__name__}: {error}; try {attempt + 2} of {tries}")
            time.sleep(wait * (attempt + 1))
    raise AssertionError  # unreachable


def main() -> None:
    every = os.environ.get("R4R_STACKS_EVERY")  # a stalled job's log shows where (`jupiter/hf/job.py`)
    if every:
        import faulthandler

        faulthandler.dump_traceback_later(float(every), repeat=True)
    tyro.cli(Command).run()
