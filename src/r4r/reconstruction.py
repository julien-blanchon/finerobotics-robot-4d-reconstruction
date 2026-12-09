"""Every episode of a dataset at scale: which episodes need no solve, their camera poses from the
priors and forward kinematics, and the sharded pose tables `r4r reconstruct` writes.

An episode needs no solve when its priors leave nothing free (`r4r.plan`: every value of
dataset or station scope calibrated, every camera's pose recorded or held, a moving base on its
calibrated record). Then

    world_from_camera_t = W_b(q_t) · body_from_camera

with `W_b` the forward kinematics of the camera's body `b` (moved by the recorded base motion,
if any; the world body for a static camera): no video is decoded and nothing is tracked.

Each episode is written in the spec's columns (`r4r.output`, docs/output-spec.md): one row per
frame. Episodes are written in shards, `shard-<k>.parquet` holding the `k`-th run of `size`
consecutive episodes of the selection: one file per shard keeps the file count (inodes) small,
an existing shard is done (a run resumes where it stopped), and shard `k` belongs to worker
`k mod n` of `n` (e.g. a Slurm array task).
"""

from __future__ import annotations

import json
import math
import os
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from einops import rearrange, repeat

from r4r.output import LAYOUT_KEY, CameraInfo, EpisodeOutput, Layout
from r4r.rago.stages import moved_kinematics

if TYPE_CHECKING:
    from collections.abc import Mapping, MutableMapping, Sequence
    from pathlib import Path

    from shape_extensions import IntVar
    from torch import Tensor

    from r4r.data.episode import CameraStream, JointMap
    from r4r.data.priors import DatasetPriors
    from r4r.plan import Unknowns
    from r4r.rago.lens import Lens
    from r4r.rago.light import LightConfig
    from r4r.rago.robot import Robot
    from r4r.rago.stages import RigEpisode
    from r4r.types import Mat3x3, Mat4x4

# Per-episode summary of a shard, in its schema metadata (JSON list of records)
EPISODES_KEY = b"r4r.episodes"

# CPU threads of one reconstruct process when the user sets none: torch and OpenCV otherwise
# take every core, and on a shared login node the light route then ran 10 episodes in over
# 16 min instead of 150-170 s with 8 threads (docs/verification.md)
DEFAULT_THREADS = 8
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def default_threads(environ: Mapping[str, str], cpus: int | None) -> int | None:
    """Threads for one reconstruct process: `DEFAULT_THREADS` (at most the `cpus` available),
    or None when the user chose a count (`OMP_NUM_THREADS` or a sibling in `environ`)."""

    if any(environ.get(name) for name in THREAD_VARIABLES):
        return None
    return max(1, min(DEFAULT_THREADS, cpus or 1))


def limit_threads(environ: MutableMapping[str, str] | None = None) -> int | None:
    """Cap torch's and OpenCV's thread pools at `default_threads` unless the user set a count
    (then torch reads it itself and OpenCV is set to it); also exported to `environ` for
    libraries started later. Returns the count set, or None when the user set one."""

    import cv2

    environ = os.environ if environ is None else environ
    count = default_threads(environ, os.process_cpu_count())
    if count is None:
        # The user's count: OpenCV reads none of THREAD_VARIABLES and would take every core
        chosen = next(environ[n] for n in THREAD_VARIABLES if environ.get(n))
        if chosen.isdigit() and int(chosen) > 0:
            cv2.setNumThreads(int(chosen))
        return None
    for name in THREAD_VARIABLES:
        environ[name] = str(count)
    torch.set_num_threads(count)
    cv2.setNumThreads(count)
    return count


def shards(episodes: Sequence[int], size: int, worker: int = 0, workers: int = 1) -> list[int]:
    """The shards of `episodes` (runs of `size`) that belong to `worker` of `workers`."""

    count = -(-len(episodes) // size)  # ceil
    return [k for k in range(count) if k % workers == worker]


def shard_members(root: Path, selection: Sequence[int], shard: int, size: int) -> list[int]:
    """The episodes shard `shard` of `selection` (runs of `size`) produces: in a view of a
    published root (`r4r.source_view`) without those its export removed, which keep their
    places in the selection (`r4r.produce`), so a shard holds the same episodes whether the
    run reads the delivery or main (realomni-r2038-gf-p1, 2026-11-25: a retry read the view,
    its selection 1,872 shorter, every retried shard shifted)."""

    from r4r.data.lerobot import _removed_already

    gone = _removed_already(root)
    return [e for e in selection[shard * size : (shard + 1) * size] if e not in gone]


def shard_path(target: Path, shard: int) -> Path:
    return target / f"shard-{shard:06d}.parquet"


def held_mounts(
    robot: Robot[int, int, int], episode: RigEpisode[int, int], names: tuple[str, ...]
) -> Tensor[[int, *Mat4x4]]:
    """Each camera's held `body_from_camera` (a static camera's pose in the base frame): its
    record for the episode, else the priors'."""

    mounts = []
    for name in names:
        if name in episode.poses:  # recorded for this episode
            mounts.append(episode.poses[name].to(robot.body_from_camera))
        else:
            mounts.append(robot.body_from_camera[robot.camera(name)])
    return torch.stack(mounts)


def held_poses[T: IntVar](
    robot: Robot[int, int, int], episode: RigEpisode[T, int], names: tuple[str, ...]
) -> Tensor[[int, T, *Mat4x4]]:
    """Each camera's `world_from_camera` at every timestep with every value held (the episode
    takes the fast path, `r4r.plan`): `W_b(q_t) · body_from_camera` (`held_mounts`), or
    `W_b(q_t) · R_t · body_from_camera` for a camera with keyframed turns (`RigEpisode.turns`)."""

    from r4r.replay import turn_matrices

    world = moved_kinematics(robot, episode)
    bodies = [robot.camera_body[robot.camera(n)] for n in names]
    mounts = held_mounts(robot, episode, names)
    poses = rearrange(world[:, bodies] @ mounts, "t c i j -> c t i j")
    for c, name in enumerate(names):  # a mount turned or frame-shifted within the episode
        link_world = world[:, bodies[c]]
        shift = episode.pose_shifts.get(name, 0)
        if shift:
            idx = torch.arange(len(world), device=world.device).add(shift).clamp(0, len(world) - 1)
            link_world = link_world[idx]
        if episode.turns.get(name):
            turn = torch.as_tensor(turn_matrices(episode.turns[name], len(world))).to(mounts)
            poses[c] = link_world @ turn @ mounts[c]
        elif shift:
            poses[c] = link_world @ mounts[c]
    return poses


def keyframe_episode[C: IntVar, T: IntVar](
    root: Path,
    number: int,
    robot: Robot[int, int, int],
    episode: RigEpisode[T, int],
    names: tuple[str, ...],
    intrinsics: Tensor[[C, *Mat3x3]],
    lens: Lens[C] | None,
    stride: int,
    free: tuple[str, ...],
    checked: tuple[str, ...],
    config: LightConfig,
    agreement: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[Tensor[[C, T, *Mat4x4]], Tensor[[T, int, *Mat4x4]], dict[str, object]]:
    """An episode from a few bursts of frames (`rago.light`): with `checked` cameras (episode
    scope, held at their record), the fit check first (epipolar distance of the verified
    matches under the held poses), which frees them when it flags the episode (with
    `config.confirm` and nothing else free, the records are kept unless the solve brings the
    matches closer by more than that: `light.gain`, summary `check_gain_px`); then the light
    solve of what is `free` (nothing: the held poses). Returns every camera's
    `world_from_camera`, every body's `world_from_body` and the summary entries (check and
    solve errors, pixels).

    A free body with an `agreement` (m, deg) takes twice the bursts and is also solved on the
    even and on the odd bursts alone; where the two place it further apart than that, it is held
    (the solve is redone without it) and the summary's `agreement` says so (cm, deg, kept)."""

    from dataclasses import replace

    from r4r.data.lerobot import keyframes
    from r4r.geometry import se3
    from r4r.rago import light

    # A gated body (`agreement`) takes twice the bursts: each half then has as many as an
    # ungated solve, and the kept value is solved on all of them
    gating = bool(agreement) and any(b in (agreement or {}) for b in free)
    doubled = replace(config, bursts=2 * config.bursts) if gating else config
    bursts = light.burst_steps(len(episode.qpos), doubled)
    steps = [t for burst in bursts for t in burst]
    sizes = [len(b) for b in bursts]
    frames = keyframes(root, number, [t * stride for t in steps], names)
    videos = [frames[n] for n in names]
    static = torch.tensor([robot.camera_body[robot.camera(n)] == 0 for n in names])
    # Only the fit check (nothing free yet): it tests the checked cameras' records, so only the
    # pairs with a checked camera are matched (two held cameras say nothing about a record; on
    # G1 they flagged episode 26742 at 76 px while its top_head pairs gave 12 px and clicks
    # 5.5 px); a solve links every pair
    involve = None if free else [c for c, n in enumerate(names) if n in checked]
    links = light.burst_links(videos, sizes, intrinsics, lens, static.tolist(), config, involve)
    held = held_poses(robot, episode, names)
    summary: dict[str, object] = {"links": len(links.view_a)}
    view_camera = torch.arange(len(names)).repeat_interleave(len(steps))

    def checked_at(poses: Tensor[[C, T, *Mat4x4]]) -> light.FitCheck:
        at_views = rearrange(poses[:, steps], "c k i j -> (c k) i j")
        return light.check(links, at_views, view_camera, intrinsics, lens, static)

    # `config.confirm`: a flagged episode with nothing else free keeps its records unless the
    # solve brings the matches closer by more than that (`light.gain`)
    confirming = config.confirm > 0 and not free
    if checked:
        fit = checked_at(held)
        summary["check_px"] = _rounded(fit.median_px)
        if fit.flagged(config):
            summary["flagged"] = True
            free = (*free, *checked)
    if not free:
        return held, moved_kinematics(robot, episode), summary
    if involve is not None:  # flagged: the solve links every pair
        links = light.burst_links(videos, sizes, intrinsics, lens, static.tolist(), config)
    alone = any(n in free and not s for n, s in zip(names, static.tolist(), strict=True))
    tracks = light.burst_tracks(videos, sizes, intrinsics, lens, links, config)
    tracks = light.informative(tracks, static, alone, config)
    mounts = held_mounts(robot, episode, names)
    base = moving_base(robot)
    motion = episode.base_motion
    solving = light.held_robot(robot, free)
    at = repeat(mounts, "c i j -> c t i j", t=len(steps))
    bodies = light.motion_at(solving, base, _at(motion, steps))
    gated = [b for b in free if agreement and b in agreement]
    if gated:
        ends = torch.tensor(sizes).cumsum(0)
        burst = torch.bucketize(tracks.view_time[tracks.view], ends, right=True)
        halves = []
        for parity in (0, 1):
            weight = tracks.weight * (burst % 2 == parity).to(tracks.weight)
            half = replace(tracks, weight=weight)
            solved, _ = light.light_solve(
                solving, episode.qpos[steps], half, names, at, bodies, config
            )
            first = None if bodies is None else bodies[:, :1]
            halves.append(light.extended(solved, solving, episode.qpos[:1], at[:, :1], first)[1][0])
        report: dict[str, list[object]] = {}
        for b in gated:
            i = robot.body(b)
            d = se3.inverse(halves[0][i]) @ halves[1][i]
            cm = float(d[:3, 3].norm()) * 100
            cos = (float(d[0, 0] + d[1, 1] + d[2, 2]) - 1) / 2
            deg = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
            keep = cm <= agreement[b][0] * 100 and deg <= agreement[b][1]
            report[b] = [round(cm, 2), round(deg, 2), keep]
        summary["agreement"] = report
        free = tuple(n for n in free if n not in report or report[n][2])
        if not free:
            return held, moved_kinematics(robot, episode), summary
        solving = light.held_robot(robot, free)
        bodies = light.motion_at(solving, base, _at(motion, steps))
    rig, fit = light.light_solve(solving, episode.qpos[steps], tracks, names, at, bodies, config)
    summary |= {"free": list(free), "light_px": _rounded(fit.median_px)}
    poses, world = light.extended(
        rig,
        solving,
        episode.qpos,
        repeat(mounts, "c i j -> c t i j", t=len(episode.qpos)),
        light.motion_at(solving, base, motion),
    )
    if checked:
        summary["check_after_px"] = _rounded(checked_at(poses).median_px)
    views = [rearrange(p[:, steps], "c k i j -> (c k) i j") for p in (held, poses)]
    if confirming and not _confirmed(
        summary, light.gain(links, *views, view_camera, intrinsics, lens, static), config.confirm
    ):
        return held, moved_kinematics(robot, episode), summary
    return poses, world, summary


def _confirmed(summary: dict[str, object], gain: float, confirm: float) -> bool:
    """Whether the light solve's `gain` (`light.gain`) confirms the fit check's flag: more than
    `confirm` pixels (NaN: no evidence against the records); records kept otherwise."""

    summary["check_gain_px"] = _rounded(gain)
    if gain > confirm:
        return True
    summary["flagged"] = False
    summary["kept"] = f"records: gain {gain:.1f} px <= {confirm}"
    return False


def _rounded(value: float) -> float | None:
    """A value for the JSON summary: rounded, None for NaN."""

    return None if math.isnan(value) else round(value, 3)


def _at(motion: Tensor[[int, *Mat4x4]] | None, steps: list[int]) -> Tensor[[int, *Mat4x4]] | None:
    return None if motion is None else motion[steps]


def moving_base(robot: Robot[int, int, int]) -> str | None:
    """The frame-scope free body nearest the root (a mobile base), if any."""

    frame = [robot.body(n) for n, f in robot.free_bodies.items() if f.scope == "frame"]
    return robot.body_names[min(frame)] if frame else None


def station_base(priors: DatasetPriors) -> str | None:
    """The frame-scope free body a station block adds (a base that moves only in some
    episodes: Kuavo's walking station), else None."""

    for block in priors.stations.values():
        for name, body in block.get("bodies", {}).items():
            if body.get("scope") == "frame":
                return name
    return None


def write_shard(
    path: Path, tables: list[pa.Table], episodes: list[dict[str, object]], layout: str | None
) -> None:
    """Write a shard's frame tables as one file, atomically (a partial file is never left as
    done), with the per-episode summary `episodes` and the dataset's `layout` (JSON,
    `r4r.output.Layout.to_json`) in its metadata."""

    empty = pa.table({"episode_index": pa.array([], pa.int64())})
    table = pa.concat_tables(tables) if tables else empty
    metadata = {EPISODES_KEY: json.dumps(episodes).encode()}
    if layout is not None:
        metadata[LAYOUT_KEY] = layout.encode()
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    pq.write_table(table.replace_schema_metadata(metadata), partial)
    partial.rename(path)


def read_summary(path: Path) -> list[dict[str, object]]:
    """The per-episode summary of a written shard."""

    metadata = pq.read_schema(path).metadata or {}
    return json.loads(metadata.get(EPISODES_KEY, b"[]"))


def _mount(root: Path, name: str, moving: bool) -> str:
    """`static` or `moving`, or `per station` when the priors' stations give the stream another
    mount than the dataset level (streams swapped between setups, e.g. robomind2 ark)."""

    from r4r.data.priors import load_priors

    priors = load_priors(root)
    own = priors.raw.get("cameras", {}).get(name, {}).get("mount")
    mounts = {own} | {
        s.get("cameras", {}).get(name, {}).get("mount") for s in priors.stations.values()
    }
    mounts.discard(None)
    if len(mounts) > 1:
        return "per station"
    return "moving" if moving else "static"


def floating_devices(
    robot: Robot[int, int, int],
    priors: DatasetPriors,
    joints: tuple[JointMap, ...],
    width: int,
) -> tuple[tuple[str, int, str, tuple[str, ...]], ...]:
    """The handheld devices of a record (priors `floating`): per floating chain its name (the
    end effector below it, else `device<k>`), its body (the chain's deepest), that body's name
    and the chain's joints. `width` is the loaded state's width (the chains' six columns per
    pose come last)."""

    from r4r.effectors import _under, effectors

    if not priors.floating:
        return ()
    first = width - 6 * len(priors.floating)
    arms = effectors(robot, priors)
    out = []
    for k in range(len(priors.floating)):
        chain = tuple(m.name for m in joints if first + 6 * k <= m.index < first + 6 * k + 6)
        body = max(robot.joint_body[robot.joint_names.index(j)] for j in chain)
        name = priors.floating[k].name or next(
            (e.arm for e in arms if _under(robot, e.body, body)), f"device{k}"
        )
        out.append((name, body, robot.body_names[body], chain))
    return tuple(out)


def replay_record(
    robot: Robot[int, int, int],
    priors: DatasetPriors,
    qpos: Tensor[[int, int]],
    world: Tensor[[int, int, *Mat4x4]],
    skip: set[str],
) -> dict[str, object]:
    """What the published replay needs of one episode beyond the dataset's values
    (docs/output-spec.md, 'Kinematics'): the effective state shift, time offset (frames) and
    joint offsets, and each free body's effective offset from its parent (`bodies`: name →
    `[x, y, z, qx, qy, qz, qw]`, as solved or corrected for this episode), read back from the
    episode's body poses: `P_b = (W_p⁻¹ W_b)_t · J_b(q_t)⁻¹` at its first finite frame."""

    from r4r.geometry import se3
    from r4r.output import pose_vector
    from r4r.rago.kinematics import forward_kinematics

    fitted = priors.kinematics
    bodies: dict[str, list[float]] = {}
    for name, freedom in robot.free_bodies.items():
        if freedom.scope == "frame" or name in skip:
            continue
        b = robot.body(name)
        p = robot.body_parent[b]
        finite = torch.isfinite(world[:, [b, p]]).flatten(1).all(1).nonzero()
        if not len(finite):
            continue
        t = int(finite[0])
        nominal = forward_kinematics(robot, qpos[t : t + 1].to(robot.parent_from_body))[0]
        motion = se3.inverse(robot.parent_from_body[b]) @ se3.inverse(nominal[p]) @ nominal[b]
        local = se3.inverse(world[t, p].double()) @ world[t, b].double()
        offset = local @ se3.inverse(motion)
        bodies[name] = [float(v) for v in pose_vector(offset)]
    return {
        "state_shift": int(priors.state_shift),
        "time_offset": 0.0 if fitted is None else float(fitted.time_offset),
        "joint_time_offsets": {} if fitted is None else dict(fitted.joint_time_offsets),
        "joint_offsets": {} if fitted is None else {k: float(v) for k, v in fitted.offsets.items()},
        "bodies": bodies,
    }


def dataset_layout(
    root: Path,
    robot: Robot[int, int, int],
    priors: DatasetPriors,
    streams: Sequence[CameraStream[int, int, int]],
    joints: tuple[JointMap, ...],
    width: int = 0,
) -> Layout:
    """The columns every episode of the dataset gets (`r4r.output.Layout`); `width`: the loaded
    state's width (handheld devices' floating chains)."""

    from r4r.data.lerobot import joint_action
    from r4r.data.priors import load_priors
    from r4r.effectors import effectors
    from r4r.output import CameraInfo, aligned_joints, state_mapping

    names = aligned_joints(robot.joint_names, joints)
    fitted = priors.kinematics
    # One layout for every episode of a shard: a base that moves in one station (walking) is
    # the published base of the standing episodes too (identity pose there), else the replay
    # of the walking episodes would hold the base fixed (lane01: 6,187 episodes refused)
    base = moving_base(robot) or station_base(load_priors(root))
    cameras = tuple(
        CameraInfo(s.name, s.prior.lens, _mount(root, s.name, s.moving), s.role) for s in streams
    )
    return Layout(
        cameras=cameras,
        ignored=ignored_cameras(root),
        effectors=effectors(robot, priors),
        joints=names,
        mobile=priors.base == "mobile" or base is not None,
        base_pose=priors.base != "mobile" or base is not None,
        base_link=base,
        devices=floating_devices(robot, priors, joints, width),
        action=joint_action(root),
        mapping=state_mapping(names, joints, {} if fitted is None else fitted.offsets),
        lag={
            "state_shift": float(priors.state_shift),
            "time_offset": 0.0 if fitted is None else fitted.time_offset,
            # Frames added to `time_offset` for a group of joints (regular expression → frames)
            **(
                {}
                if fitted is None or not fitted.joint_time_offsets
                else {"joint_time_offsets": dict(fitted.joint_time_offsets)}
            ),
        },
    )


def ignored_cameras(root: Path) -> tuple[CameraInfo, ...]:
    """The dataset's video cameras (not depth maps) that the priors ignore, with what their
    feature info states (`camera.mount`, `camera.role`; lens from the priors)."""

    from r4r.data.lerobot import _root, camera_name
    from r4r.data.priors import CameraPrior

    opened = _root(root)
    out = []
    for key in opened.tables.video_keys:
        info = opened.tables.features[key].get("info", {}) or {}
        name = camera_name(key)
        prior = opened.priors.cameras.get(name, CameraPrior())
        if prior.ignore and not info.get("is_depth_map", False):
            mount = str(info.get("camera.mount") or "unknown")
            out.append(CameraInfo(name, prior.lens, mount, str(info.get("camera.role") or "")))
    return tuple(out)


def episode_output[T: IntVar](
    root: Path,
    number: int,
    layout: Layout,
    robot: Robot[int, int, int],
    joints: tuple[JointMap, ...],
    qpos: Tensor[[T, int]],
    stride: int,
    world_from_camera: Tensor[[int, T, *Mat4x4]],
    world_from_body: Tensor[[T, int, *Mat4x4]],
    intrinsics: Tensor[[int, *Mat3x3]],
    lens: Lens[int] | None,
) -> EpisodeOutput:
    """An episode's values for `frame_table`: the solution (camera and body poses), the
    corrected joint positions `qpos` (`state_aligned`), the action through the same joint map
    (no lag correction) and the end effectors' recorded actuation."""

    from r4r.data.lerobot import episode_columns
    from r4r.output import select_joints
    from r4r.rago.robot import qpos_from_state

    def aligned(values: Tensor[[T, int]]) -> Tensor[[T, int]]:
        return select_joints(values, robot.joint_names, robot.joint_qpos, layout.joints)

    wanted = [e.actuation.feature for e in layout.effectors if e.actuation is not None]
    wanted += ["action"] if layout.action else []
    recorded = episode_columns(root, number, wanted, stride) if wanted else {}
    action = None
    if layout.action:
        action = aligned(qpos_from_state(robot, recorded["action"].to(qpos), joints))
    steps = len(qpos)
    frames = torch.arange(steps) * stride
    count = len(intrinsics)
    rigid = None
    chains = [j for *_, names in layout.devices for j in names]
    if chains:  # the devices at their origin: openings where a device's tracking is lost
        from r4r.rago.kinematics import forward_kinematics

        at_origin = qpos.clone()
        at_origin[:, [robot.joint_qpos[robot.joint_names.index(j)] for j in chains]] = 0.0
        rigid = forward_kinematics(robot, at_origin).detach().cpu()
    return EpisodeOutput(
        rigid=rigid,
        episode=number,
        frames=frames,
        timestamps=frames.double() / episode_fps(root),
        world_from_camera=world_from_camera.detach().cpu(),
        intrinsics=intrinsics.detach().cpu(),
        distortion=torch.zeros(count, 4, dtype=torch.float64)
        if lens is None
        else lens.distortion.detach().cpu().double(),
        world_from_body=world_from_body.detach().cpu(),
        base=None if moving_base(robot) is None else robot.body(str(moving_base(robot))),
        state=aligned(qpos).detach().cpu(),
        action=None if action is None else action.detach().cpu(),
        actuation={
            e.arm: recorded[e.actuation.feature][:, e.actuation.index]
            for e in layout.effectors
            if e.actuation is not None
        },
    )


def episode_fps(root: Path) -> float:
    """The dataset's frame rate (frames per second)."""

    from r4r.data.lerobot import frame_rate

    return frame_rate(root)


def uncalibrated_cameras(unknowns: Unknowns, names: tuple[str, ...]) -> tuple[str, ...] | None:
    """The cameras whose own unknowns (setup not calibrated, no start) send an episode to the
    full path; None when an unknown of something else does (a body, the odometry)."""

    named = {reason.partition(": ")[0] for reason in (*unknowns.setup, *unknowns.missing)}
    if not named <= set(names):
        return None
    return tuple(n for n in names if n in named)
