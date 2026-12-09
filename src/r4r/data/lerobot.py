"""Load one episode of a LeRobot v3 dataset (finerobotics layout) into an `Episode`.

The only module that imports LeRobot (optional `lerobot` group), for video decoding only: the
tables are read with pyarrow (`tables.py`), only the rows and columns an episode needs, and a
root's metadata and priors once per process. finerobotics roots ship the robot description in
`meta/robot/` and `meta/robot.json`, which maps state columns to description joints and may
name camera links; camera features declare their role, mount (static/dynamic) and side. The
dataset's priors (`priors.py`) override all of these.
"""

from __future__ import annotations

import functools
import json
import math
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
from einops import rearrange

from ..geometry import camera, rotations, se3
from .episode import CameraStream, Episode, JointMap
from .priors import (
    PRIORS,
    BaseOdometry,
    CameraPrior,
    DatasetPriors,
    EpisodeRecord,
    FloatingPose,
    IntrinsicsColumn,
    JsonObject,
    PoseColumn,
    camera_name,
    load_episode_record,
    load_priors,
)
from .tables import Column, EpisodeFiles, LeRobotTables

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
    from torch import Tensor

    from r4r.data import priors as checked_priors
    from r4r.odometry.legged import LeggedOdometry
    from r4r.rago.robot import Robot
    from r4r.types import RGB, Mat3x3, Mat4x4

# OpenCV camera axes (x right, y down, z forward) in x-forward, y-left, z-up camera axes
FORWARD_LEFT_UP_FROM_OPENCV = torch.tensor(
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=torch.float64
)


def video_key(keys: Sequence[str], name: str) -> str:
    """The video key among `keys` of the camera `name` (`camera_name`'s inverse)."""

    return next(k for k in keys if camera_name(k) == name)


@dataclass(frozen=True, slots=True)
class _Root:
    """What every episode of a root shares: its tables, `meta/robot.json` and priors."""

    tables: LeRobotTables
    robot: JsonObject
    priors: DatasetPriors


def robot_record(root: Path) -> JsonObject:
    """The root's `meta/robot.json`; a root delivered without one (no description, no joint
    map: robocasa365, robotwin-unified) gets an empty record on `observation.state`, and its
    priors must then give the `description` and the `joints`."""

    path = root / "meta" / "robot.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"state": {"feature": "observation.state", "arms": []}, "cameras": []}


@functools.cache
def _root(root: Path) -> _Root:
    """A dataset root opened once per process (episodes of a run reuse its reads).

    A root without `meta/robot.json` (kai0, robocasa365, robotwin-unified) gets the default
    record of `robot_record`: its priors then name the description and every joint.
    """

    robot = robot_record(root)
    priors = load_priors(root)
    if not (root / "meta" / "robot.json").exists() and not priors.description:
        raise ValueError(f"{root}: no meta/robot.json, so the priors must give a description")
    tables = LeRobotTables(
        root,
        side=priors.side_directory,
        starts=priors.video_starts_path,
        recovery=priors.gripper_recovery_config,
        reading=priors.finger_reading_configs,
        grid_timestamps=priors.timestamps_from_frame_index,
    )
    return _Root(tables, robot, priors)


@functools.cache
def _groups(root: Path) -> tuple[np.ndarray, list[str | None]]:
    """Each episode's priors group (`priors.groups` and their `match`): the episode indices
    and their groups (None: no group matched), in episode order."""

    import numpy as np

    opened = _root(root)
    matches = opened.priors.group_matches()
    stats = {m.stat for conditions in matches.values() for m in conditions}
    statistics = {s: opened.tables.episode_statistic(s) for s in stats}
    episodes = next(iter(statistics.values()))[0]
    names = np.full(len(episodes), None, dtype=object)
    for name, conditions in matches.items():  # file order: the first matching group takes it
        inside = np.array([n is None for n in names], dtype=bool)
        for match in conditions:
            inside &= match.matches(statistics[match.stat][1])
        names[inside] = name
    return episodes, names.tolist()


def episode_group(root: Path, episode: int) -> str | None:
    """The priors group `episode` belongs to (None: the dataset-level priors)."""

    import numpy as np

    if not _root(root).priors.groups:
        return None
    episodes, names = _groups(root)
    i = int(np.searchsorted(episodes, episode))
    return names[i] if i < len(episodes) and episodes[i] == episode else None


@functools.cache
def _episode_priors(
    root: Path,
    group: str | None,
    station: str | None,
    camera_stations: tuple[tuple[str, str], ...] = (),
) -> DatasetPriors:
    """The priors of an episode of `group`, `station` and per-camera stations (camera,
    station) (parsed once per process)."""

    return _root(root).priors.for_episode(group, station, dict(camera_stations))


def _removed_already(root: Path) -> dict[int, tuple[int, str]]:
    """A view of a published root (`r4r.source_view`): the episodes its export removed (absent
    from the view, still excluded); else none."""

    from r4r.source_view import is_view, removed

    return removed(root) if is_view(root) else {}


@functools.cache
def excluded_episodes(root: Path) -> frozenset[int]:
    """The episodes the priors' `exclude` leaves out of produce and the export: those whose
    delivered `meta/episodes` value of its `column` is one of its `values` (empty: none), and
    in a view of a published root those its export removed already."""

    return frozenset(_rule_excluded(root)) | frozenset(_removed_already(root))


def _rule_excluded(root: Path) -> frozenset[int]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    rule = load_priors(root).exclude
    if not rule:
        return frozenset()
    values = pa.array([str(v) for v in rule["values"]])
    found: set[int] = set()
    for path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        # `column` may be `episode_index` itself (episodes named one by one)
        table = pq.read_table(path, columns=list(dict.fromkeys(["episode_index", rule["column"]])))
        hit = pc.is_in(table[rule["column"]].cast(pa.string()), value_set=values)
        found |= {int(e) for e in table.filter(hit)["episode_index"].to_pylist()}
    return frozenset(found)


def excluded_reasons(root: Path) -> dict[int, str]:
    """Each excluded episode (`excluded_episodes`) -> its class: the priors' `exclude.reasons`
    entry naming its value of the rule's column, else `excluded`."""

    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    found: dict[int, str] = {e: c for e, (_, c) in _removed_already(root).items()}
    rule = load_priors(root).exclude
    if not rule:
        return found
    of_value = {
        str(v): name for name, listed in (rule.get("reasons") or {}).items() for v in listed
    }
    values = pa.array([str(v) for v in rule["values"]])
    for path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        table = pq.read_table(path, columns=list(dict.fromkeys(["episode_index", rule["column"]])))
        column = table[rule["column"]].cast(pa.string())
        hit = table.filter(pc.is_in(column, value_set=values))
        for episode, value in zip(
            hit["episode_index"].to_pylist(),
            hit[rule["column"]].cast(pa.string()).to_pylist(),
            strict=True,
        ):
            found[int(episode)] = of_value.get(value, "excluded")
    return found


def produce_excluded(root: Path) -> frozenset[int]:
    """The excluded episodes `r4r produce` leaves out: `excluded_episodes`, none when the
    priors' `exclude` is `export_only` (the export alone drops them)."""

    rule = load_priors(root).exclude
    if rule and rule.get("export_only"):  # the removed ones are not in a view at all
        return frozenset(_removed_already(root))
    return excluded_episodes(root)


def episode_count(root: Path) -> int:
    """How many episodes the dataset root holds (`meta/info.json`)."""

    return _root(root).tables.total_episodes


def dataset_features(root: Path) -> JsonObject:
    """The root's features (`meta/info.json`) with those of its priors' side table."""

    return _root(root).tables.features


def camera_names(root: Path) -> tuple[tuple[str, ...], frozenset[str]]:
    """The cameras every command uses (video features that are not depth maps, not ignored by
    the priors) and those of them that move, as `load_episode` decides (dataset-level priors)."""

    opened = _root(root)
    names, moving = [], set()
    for key in opened.tables.video_keys:
        info = opened.tables.features[key].get("info", {})
        name = camera_name(key)
        prior = opened.priors.cameras.get(name, CameraPrior())
        if info.get("is_depth_map", False) or prior.ignore:
            continue
        names.append(name)
        stream = _camera(key, info, None, prior, torch.empty(0, 3, 0, 0), (0, 0))
        if stream.moving:
            moving.add(name)
    return tuple(names), frozenset(moving)


@functools.cache
def simulated(root: Path) -> bool | None:
    """Whether the dataset root is simulated (its `meta/episodes`; None when unsaid)."""

    return _root(root).tables.simulated()


def load_episode(
    root: Path, episode: int, stride: int = 1, decode: tuple[str, ...] | None = None
) -> Episode[int, int]:
    """Every `stride`-th timestep of `episode` from the dataset root `root`.

    Only the cameras in `decode` get frames (all when None); the others come with none.
    """

    opened = _root(root)
    tables, robot = opened.tables, opened.robot
    record = load_episode_record(root, episode)
    # The episode's group (a dataset mixing robots), then its station's own mounts and bodies
    # (priors `groups`, `stations`) on top of the dataset's, then each camera's own station
    group = episode_group(root, episode)
    own = {} if record is None else record.camera_stations
    priors = _episode_priors(
        root, group, None if record is None else record.station, tuple(sorted(own.items()))
    )
    if record is not None:  # the episode's own joint offsets, root corrections and lag
        priors = priors.with_joint_offsets(record.joint_offsets)
        priors = priors.with_body_corrections(record.body_corrections)
        priors = priors.with_time_offset(record.time_offset)
    keys = [
        key
        for key in tables.video_keys
        if not tables.features[key].get("info", {}).get("is_depth_map", False)
        and not priors.cameras.get(camera_name(key), CameraPrior()).ignore
    ]
    feature = priors.state_feature or _state_feature(robot)
    every = tables.rows(episode, _needed(keys, feature, priors, record))
    timestamps = cast("Tensor", every["timestamp"])[::stride].tolist()
    priors = _with_record_offsets(root, robot, priors, every, feature)

    links = {c["key"]: c["urdf_link"] for c in robot.get("cameras", [])}
    files = tables.files(episode) if decode is None or decode else None
    cameras = []
    for key in keys:
        name = camera_name(key)
        prior = priors.cameras.get(name, CameraPrior())
        info = tables.features[key].get("info", {})
        height, width = prior.image_size(tuple(tables.features[key]["shape"][:2]))
        frames = torch.empty(0, 3, 0, 0)
        if decode is None or name in decode:
            assert files is not None
            if prior.cropped:  # frame by frame: whole 4K frames of an episode do not fit
                times = files.times(key, timestamps)
                tolerance = 0.5 * files.rates.get(key, 1.0) / tables.fps
                frames = seek_frames(files.videos[key][0], times, tolerance, view=prior)
            else:
                frames = _decode(files, key, timestamps, tables.fps, prior)
            height, width = frames.shape[-2:]
        stream = _camera(key, info, links.get(key), prior, frames, (height, width))
        if record is not None and name in record.intrinsics:
            fx, fy, cx, cy = record.intrinsics[name]
            k = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float64)
            stream = replace(stream, intrinsics=k)
        elif prior.intrinsics is not None:
            recorded = prior.intrinsics.column
            column = _columns(cast("Mapping[str, Tensor]", every), recorded)
            k = _recorded_intrinsics(column, prior.intrinsics, tables.features[key]["shape"][:2])
            stream = replace(stream, intrinsics=k)
        elif prior.principal is not None and prior.focal is not None:
            fx, (cx, cy) = prior.focal, prior.principal
            k = [[fx, 0, cx], [0, fx * prior.aspect, cy], [0, 0, 1]]
            stream = replace(stream, intrinsics=torch.tensor(k, dtype=torch.float64))
        # A static camera's pose in the base frame, or a moving camera's mount on its link
        if record is not None and name in record.poses:
            x, y, z, *q = record.poses[name]
            rotation = se3.quaternion_to_matrix(torch.tensor(q, dtype=torch.float64))
            position = torch.tensor([x, y, z], dtype=torch.float64)
            # a moving camera's turns within the episode (keyframes), none when not recorded
            pose = se3.from_rotation_translation(rotation, position)
            stream = replace(stream, pose=pose, turns=record.turns.get(name, ()))
        elif prior.pose is not None and prior.pose.layout == "record":
            # The episode's first row: JSON text, or x, y, z, qw, qx, qy, qz
            text = cast("list[str]", every[prior.pose.column])[0]
            stream = replace(stream, pose=recorded_pose(text, prior.pose))
        if record is not None and name in record.pose_shifts:
            stream = replace(stream, pose_shift=record.pose_shifts[name])
        cameras.append(stream)
    cameras = _world_cameras(cameras, every, priors, record, robot, root, feature)
    cameras = [_corrected(c) for c in cameras]
    joints = priors.joint_map(_joints(robot, priors.replaced))
    filled: dict[str, list[tuple[int, int]]] = {}
    state, base_motion = _measurements(every, priors, feature, stride, joints, filled)
    if priors.base_odometry is not None and priors.base_odometry.kind == "legged":
        priors, base_motion = _legged_base(root, robot, priors, every, joints, feature, stride)
    return Episode(
        name=f"{root.name}/episode_{episode:06d}",
        fps=tables.fps / stride,
        state=state,
        joints=joints,
        robot=_description(root, robot, priors),
        cameras=tuple(cameras),
        priors=priors,
        station=None if record is None else record.station,
        camera_stations=own,
        base_motion=base_motion,
        filled=filled,
    )


def _legged_base(
    root: Path,
    robot: JsonObject,
    priors: DatasetPriors,
    every: Mapping[str, Column],
    joints: tuple[JointMap, ...],
    feature: str | tuple[str, ...],
    stride: int,
) -> tuple[DatasetPriors, Tensor[[int, *Mat4x4]]]:
    """The episode's priors and base motion from legged odometry; a flagged episode fails, or
    with `flagged` "unknown" gets its base pose unknown (`base_pose` false, the identity
    motion: every frame drawn in its base frame)."""

    assert priors.base_odometry is not None
    odometry = legged_odometry(every, priors, _description(root, robot, priors), joints, feature)
    steps = _measured_steps(every, priors, stride)
    if not odometry.flags:
        return priors, odometry.motion[steps]
    if priors.base_odometry.flagged != "unknown":
        raise ValueError(f"legged odometry flagged: {'; '.join(odometry.flags)}")
    eye = torch.eye(4, dtype=odometry.motion.dtype).expand(len(steps), 4, 4)
    return replace(priors, base_pose=False), eye


def _with_record_offsets(
    root: Path,
    robot: JsonObject,
    priors: DatasetPriors,
    every: Mapping[str, Column],
    feature: str | tuple[str, ...],
) -> DatasetPriors:
    """`priors` with the episode's offsets of the joints its recorded end-effector poses give
    (priors `record_offsets`, `r4r.data.recorded.record_offsets`); unchanged without them."""

    if priors.record_offsets is None:
        return priors
    from .recorded import record_offsets

    tensors = cast("Mapping[str, Tensor]", {k: v for k, v in every.items() if torch.is_tensor(v)})
    fitted = record_offsets(
        tensors,
        _columns(tensors, feature),
        priors.joint_map(_joints(robot, priors.replaced)),
        _description(root, robot, priors),
        priors,
    )
    return priors.with_joint_offsets(fitted)


def _corrected(stream: CameraStream[int, int, int]) -> CameraStream[int, int, int]:
    """`stream` with its priors' `pose_correction` applied on top of a recorded pose (the
    camera's own frame: pose · correction); unchanged without a recorded pose or a correction."""

    correction = stream.prior.pose_correction
    if correction is None or stream.pose is None:
        return stream
    x, y, z, *q = correction
    rotation = se3.quaternion_to_matrix(torch.tensor(q, dtype=torch.float64))
    offset = se3.from_rotation_translation(rotation, torch.tensor([x, y, z], dtype=torch.float64))
    return replace(stream, pose=stream.pose.to(torch.float64) @ offset)


def _world_cameras(
    cameras: list[CameraStream[int, int, int]],
    every: Mapping[str, Column],
    priors: DatasetPriors,
    record: EpisodeRecord | None,
    robot: JsonObject,
    root: Path,
    feature: str | tuple[str, ...],
) -> list[CameraStream[int, int, int]]:
    """`cameras` with those recorded in a world frame placed in the base frame (or on their
    link) for this episode (`r4r.data.recorded`); an episodes table pose takes precedence."""

    from .recorded import base_frame_poses, base_mounts, world_from_base, world_from_camera

    measured = {
        c.name: world_from_camera(cast("Tensor", every[c.prior.pose.column]), c.prior.pose)
        for c in cameras
        if c.prior.pose is not None
        and c.prior.pose.layout == "base_from_camera"
        and (record is None or c.name not in record.poses)
    }
    if measured:
        state = _columns(cast("Mapping[str, Tensor]", every), feature)
        joints = priors.joint_map(_joints(robot, priors.replaced))
        links = {c.name: c.mount if c.moving else None for c in cameras if c.name in measured}
        offsets = {
            c.name: c.prior.pose.offset for c in cameras if c.prior.pose and c.name in measured
        }
        kinematics = priors.kinematics
        placed = base_mounts(
            measured,
            links,
            offsets,
            state,
            joints,
            _description(root, robot, priors),
            joint_offsets={} if kinematics is None else kinematics.offsets,
        )
        cameras = [replace(c, pose=placed[c.name]) if c.name in placed else c for c in cameras]
    world = {
        c.name: world_from_camera(cast("Tensor", every[c.prior.pose.column]), c.prior.pose)
        for c in cameras
        if c.prior.pose is not None
        and c.prior.pose.layout in ("world_to_camera", "world_from_camera")
        and (record is None or c.name not in record.poses)
    }
    if not world:
        return cameras
    anchor = priors.world_anchor
    if anchor is None or anchor not in world:
        raise ValueError(
            f"{root}: cameras recorded in a world frame need a `world_anchor` among them"
        )
    links = {c.name: c.mount if c.moving else None for c in cameras if c.name in world}
    state = _columns(cast("Mapping[str, Tensor]", every), feature)
    joints = priors.joint_map(_joints(robot, priors.replaced))
    base = None
    if priors.world_base is not None:
        base = world_from_base(cast("Tensor", every[priors.world_base.column]), priors.world_base)
    placed = base_frame_poses(
        world, links, anchor, state, joints, _description(root, robot, priors), base=base
    )
    return [replace(c, pose=placed[c.name]) if c.name in placed else c for c in cameras]


def _decode(
    files: EpisodeFiles, key: str, timestamps: list[float], fps: float, prior: CameraPrior
) -> Tensor[[int, *RGB, int, int]]:
    """uint8 frames of video `key` at each episode timestamp `t` (seconds), each within half a
    frame period (at the video's own rate, `EpisodeFiles.rates`); at the camera's `resolution`
    when its priors give one (their pixel values are at it, scaled from `meta/info.json`'s)."""

    from lerobot.datasets.video_utils import decode_video_frames

    tolerance = files.rates.get(key, 1.0) / fps / 2
    times = files.times(key, timestamps)
    path = files.videos[key][0]
    frames = decode_video_frames(path, times, tolerance, "pyav", return_uint8=True)
    size = (frames.shape[-1], frames.shape[-2])
    if prior.resolution is not None and len(frames) and size != tuple(prior.resolution):
        raise ValueError(
            f"{path}: decodes at {size[0]}x{size[1]}, the priors' values are at"
            f" {prior.resolution[0]}x{prior.resolution[1]} (meta/info.json's size)"
        )
    return frames


def keyframes(
    root: Path,
    episode: int,
    frames: Sequence[int],
    cameras: Sequence[str],
    gap: float | None = 1.0,
) -> dict[str, Tensor[[int, *RGB, int, int]]]:
    """uint8 frames of `cameras` at the episode's frame indices `frames` only, each decoded from
    the nearest key frame before it: a few frames cost a few GOPs, not the whole video. `gap`:
    as `seek_frames` (None: seek past any key frame)."""

    opened = _root(root)
    tables = opened.tables
    files = tables.files(episode)
    timestamps = cast("Tensor", tables.rows(episode, ["timestamp"])["timestamp"])
    out = {}
    for name in cameras:
        key = video_key(list(files.videos), name)
        times = files.times(key, [float(timestamps[f]) for f in frames])
        tolerance = 0.5 * files.rates.get(key, 1.0) / tables.fps
        # A camera's crop and size are dataset-level (not per group or station)
        view = opened.priors.cameras.get(name)
        out[name] = seek_frames(files.videos[key][0], times, tolerance, gap, view=view)
    return out


def camera_view(image: np.ndarray, prior: CameraPrior | None) -> np.ndarray:
    """A decoded frame `[H, W, 3]` as the camera sees it: its priors' `crop`, then `size`."""

    if prior is None or not prior.cropped:
        return image
    import cv2

    if prior.crop is not None:
        x, y, w, h = prior.crop
        if y + h > image.shape[0] or x + w > image.shape[1]:
            raise ValueError(f"crop {prior.crop} outside a {image.shape[1]}×{image.shape[0]} video")
        image = image[y : y + h, x : x + w]
    if prior.size is not None and tuple(prior.size) != (image.shape[1], image.shape[0]):
        image = cv2.resize(image, tuple(prior.size), interpolation=cv2.INTER_AREA)
    return image


# Video containers kept open between `seek_frames` calls, per thread, most recent last
_LOCAL = threading.local()


def keep_open(count: int) -> None:
    """Keep the last `count` video files open between `seek_frames` calls in this thread (0:
    close each after use, the default). Episodes stored in one file then share its open and
    index parse: on a remote mount (HF Jobs) that is a round trip per episode saved."""

    _LOCAL.keep = count
    opened = _opened()
    while len(opened) > count:
        opened.pop(next(iter(opened))).close()


def _opened() -> dict:
    if not hasattr(_LOCAL, "open"):
        _LOCAL.open = {}
    return _LOCAL.open


def _container(path: Path) -> tuple[object, bool]:
    """An open container for `path` and whether the caller closes it."""

    import av

    key, keep = str(path), getattr(_LOCAL, "keep", 0)
    if not keep:
        return av.open(key), True
    opened = _opened()
    if key in opened:
        opened[key] = opened.pop(key)  # most recent last
    else:
        opened[key] = av.open(key)
        while len(opened) > keep:
            opened.pop(next(iter(opened))).close()
    return opened[key], False


def seek_frames(
    path: Path,
    times: Sequence[float],
    tolerance: float,
    gap: float | None = 1.0,
    view: CameraPrior | None = None,
) -> Tensor[[int, *RGB, int, int]]:
    """uint8 RGB frames of a video file at increasing `times` (seconds): the first frame at or
    after `time − tolerance` for each. Decoding seeks to the key frame before a time, then runs
    forward; a time less than `gap` seconds ahead is reached by decoding on, without a seek.
    `gap` None: a seek whenever a key frame lies before the time (the smallest spacing of the
    key frames seen so far, 1 s until two are seen): sparse frames of a video with short GOPs
    (RealOmni: a key frame every 8 frames, frames 16 apart) decode a part of a GOP each, not
    every frame between them. The frames are the same either way (a seek lands on a key frame).
    `view`: a camera prior whose `crop` and `size` apply to every frame as it is decoded."""

    import numpy as np

    images = []
    container, owned = _container(path)
    try:
        stream = container.streams.video[0]  # type: ignore[attr-defined]
        if view is not None and view.cropped:
            stream.thread_type = "AUTO"  # large (4K) videos: decode on several threads
        base = float(stream.time_base or 1.0)
        decoded = None  # the open decoder and the time of its last frame
        keys: list[float] = []  # key frame times seen (`gap` None)
        spacing = 1.0 if gap is None else gap
        for time in times:
            if decoded is None or not decoded[1] < time - tolerance < decoded[1] + spacing:
                container.seek(int(max(time - tolerance, 0.0) / base), stream=stream)
                decoded = (container.decode(stream), -math.inf)
            image = None
            for frame in decoded[0]:
                image = frame
                decoded = (decoded[0], frame.pts * base if frame.pts is not None else decoded[1])
                if gap is None and frame.key_frame and frame.pts is not None:
                    if keys and decoded[1] > keys[-1]:
                        spacing = min(spacing, decoded[1] - keys[-1])
                    keys.append(decoded[1])
                if decoded[1] >= time - tolerance:
                    break
            if image is None:
                raise ValueError(f"{path}: no frame at {time:.3f} s")
            images.append(camera_view(image.to_ndarray(format="rgb24"), view))
    finally:
        if owned:
            container.close()  # type: ignore[attr-defined]
    return rearrange(torch.from_numpy(np.stack(images)), "n h w c -> n c h w")


def _needed(
    keys: list[str],
    feature: str | tuple[str, ...],
    priors: DatasetPriors,
    record: EpisodeRecord | None,
) -> list[str]:
    """The data columns an episode needs: timestamps, the state, the base's odometry and the
    cameras' recorded intrinsics and poses that no episodes table gives."""

    names = ["timestamp", *((feature,) if isinstance(feature, str) else feature)]
    for pose in priors.floating:
        if pose.posed_later:
            continue
        names += [pose.feature, *pose.chunks, *(() if pose.step is None else (pose.step[0],))]
        names += [pose.confidence] if pose.confidence else []
    odometry = priors.base_odometry
    if odometry is not None:
        names += (odometry.feature,) if isinstance(odometry.feature, str) else odometry.feature
        names += [odometry.speed_feature] if odometry.speed_feature else []
    if priors.record_offsets is not None:
        for arm in priors.ee_record.values():
            names += (arm["feature"],) if isinstance(arm["feature"], str) else arm["feature"]
    for key in keys:
        name = camera_name(key)
        prior = priors.cameras.get(name, CameraPrior())
        if prior.intrinsics is not None and (record is None or name not in record.intrinsics):
            names.append(prior.intrinsics.column)
        if prior.pose is not None and (record is None or name not in record.poses):
            names.append(prior.pose.column)
    if priors.world_base is not None:
        names.append(priors.world_base.column)
    return list(dict.fromkeys(names))


def _measurements(
    every: Mapping[str, Column],
    priors: DatasetPriors,
    feature: str | tuple[str, ...],
    stride: int,
    joints: tuple[JointMap, ...] = (),
    filled: dict[str, list[tuple[int, int]]] | None = None,
) -> tuple[Tensor[[int, int]], Tensor[[int, *Mat4x4]] | None]:
    """The robot's state and base motion at every `stride`-th frame of the episode `every`.

    Both are measured with the joints: frame t's come from frame t + `state_shift` (a known
    video/joint-state offset, in frames at the dataset's rate whatever the stride), clamped.
    A low-rate column (a joint map's `period`) is first interpolated between its samples over
    the episode's every row (`r4r.replay.resampled`, as the replayer does). `filled`, when
    given, receives per floating pose (`floating_name`) the runs (first measured step, count)
    whose lost record was interpolated (`_floating`).
    """

    index = _measured_steps(every, priors, stride)
    # Text columns (e.g. JSON records) come as lists: only tensors are measurements
    rows = {name: column[index] for name, column in every.items() if torch.is_tensor(column)}
    odometry = priors.base_odometry
    recorded = odometry is not None and odometry.kind != "legged"  # legged: `legged_odometry`
    state = _columns(every, feature)
    periods = {j.index: j.period for j in joints if j.period}
    if periods:
        from r4r.replay import resampled

        state = state.clone()
        for column, period in periods.items():
            state[:, column] = torch.from_numpy(resampled(state[:, column].numpy(), period))
    state = state[index]
    for k, pose in enumerate(priors.floating):
        joints6, bridged = _floating(every, pose, index)
        state = torch.cat([state, joints6], dim=1)
        if filled is not None and bridged.any():
            filled[floating_name(pose, k)] = _runs(bridged)
    return state, _base_motion(priors, rows) if recorded else None


def floating_name(pose: FloatingPose, k: int) -> str:
    """A floating pose's name in the episode record: its own `name`, else `device<k>`."""

    return pose.name or f"device{k}"


def _runs(mask: Tensor[[int]]) -> list[tuple[int, int]]:
    """The runs of true values of `mask`: (first index, count)."""

    edges = torch.diff(torch.cat([mask.new_zeros(1), mask, mask.new_zeros(1)]).int())
    starts = torch.nonzero(edges == 1).flatten().tolist()
    ends = torch.nonzero(edges == -1).flatten().tolist()
    return [(a, b - a) for a, b in zip(starts, ends, strict=True)]


# Lost-tracking gaps of at most this many frames (~0.33 s at 30 fps) between two recorded
# poses are interpolated (priors `floating` `fill`, 0: never); longer gaps stay NaN
FILL_FRAMES = 10


def _filled(
    rotation: Tensor[[int, 3, 3]], position: Tensor[[int, 3]], longest: int
) -> tuple[Tensor[[int, 3, 3]], Tensor[[int, 3]], Tensor[[int]]]:
    """Interior runs of lost frames (non-finite rotation or position) of at most `longest`
    frames, with a recorded pose on both sides, interpolated between those two poses: the
    position linearly, the rotation along the geodesic (`R_a exp(s log(R_a^T R_b))`), at the
    run's share of the way s. Also the mask of the interpolated frames."""

    lost = ~(rotation.isfinite().all((1, 2)) & position.isfinite().all(1))
    done = torch.zeros_like(lost)
    if longest <= 0 or not lost.any():
        return rotation, position, done
    rotation, position = rotation.clone(), position.clone()
    for start, count in _runs(lost):
        a, b = start - 1, start + count
        if count > longest or a < 0 or b >= len(lost):
            continue
        s = torch.arange(1, count + 1, dtype=position.dtype) / (count + 1)
        position[start:b] = position[a] + s[:, None] * (position[b] - position[a])
        turn = se3.so3_log(rotation[a].T @ rotation[b])
        rotation[start:b] = rotation[a] @ se3.so3_exp(s[:, None] * turn)
        done[start:b] = True
    return rotation, position, done


def _floating(
    every: Mapping[str, Column], pose: FloatingPose, index: Tensor[[int]]
) -> tuple[Tensor[[int, 6]], Tensor[[int]]]:
    """A recorded 6-DoF pose as the joints of a floating chain at the rows `index` of the
    episode `every`: x, y, z (m), then yaw, pitch, roll of `Rz Ry Rx` (rad, unwrapped over those
    rows; priors `floating`). A frame whose orientation is not finite or all zeros where zeros
    are no rotation (a quaternion, a matrix), or whose position is not finite (the tracker lost
    the device: RealOmni writes zero quaternions and `state_valid` false, DiverseUMI NaN) is not
    a pose: its six columns are NaN, so the chain's
    bodies and cameras have no pose there. A pose recorded per tracking chunk is first moved
    into the episode's reference chunk (`_bridged`). Then a short gap of lost frames between
    two recorded poses (at most `pose.fill`, default `FILL_FRAMES`) is interpolated
    (`_filled`); also returned: which of the rows `index` were interpolated."""

    if pose.posed_later:  # posed after the reconstruction (`FloatingPose.posed_later`)
        return torch.full((len(index), 6), torch.nan), torch.zeros(len(index), dtype=torch.bool)
    values = _columns(every, pose.feature)
    position = pose.scale * values[:, list(pose.position)]
    orientation = values[:, list(pose.orientation)]
    lost = ~orientation.isfinite().all(1) | ~position.isfinite().all(1)
    if not pose.rotation.startswith(("rpy", "euler", "rotvec")):  # zeros are no quaternion
        lost |= orientation.abs().sum(1) == 0
    if pose.confidence:
        lost |= ~(_columns(every, pose.confidence)[:, 0] >= pose.min_confidence)
    if pose.frozen and len(values) > 1:
        record = values[:, [*pose.position, *pose.orientation]]
        lost[1:] |= (record[1:] == record[:-1]).all(1)
    rotation = rotations.from_columns(orientation, pose.rotation)
    rotation[lost] = torch.nan
    position = position.masked_fill(lost[:, None], torch.nan)
    if pose.chunks and pose.step is not None:
        step = _columns(every, pose.step[0])[:, list(pose.step[1])]
        step[:, :3] *= pose.scale
        chunks = [_columns(every, name)[:, 0].long() for name in pose.chunks]
        rotation, position = _bridged(rotation, position, chunks, step)
    longest = FILL_FRAMES if pose.fill is None else pose.fill
    rotation, position, done = _filled(rotation, position, longest)
    rotation, position = rotation[index], position[index]
    if pose.world_rotation is not None:
        q = torch.tensor(pose.world_rotation, dtype=rotation.dtype)
        q = q / q.norm()
        rw = se3.quaternion_to_matrix(q)
        rotation = rw @ rotation
        position = position @ rw.T
    return torch.cat([position, rotations.zyx_angles(rotation)], dim=1), done[index]


BRIDGE_FRAMES = 15  # a chunk change is bridged by at most this many recorded steps


def _bridged(
    rotation: Tensor[[int, 3, 3]],
    position: Tensor[[int, 3]],
    chunks: list[Tensor[[int]]],
    step: Tensor[[int, 6]],
) -> tuple[Tensor[[int, 3, 3]], Tensor[[int, 3]]]:
    """A pose recorded per tracking chunk (`chunks[0]` its chunk id per frame, each chunk in its
    own world frame) moved into the reference chunk: the most common id over all `chunks`. At
    each chunk change k -> k+1 the last pose of the old chunk (frame i <= k) is carried to the
    first pose of the new one (frame j > k) by the recorded local steps i..j-1 (`step`:
    translation in the device's frame, rotation vector), at most `BRIDGE_FRAMES` of them, all
    finite; that gives the new chunk's frame in the old one. Chunks are joined to the reference
    through these links, the first link found per pair; frames of a chunk never joined, or of no
    chunk (id < 0), are NaN."""

    own = chunks[0]
    votes = torch.cat(chunks)
    votes = votes[votes >= 0]
    if votes.numel() == 0:
        return rotation.clone().fill_(torch.nan), position.clone().fill_(torch.nan)
    ids, counts = votes.unique(return_counts=True)
    reference = int(ids[counts.argmax()])
    valid = rotation.isfinite().all((1, 2)) & position.isfinite().all(1) & (own >= 0)
    links: dict[tuple[int, int], Tensor[[4, 4]]] = {}  # (a, b): chunk b's frame in chunk a's
    count = len(own)
    for k in torch.nonzero(own[1:] != own[:-1]).flatten().tolist():
        a, b = int(own[k]), int(own[k + 1])
        if a < 0 or b < 0 or (a, b) in links:
            continue
        old = [i for i in range(k, max(k - BRIDGE_FRAMES, -1), -1) if own[i] == a and valid[i]]
        new = [
            j for j in range(k + 1, min(k + 1 + BRIDGE_FRAMES, count)) if own[j] == b and valid[j]
        ]
        if not old or not new or new[0] - old[0] > BRIDGE_FRAMES:
            continue
        i, j = old[0], new[0]
        if not step[i:j].isfinite().all():
            continue
        carried = se3.from_rotation_translation(rotation[i], position[i])
        for s in range(i, j):
            carried = carried @ se3.from_rotation_translation(se3.so3_exp(step[s, 3:]), step[s, :3])
        link = carried @ se3.inverse(se3.from_rotation_translation(rotation[j], position[j]))
        links[(a, b)] = link
        links.setdefault((b, a), se3.inverse(link))
    placed = {reference: torch.eye(4, dtype=rotation.dtype)}
    frontier = [reference]
    while frontier:  # breadth first: each chunk through the fewest links
        a = frontier.pop(0)
        for (x, b), link in links.items():
            if x == a and b not in placed:
                placed[b] = placed[a] @ link
                frontier.append(b)
    rotation, position = rotation.clone(), position.clone()
    joined = torch.zeros(count, dtype=torch.bool)
    for chunk, frame in placed.items():
        rows = own == chunk
        rotation[rows] = frame[:3, :3] @ rotation[rows]
        position[rows] = position[rows] @ frame[:3, :3].T + frame[:3, 3]
        joined |= rows
    rotation[~joined] = torch.nan
    position[~joined] = torch.nan
    return rotation, position


def _measured_steps(
    every: Mapping[str, Column], priors: DatasetPriors, stride: int
) -> Tensor[[int]]:
    """The rows measured with every `stride`-th frame: frame t's from row t + `state_shift`."""

    count = len(every["timestamp"])
    return (torch.arange(0, count, stride) + priors.state_shift).clamp(0, count - 1)


def episode_legged_odometry(root: Path, episode: int) -> LeggedOdometry[int, int]:
    """One episode's legged odometry (`legged_odometry`) from its recorded state alone, with
    its flags, without reading any video (the `legged_odometry` setup stage)."""

    opened = _root(root)
    tables, robot = opened.tables, opened.robot
    record = load_episode_record(root, episode)
    own = {} if record is None else record.camera_stations
    priors = _episode_priors(
        root,
        episode_group(root, episode),
        None if record is None else record.station,
        tuple(sorted(own.items())),
    )
    odometry = priors.base_odometry
    if odometry is None or odometry.kind != "legged":
        raise ValueError(f"episode {episode}: its priors have no legged base_odometry")
    feature = priors.state_feature or _state_feature(robot)
    every = tables.rows(episode, _needed([], feature, priors, record))
    description = _description(root, robot, priors)
    joints = priors.joint_map(_joints(robot, priors.replaced))
    return legged_odometry(every, priors, description, joints, feature)


def legged_odometry(
    every: Mapping[str, Column],
    priors: DatasetPriors,
    description: Path,
    joints: tuple[JointMap, ...],
    feature: str | tuple[str, ...],
) -> LeggedOdometry[int, int]:
    """The base's motion from the legs and the IMU (`base_odometry` kind `legged`,
    `r4r.odometry.legged`) at every row of the episode `every` (all of them: the estimate
    integrates step by step), from its joint state `feature` mapped by `joints` onto
    `description`."""

    from r4r.odometry.legged import episode_odometry
    from r4r.rago.robot import qpos_from_state

    spec = priors.base_odometry
    assert spec is not None and spec.kind == "legged"
    rows = {name: column for name, column in every.items() if torch.is_tensor(column)}
    values = _columns(rows, spec.feature)
    robot = _legs_robot(description)
    qpos = qpos_from_state(robot, _columns(rows, feature), joints)
    signs = torch.tensor(spec.load_signs or [1.0] * len(spec.feet), dtype=values.dtype)
    gyro = values[:, list(spec.gyro_columns)] if spec.gyro_columns else None
    return episode_odometry(
        robot,
        qpos,
        _odometry_base(priors, robot),
        spec.feet,
        values[:, list(spec.columns)],
        values[:, list(spec.load_columns)] * signs,
        rows["timestamp"].double(),
        gyro,
    )


@functools.cache
def _legs_robot(description: Path) -> Robot[int, int, int]:
    """A description compiled once per process for legged odometry (no cameras or mounts)."""

    from r4r.rago.robot import load_robot

    return load_robot(description)


def _odometry_base(priors: DatasetPriors, robot: Robot[int, int, int]) -> str:
    """The body the odometry moves: the priors' frame-scope body nearest the root (as the
    reconstruction applies it, `r4r.reconstruction.moving_base`), else the root body."""

    frame = [robot.body(n) for n, b in priors.bodies.items() if b.scope == "frame"]
    return robot.body_names[min(frame) if frame else robot.body_parent.index(0, 1)]


def _recorded_intrinsics(
    values: Tensor[[int, int]], source: IntrinsicsColumn, size: tuple[int, int]
) -> Tensor[[*Mat3x3]]:
    """A camera's K at the video resolution `size` (height, width) from its recorded column
    (rows: flattened K or fx, fy, cx, cy; the episode's first finite, non-zero row is used).

    `stretch`: each axis resized, `f' = f · s`, `c' = (c + ½) · s − ½`, `s = video / given`;
    `height`: one scale `s = H / H_given` on both focals, the principal point at the image
    centre `((W − 1)/2, (H − 1)/2)` (same vertical FOV). Pixel centres at integer coordinates.
    """

    finite = values.isfinite().all(1) & (values.abs().sum(1) > 0)
    if not finite.any():
        raise ValueError(f"{source.column}: no finite, non-zero intrinsics in this episode")
    row = values[int(finite.nonzero()[0, 0])]
    if source.layout == "matrix":
        fx, fy, cx, cy = (float(row[i]) for i in (0, 4, 2, 5))
    else:
        fx, fy, cx, cy = (float(v) for v in row[:4])
    recorded = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float64)
    height, width = size
    given_width, given_height = source.size or (width, height)
    if source.resize == "stretch":
        return camera.resize_intrinsics(recorded, width / given_width, height / given_height)
    scale = height / given_height
    intrinsics = camera.resize_intrinsics(recorded, scale, scale)
    intrinsics[0, 2], intrinsics[1, 2] = (width - 1) / 2, (height - 1) / 2
    return intrinsics


def recorded_pose(text: str | Tensor[[int]], source: PoseColumn) -> Tensor[[*Mat4x4]]:
    """A camera's recorded `world_from_camera` (OpenCV axes) from one row of its column. A JSON
    string is walked along the source's path; a numeric row is x, y, z, qw, qx, qy, qz."""

    if isinstance(text, str):
        item = json.loads(text)
        for step in source.path:
            key, _, value = step.partition("=")
            item = next(i for i in item if str(i[key]) == value) if value else item[key]
    else:
        values = torch.as_tensor(text, dtype=torch.float64).flatten()
        item = {"position": values[:3].tolist(), "orientation": values[3:7].tolist()}
    q = torch.tensor(item["orientation"], dtype=torch.float64)
    rotation = se3.quaternion_to_matrix(q / q.norm())
    if source.axes == "forward_left_up":
        rotation = rotation @ FORWARD_LEFT_UP_FROM_OPENCV.to(rotation)
    position = torch.tensor(item["position"], dtype=torch.float64)
    return se3.from_rotation_translation(rotation, position)


def _description(root: Path, robot: JsonObject, priors: DatasetPriors) -> Path:
    """The robot description: the corrected one of the priors, else the delivered one."""

    if priors.description:
        return PRIORS / priors.description
    if "urdf" not in robot:
        raise ValueError(f"{root}: no meta/robot.json description: the priors must name one")
    return root / "meta" / robot["urdf"]


def _state_feature(robot: JsonObject) -> str:
    """The joint-state feature `robot.json` names (`observation.state` without one)."""

    return robot.get("state", {}).get("feature", "observation.state")


def _columns(rows: Mapping[str, Tensor], feature: str | tuple[str, ...]) -> Tensor[[int, int]]:
    """A vector feature's columns as float64 [T, n]; several features are concatenated.

    `rows` is a slice of the dataset: its columns have any rank (bare `Tensor`).
    """

    names = (feature,) if isinstance(feature, str) else feature
    return torch.cat([rows[f].double().reshape(len(rows[f]), -1) for f in names], dim=1)


def _base_motion(priors: DatasetPriors, rows: Mapping[str, Tensor]) -> Tensor[[int, *Mat4x4]]:
    """The base's recorded motion (see `r4r.rago.odometry`) at the loaded timesteps, with the
    priors' fitted correction (`base_odometry.correction`) when there is one."""

    from r4r.rago import odometry

    spec = priors.base_odometry
    assert spec is not None
    motion = _recorded_motion(spec, rows)
    if spec.correction is None:
        return motion
    time = rows["timestamp"].double()
    step = float(time[-1] - time[0]) / max(len(time) - 1, 1)
    # The same OdometryGain seen through r4r.rago's absolute import (one class at run time)
    return odometry.corrected(motion, cast("checked_priors.OdometryGain", spec.correction), step)


def _recorded_motion(spec: BaseOdometry, rows: Mapping[str, Tensor]) -> Tensor[[int, *Mat4x4]]:
    """The base's motion as recorded (no correction)."""

    from r4r.rago import odometry

    values = _columns(rows, spec.feature)[:, list(spec.columns)]
    if spec.kind == "pose" and values.shape[1] == 7:
        return odometry.from_poses_3d(values[:, :3], values[:, 3:])
    if spec.kind == "pose" and values.shape[1] == 6:  # x, y, z, roll, pitch, yaw
        return odometry.from_poses_rpy(values[:, :3], values[:, 3:])
    if spec.kind == "pose":
        # x, y, θ; or x, y, qz, qw (a planar heading as a quaternion about z)
        heading = (
            2 * torch.atan2(values[:, 2], values[:, 3]) if values.shape[1] == 4 else values[:, 2]
        )
        return odometry.from_poses(values[:, 0], values[:, 1], heading)
    if spec.kind == "velocity":
        return odometry.from_velocity(values, rows["timestamp"].double())
    if spec.kind == "swerve":
        speeds = _columns(rows, spec.speed_feature or spec.feature)[:, list(spec.speed_columns)]
        wheels = torch.tensor(spec.wheels, dtype=torch.float64)
        twist = odometry.swerve_twist(values, speeds, wheels, spec.wheel_tolerance)
        return odometry.from_velocity(twist, rows["timestamp"].double())
    assert spec.radius is not None and spec.half_track is not None, "caster: radius, half_track"
    geometry = odometry.CasterGeometry(spec.radius, spec.half_track, spec.offset, spec.signs)
    steering = values[:, 2] if values.shape[1] > 2 else None
    return odometry.from_steps(odometry.caster_steps(values[:, :2], steering, geometry))


def _camera(
    key: str,
    info: JsonObject,
    link: str | None,
    prior: CameraPrior,
    frames: Tensor[[int, *RGB, int, int]],
    size: tuple[int, int],
) -> CameraStream[int, int, int]:
    moving = info.get("camera.mount") == "dynamic"
    if prior.mount is not None:
        moving = prior.mount == "moving"
    # Metadata links are unverified; "world" or a frame name is not a mount
    declared = link or info.get("camera.extrinsics_frame")
    mount = prior.link or (declared if moving and declared != "world" else None)
    return CameraStream(
        name=camera_name(key),
        frames=frames,
        role=prior.role or info.get("camera.role", "other"),
        moving=moving,
        mount=mount,
        side=info.get("camera.side"),
        prior=prior,
        size=size,
    )


def _joints(robot: JsonObject, replaced: frozenset[str] = frozenset()) -> tuple[JointMap, ...]:
    """Arm joints and gripper joints of every arm in `robot.json`, in the description's units.

    Two layouts: `state.arms` (arm joints, then `gripper` entries with their own range) and
    `state.slices` (each joint with its `role`, `unit` and optional `sign`). A joint's
    `joint_ranges` entry (column range → joint range) applies to any joint; without one,
    degrees are converted to radians, radians and metres pass through. `normalised_percent`
    has no fixed mapping (it depends on each robot's calibration): such joints need a mapping
    in the dataset's priors. Joints in `replaced` (set by the priors) are skipped.
    """

    state = robot.get("state", {})
    signs = state.get("joint_signs", {})
    ranges = state.get("joint_ranges", {})
    joints = []
    for arm in state.get("arms", state.get("slices", [])):
        for joint in arm["joints"]:
            name = joint["urdf_joint"]
            if name in replaced:
                continue
            sign = float(joint.get("sign", signs.get(name, 1.0)))
            unit = joint.get("unit", state.get("joint_unit", "rad"))
            if name in ranges:
                source, target = tuple(ranges[name]["from"]), tuple(ranges[name]["to"])
            elif unit == "deg":
                source, target = (0.0, 180.0), (0.0, math.pi)
            elif unit in ("rad", "m"):
                source = target = None
            else:
                raise ValueError(f"{name}: state unit {unit!r} needs a mapping in the priors")
            joints.append(JointMap(name, joint["index"], sign, source, target))
        for gripper in arm.get("gripper", []):
            # No range: the state is already in the joint's units
            source, target = (tuple(gripper[k]) if gripper[k] else None for k in ("from", "to"))
            joints.append(JointMap(gripper["urdf_joint"], gripper["index"], 1.0, source, target))
    return tuple(joints)


def state_feature(root: Path) -> str | tuple[str, ...]:
    """The joint-state feature of a root: the priors' `state_feature`, else robot.json's."""

    opened = _root(root)
    return opened.priors.state_feature or _state_feature(opened.robot)


def episode_columns(
    root: Path, episode: int, features: Sequence[str], stride: int = 1
) -> dict[str, Tensor[[int, int]]]:
    """Every `stride`-th row of numeric `features` of `episode`, as float64 [T, n] (no shift)."""

    rows = _root(root).tables.rows(episode, list(features))
    out = {}
    for name in features:
        column = rows[name]
        assert torch.is_tensor(column), f"{name}: not numeric"
        out[name] = _columns({name: column}, name)[::stride]
    return out


def joint_action(root: Path) -> bool:
    """Whether the dataset's `action` is an absolute joint target in the state's columns: the
    priors say so (`action: joint_absolute`), or its feature info does (`vector.space: joint`,
    `vector.reference: absolute`) with the state's names and shape."""

    opened = _root(root)
    if opened.priors.action == "joint_absolute":
        return True
    if opened.priors.floating:  # joints past the state's columns come from recorded poses
        return False
    features = opened.tables.features
    state = opened.priors.state_feature or _state_feature(opened.robot)
    action = features.get("action")
    if action is None or not isinstance(state, str) or state not in features:
        return False
    info = action.get("info", {})
    return (
        info.get("vector.space") == "joint"
        and info.get("vector.reference") == "absolute"
        and action.get("names") == features[state].get("names")
        and action.get("shape") == features[state].get("shape")
    )


def frame_rate(root: Path) -> float:
    """The dataset root's frame rate (`meta/info.json`, frames per second)."""

    return _root(root).tables.fps
