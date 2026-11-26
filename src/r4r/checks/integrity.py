"""Episode integrity: recording faults found from the delivered tables, cheaply, per episode.

The taxonomy, criteria and severities are in `docs/episode-integrity.md`; this module computes
them. Two passes per dataset root:

1. **scan** (`scan_files`, every episode of the data files it is given, sharded by file): the
   data parquet only (`episode_index`, `frame_index`, `index`, `timestamp`, the joint state,
   the action, tracked poses and their validity columns), vectorised over a whole file. It
   writes raw per-episode metrics (spreads, step speeds, correlations, shares), no verdict.
2. **finalize** (`finalize`, once per root): `meta/episodes` (lengths, indices, video segments),
   the video files' containers (present, readable, long enough), duplicate states, the video
   order recovered from state continuity (`r4r.data.video_order`) with its scene-cut evidence,
   a few decoded frames of sampled episodes (undecodable, black, frozen), optional `r4r check`
   results of a production run (`flags.parquet`: sync, frozen); then the rules, against the
   root's own baselines (what most of its episodes do is by design: a binary gripper, a parked
   arm, a state recorded slower than the video), into one row per episode: a boolean per check,
   the reasons, and the worst severity (`invalid` > `nan` > `flag`).

Every rule leaves out each episode's first and last frame (some deliveries record them wrong).

    r4r integrity DATASET OUT [--shard i/n] [--finalize auto|yes|no|only] [--video-sample 16]
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tyro

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from r4r.data.priors import JsonObject

SEVERITIES = ("invalid", "nan", "flag")
# The raw metrics' version (bumped when a scan metric changes meaning): raw parts of an older
# version are scanned again
SCAN_VERSION = 3
# check -> (severity, what it means); the order is the column order of the output
CHECKS: dict[str, tuple[str, str]] = {
    "data_unreadable": ("invalid", "the episode's data file cannot be read"),
    "index": ("invalid", "rows, frame_index or index disagree with meta/episodes"),
    "timestamps_order": ("invalid", "timestamps go backwards"),
    "timestamps_gaps": ("flag", "duplicate timestamps or gaps over 1.5 frames"),
    "fps_mismatch": ("flag", "mean timestamp step off 1/fps by more than 5 %"),
    "video_missing": ("invalid", "a video file of the episode is missing or empty"),
    "video_truncated": ("invalid", "the episode's segment runs past its video file's end"),
    "video_span": ("flag", "a video segment's span disagrees with the episode's length"),
    "video_undecodable": ("invalid", "sampled frames of the episode do not decode"),
    "video_black": ("invalid", "sampled frames of a camera are black"),
    "video_frozen": ("invalid", "sampled frames of a camera are identical while the state moves"),
    "video_order": ("invalid", "the video segment belongs to another episode (state continuity)"),
    "duplicate_data": ("flag", "the joint state is identical to another episode's"),
    "duplicate_copy": ("flag", "a later copy of an episode with the identical state (its hours count twice); user 2026-11-19: flagged, not invalid, `duplicate_of` names the original"),
    "duplicate_video": ("flag", "a video segment is the same as another episode's"),
    "nonfinite": ("nan", "NaN or inf in the state"),
    "state_frozen": ("invalid", "the whole state is exactly constant"),
    "arm_stale": ("invalid", "an arm's joints are exactly constant while it is commanded"),
    "state_held": ("flag", "long runs of exactly repeated state rows"),
    "jump": ("nan", "non-physical joint step speed (teleport)"),
    "jump_many": ("invalid", "non-physical joint steps on more than 1 % of frames"),
    "limits": ("flag", "joints beyond the description's limits"),
    "gripper_constant": ("nan", "a gripper channel exactly constant where the dataset's move"),
    "gripper_binary": ("nan", "a gripper channel only at its two rails where it is continuous"),
    "gripper_inverted": ("nan", "a gripper channel anti-correlated with its action"),
    "gripper_lag": ("flag", "a gripper channel lagging its action unlike the dataset"),
    "action_sign": ("flag", "joint state anti-correlated with its absolute action"),
    "action_lag": ("flag", "joint state lagging its absolute action unlike the dataset"),
    "action_scale": ("flag", "joint state moving at another scale than its absolute action"),
    "action_mismatch": ("flag", "joint state far from its absolute action, unlike the dataset"),
    "tracking_lost": ("nan", "a tracked pose lost (invalid, zero or non-finite) on frames"),
    "tracking_lost_most": ("invalid", "a tracked pose lost on more than half the frames"),
    "pose_jump": ("nan", "a tracked pose jumps (non-physical speed)"),
    "gravity": ("flag", "a hand's gravity direction wanders in the record's world frame"),
    "sync": ("invalid", "r4r check: the state does not drive the video"),
    "frozen": ("invalid", "r4r check: the arm state never moves while the video does"),
}

# Rules (state units after the joint map: rad, m)
HINGE_SPEED = 10.0  # rad/s: past any arm's joint speed (UR wrists 6.3, Franka 2.6)
SLIDE_SPEED = 3.0  # m/s
TELEPORT = math.pi / 2  # rad in one frame: a joint step no arm makes
TELEPORT_M = 0.25  # m in one frame (slide joints)
JUMP_MANY = 0.01  # share of interior steps with a jump that makes the episode invalid
LIMIT_MARGIN = (0.1, 0.05)  # rad (or m for a slide: 0.02), share of the joint's range
LIMIT_SHARE = 0.01  # share of interior frames out of the limits that flags an episode
HELD_SECONDS = 2.0  # a run of exactly repeated state rows this long (real datasets)
TIMESTAMP_SHARE = 0.01  # share of steps duplicated or gapped that flags
POSE_SPEED = 4.0  # m/s of a tracked hand
POSE_TURN = 6 * math.pi  # rad/s
GRAVITY_RESULTANT = 0.5  # length of the mean world-frame gravity direction under which it wanders
LAG_SECONDS = 0.5  # lag search window
LAGS = (-8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8)  # steps of the ~15 Hz series (`_action_metrics`)
RAIL_TOLERANCE = 0.02  # share of the root's gripper range that still counts as on a rail
RAIL_BETWEEN = 0.02  # largest share of values off both rails in a railed channel
RAIL_SHARE = 0.02  # smallest share on each rail
DESIGN_SHARE = 0.5  # a pattern in at least this share of a root's episodes is by design
ARM_WORKS = 0.1  # rad: the joint spread of an arm used in the episode (a gripper on a resting arm stays put)
HAND_MOVING = 0.3  # m/s: the peak speed of a handheld device that is used, not lying idle
HAND_TRAVEL = 0.03  # m: the position spread of a handheld device that is used
GRIPPER_IDLE_SHARE = 0.15
# checks a root can have systematically (by design or a representation): see `rules`
SYSTEMATIC = ("jump", "pose_jump", "state_held", "gripper_lag", "action_lag", "tracking_lost",
              "nonfinite", "limits", "gripper_constant", "gripper_binary", "gripper_inverted")  # constant gripper channels in this share of a root's episodes: by design
MOVING = 1e-3  # spread (rad or m) under which a joint does not move
BLACK_GREY = 12.0  # mean grey of a black frame
TEXTURED_GREY = 8.0  # grey standard deviation of a view with something in it
FROZEN_GREY = 0.5  # mean absolute grey change between sampled frames of a frozen video
ACTION_MOVE = 0.05  # rad (or m): a joint whose action spreads less is left out of the action stats
# raw metrics copied into the output (`metric/<name>`), for audits
METRICS = ("repeat_run_s", "jump_ratio", "action_corr", "action_lag", "action_slope", "action_error")
MAX_STATES = 20000  # video files whose merge search has more states are not reordered (`_video_order`)
SAMPLE_CAMERAS = 3
SAMPLE_FRAMES = 6


# ------------------------------------------------------------------------------------------
# Layout: what the columns of a root's state, action and tracked poses are
# ------------------------------------------------------------------------------------------


@dataclass(slots=True)
class Joint:
    name: str
    column: int  # in the concatenated state
    sign: float
    source: tuple[float, float] | None
    target: tuple[float, float] | None
    kind: str  # hinge, slide, unknown
    limits: tuple[float, float] | None
    role: str  # arm, finger, other
    arm: str | None

    def mapped(self, x: np.ndarray) -> np.ndarray:
        value = self.sign * x
        if self.source is not None and self.target is not None:
            (s0, s1), (t0, t1) = self.source, self.target
            value = t0 + (value - s0) * (t1 - t0) / (s1 - s0)
        return value


@dataclass(slots=True)
class Pose:
    name: str
    feature: str
    position: tuple[int, int, int]
    orientation: tuple[int, ...]
    rotation: str
    scale: float
    valid: tuple[str, tuple[int, ...]] | None  # a bool feature and its columns for this pose
    imu: tuple[str, tuple[int, int, int]] | None  # accelerometer columns of this pose's device


@dataclass(slots=True)
class Layout:
    features: tuple[str, ...]  # state features, concatenated in this order
    widths: tuple[int, ...]
    names: tuple[str, ...]  # one per state column
    joints: list[Joint] = field(default_factory=list)
    arms: dict[str, list[int]] = field(default_factory=dict)  # arm -> indices in `joints`
    grippers: dict[str, int] = field(default_factory=dict)  # arm -> state column
    gripper_actions: dict[str, int] = field(default_factory=dict)  # arm -> action column
    action: str | None = None  # numeric action feature
    action_joint: dict[int, int] = field(default_factory=dict)  # state col -> action col
    poses: list[Pose] = field(default_factory=list)
    real: bool = True
    fps: float = 30.0
    notes: list[str] = field(default_factory=list)

    @property
    def read(self) -> list[str]:
        extra = [p.feature for p in self.poses]
        extra += [p.valid[0] for p in self.poses if p.valid]
        extra += [p.imu[0] for p in self.poses if p.imu]
        if self.action:
            extra.append(self.action)
        return list(dict.fromkeys([*self.features, *extra]))


def _info(root: Path) -> JsonObject:
    return json.loads((root / "meta" / "info.json").read_text())


def _names(feature: JsonObject) -> list[str]:
    names = feature.get("names")
    width = int(np.prod(feature.get("shape") or [1]))
    if isinstance(names, dict):
        names = next(iter(names.values()), None)
    if not isinstance(names, list) or len(names) != width:
        return [f"{i}" for i in range(width)]
    return [str(n) for n in names]


def _numeric(feature: JsonObject | None) -> bool:
    return feature is not None and str(feature.get("dtype")) in (
        "float32",
        "float64",
        "int32",
        "int64",
        "int16",
        "uint8",
        "bool",
    )


# Simulated families whose delivery does not say so (`experiments/status/build.py`)
SIM_FAMILIES = {"fetchman", "robocasa365", "robotwin-unified"}


def _simulated(root: Path) -> bool:
    if root.parent.parent.name in SIM_FAMILIES:
        return True
    files = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
    if files and "source/is_simulation" in pq.read_schema(files[0]).names:
        value = pq.read_table(files[0], columns=["source/is_simulation"])[0][0].as_py()
        if value is not None:
            return bool(value)
    provenance = root / "meta" / "provenance.json"
    if provenance.exists():
        text = provenance.read_text().lower()
        return '"simulation": true' in text or '"is_simulation": true' in text
    return False


def layout(root: Path) -> Layout:
    """The root's state, action and pose columns (priors and `meta/robot.json` when they parse;
    else the feature names alone)."""

    info = _info(root)
    features = info["features"]
    notes: list[str] = []
    try:
        from r4r.data.lerobot import _joints, _state_feature, robot_record
        from r4r.data.priors import load_priors

        robot_json = robot_record(root)
        priors = load_priors(root)
        state = priors.state_feature or _state_feature(robot_json)
    except Exception as error:  # priors or robot.json that do not parse: names only
        notes.append(f"priors: {type(error).__name__}: {error}"[:200])
        robot_json, priors, state = {}, None, "observation.state"
    chosen = (state,) if isinstance(state, str) else tuple(state)
    # the Hub copy may keep a delivered feature as `publisher.<name>` (`r4r.data.tables`)
    chosen = tuple(f if f in features else f"publisher.{f}" for f in chosen)
    chosen = tuple(f for f in chosen if f in features and _numeric(features[f]))
    if not chosen and "observation.state" in features:
        chosen = ("observation.state",)
    widths = tuple(int(np.prod(features[f].get("shape") or [1])) for f in chosen)
    names = tuple(n for f in chosen for n in _names(features[f]))
    out = Layout(chosen, widths, names, real=not _simulated(root), fps=float(info["fps"]))
    out.notes = notes
    if priors is not None and chosen:
        try:
            joints = priors.joint_map(_joints(robot_json, priors.replaced))
            _describe_joints(root, robot_json, priors, joints, out)
        except Exception as error:
            out.notes.append(f"joints: {type(error).__name__}: {error}"[:200])
    if not out.grippers:  # no description: gripper columns by name
        for i, n in enumerate(names):
            if "gripper" in n.lower():
                out.grippers[n.rsplit(".", 1)[0] if "." in n else n] = i
    if priors is not None:
        for k, pose in enumerate(priors.floating):
            if pose.feature not in features and f"publisher.{pose.feature}" in features:
                from dataclasses import replace

                pose = replace(pose, feature=f"publisher.{pose.feature}")
            if pose.feature not in features:
                continue
            out.poses.append(_pose(k, pose, features))
    if not out.poses:
        out.poses = _poses_by_name(chosen, features)
    action = features.get("action")
    if _numeric(action) and action is not None:
        out.action = "action"
        anames = _names(action)
        position = {n: i for i, n in enumerate(anames)}
        same = anames == list(names) and len(chosen) == 1
        space = str(action.get("info", {}).get("vector.space", ""))
        reference = str(action.get("info", {}).get("vector.reference", ""))
        absolute = reference in ("absolute", "") and space in ("joint", "unknown", "")
        from r4r.data.lerobot import joint_action

        try:
            declared = joint_action(root)
        except Exception:
            declared = False
        if declared or (same and absolute and not out.poses):
            out.action_joint = {j.column: j.column for j in out.joints if j.role != "finger"}
        for arm, column in out.grippers.items():
            if names[column] in position and anames[position[names[column]]] == names[column]:
                if declared or same or "gripper" in names[column].lower():
                    out.gripper_actions[arm] = position[names[column]]
    return out


def _describe_joints(root: Path, robot_json: JsonObject, priors, joints, out: Layout) -> None:
    """Joint kinds, limits, arms and fingers from the compiled description."""

    from r4r.checks.frozen import arm_joints
    from r4r.data.lerobot import _description
    from r4r.effectors import effectors

    width = sum(out.widths)
    usable = [j for j in joints if 0 <= j.index < width]
    try:
        path = _description(root, robot_json, priors)
        robot, model = _compiled(path)
    except Exception as error:
        out.notes.append(f"description: {type(error).__name__}: {error}"[:200])
        robot = model = None
    role, arm_of = {}, {}
    if robot is not None:
        try:
            found = effectors(robot, priors)
            for e in found:
                for n in e.joints:
                    role[n] = "finger"
                    arm_of[n] = e.arm
            chains = arm_joints(robot, {e.arm: e.body for e in found}) if found else {}
            for arm, indices in chains.items():
                for j in indices:
                    name = robot.joint_names[j]
                    role.setdefault(name, "arm")
                    arm_of.setdefault(name, arm)
        except Exception as error:
            out.notes.append(f"effectors: {type(error).__name__}: {error}"[:200])
    roles = _json_roles(robot_json)
    for j in usable:
        kind, limits = "unknown", None
        if model is not None and robot is not None and j.name in robot.joint_names:
            k = robot.joint_names.index(j.name)
            kind = {3: "hinge", 2: "slide"}.get(int(model.jnt_type[k]), "unknown")
            if bool(model.jnt_limited[k]):
                lo, hi = (float(v) for v in model.jnt_range[k])
                limits = (lo, hi) if hi > lo else None
        r = role.get(j.name) or roles.get(j.name) or (
            "finger" if any(s in j.name.lower() for s in ("grip", "finger")) else "arm"
        )
        if r == "gripper":
            r = "finger"
        out.joints.append(
            Joint(j.name, j.index, j.sign, j.source, j.target, kind, limits, r, arm_of.get(j.name))
        )
    for k, j in enumerate(out.joints):
        if j.role == "arm":
            out.arms.setdefault(j.arm or "state", []).append(k)
    # Gripper channel: the one state column driving an arm's finger joints
    sources: dict[str, set[int]] = defaultdict(set)
    for j in out.joints:
        if j.role == "finger":
            sources[j.arm or "state"].add(j.column)
    for arm, columns in sources.items():
        if len(columns) == 1:
            out.grippers[arm] = columns.pop()


def _json_roles(robot_json: JsonObject) -> dict[str, str]:
    state = robot_json.get("state", {}) if robot_json else {}
    out = {}
    for arm in state.get("arms", state.get("slices", [])):
        for joint in arm.get("joints", []):
            out[joint["urdf_joint"]] = joint.get("role", "arm")
        for gripper in arm.get("gripper", []):
            out[gripper["urdf_joint"]] = "gripper"
    return out


@functools.cache
def _compiled(path: Path):
    from r4r.rago.robot import compile_model, load_robot

    return load_robot(path), compile_model(path)


def _pose(k: int, pose, features: JsonObject) -> Pose:
    names = _names(features[pose.feature])
    prefix = _prefix(names[pose.position[0]])
    valid = None
    for candidate in (f"{pose.feature}_valid", f"publisher.{pose.feature}_valid"):
        if candidate in features:
            valid = (candidate, tuple(pose.position) + tuple(pose.orientation))
    imu = None
    for name, f in features.items():
        if "imu" in name and _numeric(f) and "valid" not in name:
            inames = _names(f)
            axes = [f"{prefix}a{a}_g" for a in "xyz"]
            if all(a in inames for a in axes):
                imu = (name, tuple(inames.index(a) for a in axes))
    return Pose(
        prefix.rstrip("._") or f"pose{k}",
        pose.feature,
        tuple(pose.position),
        tuple(pose.orientation),
        pose.rotation,
        float(pose.scale),
        valid,
        imu,  # type: ignore[arg-type]
    )


def _prefix(name: str) -> str:
    for end in ("x", "pos_x", "position_x"):
        if name.endswith(end):
            return name[: len(name) - len(end)]
    return ""


def _poses_by_name(chosen: Sequence[str], features: JsonObject) -> list[Pose]:
    """Tracked poses from the state names alone: `<p>x <p>y <p>z` with `<p>qx..qw` (xyzw) or
    `<p>rot6d_0..5`."""

    out = []
    for feature in chosen:
        names = _names(features[feature])
        where = {n: i for i, n in enumerate(names)}
        for n in names:
            if not n.endswith("x") or n[:-1] + "y" not in where or n[:-1] + "z" not in where:
                continue
            p = n[:-1]
            position = (where[n], where[p + "y"], where[p + "z"])
            quat = [p + f"q{a}" for a in "xyzw"]
            rot6d = [p + f"rot6d_{i}" for i in range(6)]
            if all(q in where for q in quat):
                out.append(Pose(p.rstrip("._") or "pose", feature, position,
                                tuple(where[q] for q in quat), "quat_xyzw", 1.0, None, None))  # fmt: skip
            elif all(q in where for q in rot6d):
                out.append(Pose(p.rstrip("._") or "pose", feature, position,
                                tuple(where[q] for q in rot6d), "rot6d", 1.0, None, None))  # fmt: skip
    return out


# ------------------------------------------------------------------------------------------
# Scan: raw per-episode metrics from the data files, vectorised over a file
# ------------------------------------------------------------------------------------------


def _matrix(column: pa.ChunkedArray, n: int) -> np.ndarray:
    array = column.combine_chunks()
    if pa.types.is_list(array.type) or pa.types.is_fixed_size_list(array.type) or pa.types.is_large_list(array.type):
        values = array.flatten().to_numpy(zero_copy_only=False)
        return values.reshape(n, -1).astype(np.float64)
    return array.to_numpy(zero_copy_only=False).astype(np.float64).reshape(n, 1)


def _reduce(op, values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return np.zeros((0, *values.shape[1:]))
    return op.reduceat(values, starts, axis=0)


def root_rails(root: Path, columns: dict[str, int], feature: str) -> dict[str, tuple[float, float]]:
    """Per gripper (arm -> state column of `feature`), the root's rails: the 1st percentile of
    its episodes' minima and the 99th of their maxima (`meta/episodes` statistics)."""

    files = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
    lo_name, hi_name = f"stats/{feature}/min", f"stats/{feature}/max"
    if not files or lo_name not in pq.read_schema(files[0]).names:
        return {}
    table = pa.concat_tables([pq.read_table(f, columns=[lo_name, hi_name]) for f in files])
    # rows of another width or null (an r4r export's failed episodes: primebot batch4 read from
    # main, 2026-11-25) are left out of the rails
    pairs = [(a, b) for a, b in zip(table[lo_name].to_pylist(), table[hi_name].to_pylist(), strict=True)
             if a is not None and b is not None]  # fmt: skip
    width = max((len(a) for a, _ in pairs if hasattr(a, "__len__")), default=0)
    pairs = [(a, b) for a, b in pairs
             if hasattr(a, "__len__") and len(a) == width and len(b) == width]  # fmt: skip
    if not pairs:
        return {}
    lo = np.asarray([a for a, _ in pairs], dtype=np.float64)
    hi = np.asarray([b for _, b in pairs], dtype=np.float64)
    out = {}
    for arm, c in columns.items():
        if lo.ndim == 2 and c < lo.shape[1]:
            a, b = np.nanpercentile(lo[:, c], 1), np.nanpercentile(hi[:, c], 99)
            if np.isfinite(a) and np.isfinite(b) and b > a:
                out[arm] = (float(a), float(b))
    return out


def scan_file(path: Path, lay: Layout, rails: dict[str, tuple[float, float]]) -> pa.Table:
    """Raw per-episode metrics of one data file (module doc, pass 1)."""

    wanted = ["episode_index", "frame_index", "index", "timestamp", *lay.read]
    schema = pq.read_schema(path)
    present = [c for c in wanted if c in schema.names]
    table = pq.read_table(path, columns=present)
    n = table.num_rows
    ep = table["episode_index"].to_numpy().astype(np.int64)
    frame = table["frame_index"].to_numpy().astype(np.int64) if "frame_index" in present else None
    order = np.lexsort((frame if frame is not None else np.arange(n), ep))
    sorted_rows = bool(np.all(order == np.arange(n)))
    if not sorted_rows:
        table = table.take(order)
        ep = ep[order]
        frame = frame[order] if frame is not None else None
    starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
    ends = np.r_[starts[1:], n]
    episodes = ep[starts]
    lengths = ends - starts
    seg = np.repeat(np.arange(len(starts)), lengths)
    pos = np.arange(n) - starts[seg]
    interior = (pos > 0) & (pos < lengths[seg] - 1)
    # pairs (t, t + 1) inside one episode with both ends interior
    pair = np.r_[interior[:-1] & interior[1:] & (seg[:-1] == seg[1:]), False] if n else np.zeros(0, bool)
    out: dict[str, object] = {
        "episode": episodes,
        "rows": lengths,
        "data_file": np.full(len(starts), str(path.relative_to(path.parents[2])), dtype=object),
        "rows_sorted": np.full(len(starts), sorted_rows),
        "scan_version": np.full(len(starts), SCAN_VERSION),
    }
    if frame is not None:
        out["frame_index_ok"] = _reduce(np.logical_and, frame == pos, starts)
    if "index" in present:
        index = table["index"].to_numpy().astype(np.int64)
        out["index_first"] = index[starts]
        out["index_ok"] = _reduce(np.logical_and, index - index[starts][seg] == pos, starts)
    fps = lay.fps
    steps = np.maximum(lengths - 1, 1)
    if "timestamp" in present:
        ts = table["timestamp"].to_numpy().astype(np.float64)
        dt = np.r_[np.diff(ts), 0.0]
        within = np.r_[seg[:-1] == seg[1:], False] if n else np.zeros(0, bool)
        out["ts_back"] = np.bincount(seg, (within & (dt < 0)).astype(float), len(starts))
        out["ts_dup"] = np.bincount(seg, (within & (dt == 0)).astype(float), len(starts))
        out["ts_gap"] = np.bincount(seg, (within & (dt > 1.5 / fps)).astype(float), len(starts))
        out["ts_first"] = ts[starts]
        out["ts_step"] = (ts[ends - 1] - ts[starts]) / steps
    inner_count = np.bincount(seg, interior.astype(float), len(starts))
    out["pairs"] = np.bincount(seg, pair.astype(float), len(starts))
    out["interior"] = inner_count
    if lay.features:
        state = np.concatenate([_matrix(table[f], n) for f in lay.features if f in present], 1) \
            if all(f in present for f in lay.features) else None  # fmt: skip
    else:
        state = None
    if state is not None:
        _state_metrics(out, state, lay, rails, seg, starts, ends, interior, pair, fps)
        if lay.action and lay.action in present:
            action = _matrix(table[lay.action], n)
            _action_metrics(out, state, action, lay, seg, starts, ends, interior, len(starts))
    for pose in lay.poses:
        if pose.feature in present:
            _pose_metrics(out, table, pose, n, seg, starts, interior, pair, fps, len(starts))
    columns = {}
    for k, v in out.items():
        columns[k] = pa.array(list(v)) if isinstance(v, list) else pa.array(np.asarray(v))
    return pa.table(columns)


def _state_metrics(out, state, lay, rails, seg, starts, ends, interior, pair, fps) -> None:
    count = len(starts)
    finite = np.isfinite(state)
    inner = interior[:, None]
    out["nonfinite_rows"] = np.bincount(seg, (inner[:, 0] & ~finite.all(1)).astype(float), count)
    bad_columns = _reduce(np.logical_or, inner & ~finite, starts)
    out["nonfinite_columns"] = [
        [lay.names[c] for c in np.flatnonzero(row)] for row in bad_columns
    ]
    lo = np.where(inner & finite, state, np.inf)
    hi = np.where(inner & finite, state, -np.inf)
    smin, smax = _reduce(np.minimum, lo, starts), _reduce(np.maximum, hi, starts)
    spread = np.where(np.isfinite(smax - smin), smax - smin, np.nan)
    has = out["interior"] >= 3
    out["state_constant"] = has & np.all((spread == 0) | np.isnan(spread), 1) & np.any(
        spread == 0, 1
    )
    # exactly repeated rows (every column equal to the previous row), interior pairs
    same = np.r_[False, np.all((state[1:] == state[:-1]) | (~finite[1:] & ~finite[:-1]), 1)]
    repeat = same & np.r_[False, pair[:-1]]
    out["repeat_share"] = np.bincount(seg, repeat.astype(float), count) / np.maximum(
        np.bincount(seg, np.r_[False, pair[:-1]].astype(float), count), 1
    )
    c = np.cumsum(repeat)
    reset = np.maximum.accumulate(np.where(~repeat, c, 0))
    out["repeat_run_s"] = _reduce(np.maximum, (c - reset).astype(float), starts) / fps
    first, last = state[starts], state[ends - 1]
    out["first_state"] = [r.tolist() for r in first.astype(np.float32)]
    out["last_state"] = [r.tolist() for r in last.astype(np.float32)]
    hashes = []
    raw = np.ascontiguousarray(state.astype(np.float32))
    for a, b in zip(starts, ends, strict=True):
        hashes.append(hashlib.blake2b(raw[a:b].tobytes(), digest_size=12).hexdigest())
    out["state_hash"] = hashes
    joints = lay.joints
    if joints:
        q = np.stack([j.mapped(state[:, j.column]) for j in joints], 1)
        qfin = np.isfinite(q)
        qlo = _reduce(np.minimum, np.where(inner & qfin, q, np.inf), starts)
        qhi = _reduce(np.maximum, np.where(inner & qfin, q, -np.inf), starts)
        qspread = np.where(np.isfinite(qhi - qlo), qhi - qlo, np.nan)
        for arm, ks in lay.arms.items():
            out[f"arm_spread/{arm}"] = np.nanmax(np.where(np.isnan(qspread[:, ks]), -1, qspread[:, ks]), 1)
        moving = [k for k, j in enumerate(joints) if j.role != "finger"]
        if moving:
            dq = np.r_[np.diff(q[:, moving], axis=0), np.zeros((1, len(moving)))]
            hinge = np.array([joints[k].kind != "slide" for k in moving])
            wraps = np.array([
                joints[k].kind == "hinge"
                and (joints[k].limits is None or joints[k].limits[1] - joints[k].limits[0] > 6.2)
                for k in moving
            ])  # fmt: skip
            dq[:, wraps] = (dq[:, wraps] + np.pi) % (2 * np.pi) - np.pi
            speed = np.abs(dq) * fps
            limit = np.where(hinge, HINGE_SPEED, SLIDE_SPEED)
            over = np.where(pair[:, None] & np.isfinite(speed), speed / limit, 0.0)
            worst = over.max(1)
            out["jump_steps"] = np.bincount(seg, (worst > 1).astype(float), count)
            # a spike: a step past the limit and the next one back (the joint returns within a
            # quarter of the step), or one step past `TELEPORT` (no arm turns that far in a frame)
            step = np.abs(dq)
            nxt = np.r_[dq[1:], np.zeros((1, len(moving)))]
            back = np.abs(dq + nxt)
            ok = (pair & np.r_[pair[1:], False])[:, None] & np.isfinite(dq) & np.isfinite(nxt)
            spike = ok & (over > 1) & (np.abs(nxt) * fps / limit > 1) & (np.sign(dq) != np.sign(nxt)) & (back < 0.25 * step)
            far = pair[:, None] & np.isfinite(dq) & (step > np.where(hinge, TELEPORT, TELEPORT_M))
            spiked = spike.any(1)
            alone = far.any(1) & ~spiked & ~np.r_[False, spiked[:-1]]  # not a spike's way back
            out["spike_steps"] = np.bincount(seg, spiked.astype(float), count)
            out["teleport_steps"] = np.bincount(seg, alone.astype(float), count)

            ratio = _reduce(np.maximum, worst, starts)
            out["jump_ratio"] = ratio
            names = np.array([joints[k].name for k in moving], dtype=object)
            at = np.full(count, None, dtype=object)
            rows = np.flatnonzero((worst == ratio[seg]) & (worst > 1))
            at[seg[rows]] = names[over[rows].argmax(1)]
            out["jump_joint"] = list(at)
        bounded = [(k, j) for k, j in enumerate(joints) if j.limits is not None and j.role != "finger"]
        if bounded:
            ks = [k for k, _ in bounded]
            lo_l = np.array([j.limits[0] for _, j in bounded])
            hi_l = np.array([j.limits[1] for _, j in bounded])
            rng = hi_l - lo_l
            base = np.array([LIMIT_MARGIN[0] if j.kind != "slide" else 0.02 for _, j in bounded])
            margin = np.maximum(base, LIMIT_MARGIN[1] * rng)
            beyond = np.maximum(lo_l - margin - q[:, ks], q[:, ks] - hi_l - margin)
            beyond = np.where(inner & np.isfinite(beyond), beyond, -np.inf)
            rowmax = beyond.max(1)
            out["limit_rows"] = np.bincount(seg, (rowmax > 0).astype(float), count)
            out["limit_excess"] = np.maximum(_reduce(np.maximum, rowmax, starts), 0)
            arg = beyond.argmax(1)
            names = np.array([j.name for _, j in bounded], dtype=object)
            peak = _reduce(np.maximum, rowmax, starts)
            hit = rowmax == peak[seg]
            joint_at = np.full(count, None, dtype=object)
            rows = np.flatnonzero(hit & (rowmax > 0))
            joint_at[seg[rows]] = names[arg[rows]]
            out["limit_joint"] = list(joint_at)
    for arm, c in lay.grippers.items():
        x = state[:, c]
        fin = np.isfinite(x) & interior
        g_lo = _reduce(np.minimum, np.where(fin, x, np.inf), starts)
        g_hi = _reduce(np.maximum, np.where(fin, x, -np.inf), starts)
        out[f"gripper_spread/{arm}"] = np.where(np.isfinite(g_hi - g_lo), g_hi - g_lo, np.nan)
        changes = np.r_[False, (x[1:] != x[:-1])] & np.r_[False, pair[:-1]]
        out[f"gripper_changes/{arm}"] = np.bincount(seg, changes.astype(float), count)
        if arm in rails:
            a, b = rails[arm]
            tol = RAIL_TOLERANCE * (b - a)
            low = fin & (np.abs(x - a) <= tol)
            high = fin & (np.abs(x - b) <= tol)
            n_fin = np.maximum(np.bincount(seg, fin.astype(float), count), 1)
            out[f"gripper_low/{arm}"] = np.bincount(seg, low.astype(float), count) / n_fin
            out[f"gripper_high/{arm}"] = np.bincount(seg, high.astype(float), count) / n_fin


def _segsum(values: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Per segment `[starts, ends)` (row indices of `values`), the sum of its rows."""

    total = np.concatenate([np.zeros((1, *values.shape[1:])), np.cumsum(values, axis=0)])
    top = len(values)
    return total[np.clip(ends, 0, top)] - total[np.clip(starts, 0, top)]


def _lagged_corr(x: np.ndarray, y: np.ndarray, starts, ends, interior, lags) -> np.ndarray:
    """Pearson correlation per episode of x(t) and y(t + lag) over interior pairs inside the
    episode, `[E, L, C]` (NaN with fewer than 10 pairs or without variation)."""

    n = len(x)
    count = len(starts)
    out = np.full((count, len(lags), x.shape[1]), np.nan)
    for i, lag in enumerate(lags):
        k = abs(lag)
        if k >= n:
            continue
        ox, oy = (0, lag) if lag >= 0 else (-lag, 0)
        a, b = x[ox : ox + n - k], y[oy : oy + n - k]
        ok = (interior[ox : ox + n - k] & interior[oy : oy + n - k])[:, None]
        ok = ok & np.isfinite(a) & np.isfinite(b)
        a, b = np.where(ok, a, 0.0), np.where(ok, b, 0.0)
        top = np.maximum(ends - k, starts)
        nn = _segsum(ok.astype(float), starts, top)
        sa, sb = _segsum(a, starts, top), _segsum(b, starts, top)
        saa, sbb, sab = _segsum(a * a, starts, top), _segsum(b * b, starts, top), _segsum(a * b, starts, top)
        with np.errstate(invalid="ignore", divide="ignore"):
            ma, mb = sa / nn, sb / nn
            va, vb = saa / nn - ma**2, sbb / nn - mb**2
            r = (sab / nn - ma * mb) / np.sqrt(va * vb)
        r[(nn < 10) | ~(va > 1e-12) | ~(vb > 1e-12)] = np.nan
        out[:, i] = r
    return out


def _lags(fps: float) -> tuple[int, ...]:
    """The lags searched, in steps of the series `_action_metrics` correlates (~15 Hz)."""

    scale = max(fps / max(1, round(fps / 15)), 1.0) / 15.0
    return tuple(sorted({round(l * scale) for l in LAGS}))


def _action_metrics(out, state, action, lay, seg, starts, ends, interior, count) -> None:
    lags = _lags(lay.fps)
    zero = lags.index(0)
    # correlations and lags on a ~15 Hz series (every `stride`-th row; episodes stay contiguous)
    stride = max(1, round(lay.fps / 15))
    keep = np.arange(0, len(state), stride)
    k_starts, k_ends = np.searchsorted(keep, starts), np.searchsorted(keep, ends)
    k_interior = interior[keep]
    if lay.action_joint:
        cols = sorted(c for c in lay.action_joint if c < state.shape[1])
        acols = [lay.action_joint[c] for c in cols if lay.action_joint[c] < action.shape[1]]
        cols = cols[: len(acols)]
        if cols:
            # both in the joints' units (the joint map applies to the action's columns too)
            maps = {j.column: j for j in lay.joints}
            s = np.stack([maps[c].mapped(state[:, c]) if c in maps else state[:, c] for c in cols], 1)
            a = np.stack([maps[c].mapped(action[:, k]) if c in maps else action[:, k] for c, k in zip(cols, acols, strict=True)], 1)  # fmt: skip
            ok = interior[:, None] & np.isfinite(a)
            a_spread = _reduce(np.maximum, np.where(ok, a, -np.inf), starts) - _reduce(
                np.minimum, np.where(ok, a, np.inf), starts
            )
            moves = np.isfinite(a_spread) & (a_spread > ACTION_MOVE)
            r = _lagged_corr(a[keep], s[keep], k_starts, k_ends, k_interior, lags)  # state after action
            r = np.where(moves[:, None, :], r, np.nan)
            fin = np.isfinite(r).any(1)
            r0 = r[:, zero]
            penalty = 1e-3 * np.abs(np.array(lags, float))[None, :, None]  # ties: the smallest lag
            best = np.where(fin, np.nanargmax(np.where(np.isnan(r), -2, r - penalty), 1), zero)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out["action_corr"] = np.nanmedian(np.where(fin, r0, np.nan), 1)
                lag = np.where(fin, stride * np.array(lags)[best], np.nan)
                out["action_lag"] = np.nanmedian(lag, 1)
                out["action_negative"] = np.sum(r0 < -0.5, 1).astype(float)
                out["action_joints"] = np.sum(fin, 1).astype(float)
            inner = interior[:, None] & np.isfinite(s) & np.isfinite(a)
            w = inner.astype(float)
            diff = np.abs(np.where(inner, s - a, 0.0))
            err, nn = _segsum(diff, starts, ends), _segsum(w, starts, ends)

            def moments(v):  # slope of state on action per joint: cov / var(action)
                return _segsum(np.where(inner, v, 0.0), starts, ends)
            ma, ms = moments(a), moments(s)
            maa, mas = moments(a * a), moments(a * s)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                va = maa / nn - (ma / nn) ** 2
                slope = (mas / nn - (ma / nn) * (ms / nn)) / va
                slope[(va < 1e-6) | ~moves] = np.nan
                out["action_slope"] = np.nanmedian(slope, 1)
                out["action_error"] = np.nanmedian(np.where(nn > 0, err / nn, np.nan), 1)
            # the arm's state still while its action moves
            alo = _reduce(np.minimum, np.where(inner, a, np.inf), starts)
            ahi = _reduce(np.maximum, np.where(inner, a, -np.inf), starts)
            out["action_spread"] = np.nanmax(np.where(np.isfinite(ahi - alo), ahi - alo, 0), 1)
            for arm, ks in lay.arms.items():
                mine = [i for i, c in enumerate(cols) if any(lay.joints[k].column == c for k in ks)]
                if mine:
                    sub = np.where(np.isfinite(ahi - alo), ahi - alo, 0)[:, mine]
                    out[f"action_arm_spread/{arm}"] = sub.max(1)
    for arm, c in lay.gripper_actions.items():
        if arm not in lay.grippers or c >= action.shape[1]:
            continue
        s = state[:, [lay.grippers[arm]]]
        a = action[:, [c]]
        r = _lagged_corr(a[keep], s[keep], k_starts, k_ends, k_interior, lags)[:, :, 0]
        fin = np.isfinite(r).any(1)
        penalty = 1e-3 * np.abs(np.array(lags, float))[None, :]
        best = np.where(fin, np.nanargmax(np.where(np.isnan(r), -2, r - penalty), 1), zero)
        out[f"gripper_corr/{arm}"] = r[:, zero]
        out[f"gripper_best/{arm}"] = np.where(fin, np.nanmax(np.where(np.isnan(r), -2, r), 1), np.nan)
        out[f"gripper_lag/{arm}"] = np.where(fin, stride * np.array(lags)[best], np.nan).astype(float)
        inner = interior & np.isfinite(a[:, 0])
        alo = _reduce(np.minimum, np.where(inner, a[:, 0], np.inf), starts)
        ahi = _reduce(np.maximum, np.where(inner, a[:, 0], -np.inf), starts)
        out[f"gripper_action_spread/{arm}"] = np.where(np.isfinite(ahi - alo), ahi - alo, 0.0)


def _pose_metrics(out, table, pose: Pose, n, seg, starts, interior, pair, fps, count) -> None:
    import torch

    from r4r.geometry import rotations

    values = _matrix(table[pose.feature], n)
    p = values[:, list(pose.position)] * pose.scale
    o = values[:, list(pose.orientation)]
    lost = ~np.isfinite(p).all(1) | ~np.isfinite(o).all(1) | (np.abs(o).sum(1) == 0)
    if pose.valid and pose.valid[0] in table.column_names:
        valid = _matrix(table[pose.valid[0]], n)
        cols = [c for c in pose.valid[1] if c < valid.shape[1]]
        if cols:
            lost |= ~(valid[:, cols] > 0.5).all(1)
    name = pose.name
    out[f"pose_lost/{name}"] = np.bincount(seg, (lost & interior).astype(float), count) / np.maximum(
        out["interior"], 1
    )
    good = ~lost
    safe = np.where(good[:, None], o, 0.0)
    if pose.rotation.startswith("quat"):
        safe[~good] = [0, 0, 0, 1] if pose.rotation == "quat_xyzw" else [1, 0, 0, 0]
    elif pose.rotation.startswith("rot6d"):
        safe[~good] = [1, 0, 0, 0, 1, 0]
    rot = rotations.from_columns(torch.as_tensor(safe), pose.rotation).numpy()  # type: ignore[arg-type]
    ok = pair & np.r_[good[1:] & good[:-1], False]
    step = np.r_[np.linalg.norm(np.diff(p, axis=0), axis=1), 0.0] * fps
    rel = np.einsum("nji,njk->nik", rot[:-1], rot[1:]) if n > 1 else np.zeros((0, 3, 3))
    angle = np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)) if n > 1 else np.zeros(0)
    turn = np.r_[angle, 0.0] * fps
    jump = ok & ((step > POSE_SPEED) | (turn > POSE_TURN))
    out[f"pose_jumps/{name}"] = np.bincount(seg, jump.astype(float), count)
    out[f"pose_speed/{name}"] = _reduce(np.maximum, np.where(ok, step, 0.0), starts)
    # how far the device travels: the standard deviation of its tracked position (m)
    use = (good & interior)[:, None] & np.isfinite(p)
    w = np.bincount(seg, use.all(1).astype(float), count)
    pp = np.where(use, p, 0.0)
    m1 = np.stack([np.bincount(seg, pp[:, k], count) for k in range(3)], 1) / np.maximum(w, 1)[:, None]
    m2 = np.stack([np.bincount(seg, pp[:, k] ** 2, count) for k in range(3)], 1) / np.maximum(w, 1)[:, None]
    out[f"pose_travel/{name}"] = np.sqrt(np.maximum(m2 - m1**2, 0).sum(1))
    if pose.imu and pose.imu[0] in table.column_names:
        imu = _matrix(table[pose.imu[0]], n)[:, list(pose.imu[1])]
        g = np.einsum("nij,nj->ni", rot, imu)
        norm = np.linalg.norm(g, axis=1, keepdims=True)
        use = good & interior & np.isfinite(norm[:, 0]) & (norm[:, 0] > 0.5)
        unit = np.where(use[:, None], g / np.maximum(norm, 1e-9), 0.0)
        for k, axis in enumerate("xyz"):
            out[f"gravity_{axis}/{name}"] = np.bincount(seg, unit[:, k], count) / np.maximum(
                np.bincount(seg, use.astype(float), count), 1
            )


@dataclass(frozen=True, slots=True)
class ScanResult:
    table: pa.Table
    errors: list[dict]


def scan_files(
    root: Path,
    files: Sequence[Path] | Sequence[str],
    lay: Layout | None = None,
    make: Callable[[str], Path] | None = None,
    done: Callable[[str], None] | None = None,
) -> ScanResult:
    """Pass 1 over the given data files: one raw row per episode (`scan_file`), and the files
    that could not be read. With `make`, `files` are paths relative to `root` and each is made
    readable by `make` just before its scan (a view's data file, `r4r.source_view.data_file`),
    then handed to `done` (deleted): one file at a time on the disk."""

    lay = lay or layout(root)
    rails = root_rails(root, lay.grippers, lay.features[0]) if lay.grippers and len(lay.features) == 1 else {}
    tables, errors = [], []
    for item in files:
        name = str(item) if make is not None else str(Path(item).relative_to(root))
        try:
            path = make(str(item)) if make is not None else Path(item)
            tables.append(scan_file(path, lay, rails))
        except Exception as error:  # an unreadable or malformed file: its episodes are flagged
            errors.append({"data_file": name, "error": f"{type(error).__name__}: {error}"[:300]})
        finally:
            if done is not None:
                done(str(item))
    if not tables:
        return ScanResult(pa.table({"episode": pa.array([], pa.int64())}), errors)
    return ScanResult(pa.concat_tables(tables, promote_options="permissive"), errors)


def data_files(root: Path) -> list[Path]:
    return sorted((root / "data").glob("chunk-*/file-*.parquet"))


# ------------------------------------------------------------------------------------------
# Finalize: meta, video files, duplicates, video order, sampled frames; then the rules
# ------------------------------------------------------------------------------------------


def episodes_meta(root: Path) -> pa.Table:
    """`meta/episodes` index and video columns (no statistics)."""

    files = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
    tables = []
    for f in files:
        names = pq.read_schema(f).names
        keep = [
            n for n in names
            if n in ("episode_index", "length", "dataset_from_index", "dataset_to_index",
                     "data/chunk_index", "data/file_index")
            or (n.startswith("videos/") and n.rsplit("/", 1)[1] in
                ("chunk_index", "file_index", "from_timestamp", "to_timestamp"))
        ]  # fmt: skip
        tables.append(pq.read_table(f, columns=keep))
    return pa.concat_tables(tables, promote_options="permissive")


def video_keys(info: JsonObject) -> list[str]:
    keys = [k for k, f in info["features"].items() if f["dtype"] == "video"]
    images = [k for k in keys if k.startswith("observation.images.")]
    keys = images or keys
    return [k for k in keys if not info["features"][k].get("info", {}).get("is_depth_map", False)]


def _container_seconds(path: Path) -> tuple[float, str | None]:
    """A video file's duration (seconds, end of its last frame) or why it cannot tell."""

    import av

    try:
        if not path.exists():
            return float("nan"), "missing"
        if path.stat().st_size == 0:
            return float("nan"), "empty"
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            base = float(stream.time_base or 0)
            rate = float(stream.average_rate or stream.guessed_rate or 0) or 30.0
            if stream.duration and base:
                start = float(stream.start_time or 0) * base
                return start + float(stream.duration) * base, None
            # no duration in the header: the last packet's time
            container.seek(2**62, stream=stream, any_frame=False, backward=True)
            last = None
            for packet in container.demux(stream):
                if packet.pts is not None:
                    last = max(last or 0.0, float(packet.pts) * base)
            if last is None:
                return float("nan"), "no packets"
            return last + 1.0 / rate, None
    except Exception as error:
        return float("nan"), f"{type(error).__name__}: {error}"[:200]


def _decode_times(path: Path, times: Sequence[float], tolerance: float) -> list[np.ndarray | None]:
    """Grey frames (160 px wide) at `times` (seconds in the file); None where none decodes."""

    import av
    import cv2

    out: list[np.ndarray | None] = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        base = float(stream.time_base or 1.0)
        for t in times:
            container.seek(int(max(t - 0.05, 0.0) / base), stream=stream, backward=True)
            found = None
            for frame in container.decode(stream):
                at = float(frame.pts * base) if frame.pts is not None else t
                if at >= t - tolerance:
                    if at <= t + tolerance:
                        grey = frame.to_ndarray(format="gray")
                        h = max(1, round(grey.shape[0] * 160 / grey.shape[1]))
                        found = cv2.resize(grey, (160, h), interpolation=cv2.INTER_AREA).astype(
                            np.float32
                        )
                    break
            out.append(found)
    return out


def sample_video(root: Path, info: JsonObject, meta_row: dict, keys: Sequence[str],
                 starts: dict[tuple[int, str], float]) -> dict:  # fmt: skip
    """Decoded-frame checks of one episode: per camera (up to `SAMPLE_CAMERAS`), `SAMPLE_FRAMES`
    frames over the interior plus the last frame."""

    fps = float(info["fps"])
    length = int(meta_row["length"])
    episode = int(meta_row["episode_index"])
    result = {"undecodable": [], "black": [], "frozen_video": [], "video_change": {}, "moving_share": 0.0}
    if length < 4:
        return result
    moments = sorted({1 + round(i * (length - 3) / (SAMPLE_FRAMES - 1)) for i in range(SAMPLE_FRAMES)})
    for key in list(keys)[:SAMPLE_CAMERAS]:
        try:
            chunk = int(meta_row[f"videos/{key}/chunk_index"])
            file = int(meta_row[f"videos/{key}/file_index"])
            start = starts.get((episode, key), float(meta_row[f"videos/{key}/from_timestamp"]))
        except (KeyError, TypeError, ValueError):
            continue
        path = root / info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file)
        span = float(meta_row[f"videos/{key}/to_timestamp"]) - float(meta_row[f"videos/{key}/from_timestamp"])
        step = span / length if span > 0 else 1 / fps  # a segment at its own rate
        times = [start + m * step for m in moments] + [start + (length - 1) * step]
        try:
            frames = _decode_times(path, times, 0.5 * step)
        except Exception as error:
            result["undecodable"].append(f"{key}: {type(error).__name__}"[:100])
            continue
        missing = [i for i, f in enumerate(frames) if f is None]
        if missing:
            result["undecodable"].append(f"{key}: {len(missing)} of {len(frames)} frames")
        inner = [f for f in frames[:-1] if f is not None]
        if len(inner) >= 3:
            means = [float(f.mean()) for f in inner]
            stds = [float(f.std()) for f in inner]
            if np.mean([(m < BLACK_GREY and s < 6.0) for m, s in zip(means, stds, strict=True)]) >= 0.5:
                result["black"].append(key)
            changes = [float(np.abs(a - b).mean()) for a, b in zip(inner[:-1], inner[1:], strict=True)]
            result["video_change"][key] = float(np.max(changes))
            if key == keys[0]:  # the first camera: the share of pairs that change (r4r.checks.frozen)
                result["moving_share"] = float(np.mean(np.array(changes) > 2.0))
            # a still, textured view (a blank one is a camera looking at nothing: a parked arm's
            # wrist view on a white table)
            if max(changes) < FROZEN_GREY and np.mean(stds) >= TEXTURED_GREY:
                result["frozen_video"].append(key)
    return result


def _video_order(root: Path, info: JsonObject, meta: pa.Table, raw: dict[int, tuple]) -> tuple[dict[int, str], dict]:
    """Episodes whose video segment the delivery misplaces (`r4r.data.video_order.recover`
    from the scanned first and last states), with the scene-cut evidence; `corrected` when the
    priors' `video_starts` already holds their true starts."""

    from r4r.data.video_order import CUT_GAIN, FileOrder, Segment, cut_evidence, recover, runs

    keys = video_keys(info)
    found: dict[int, str] = {}
    summary: dict = {"files_reordered": 0, "moved": 0}
    if not keys:
        return found, summary
    cols = meta.column_names
    data = meta.to_pydict()
    orders = []
    for key in keys:
        names = [f"videos/{key}/{c}" for c in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
        if not all(n in cols for n in names):
            continue
        files: dict[tuple[int, int], list] = defaultdict(list)
        for e, c, f, a, b in zip(data["episode_index"], *(data[n] for n in names), strict=True):
            if c is None or f is None or a is None or b is None:
                continue
            files[(int(c), int(f))].append(Segment(int(e), float(a), float(b) - float(a)))
        for file, segments in files.items():
            segments.sort(key=lambda s: s.start)
            found_runs = runs(segments)
            if len(found_runs) == 1:
                continue
            states = math.prod(len(r) + 1 for r in found_runs)
            if states > MAX_STATES:  # the merge search grows combinatorially: not tried
                summary["files_too_many_runs"] = summary.get("files_too_many_runs", 0) + 1
                continue
            if not all(s.episode in raw for s in segments):
                continue
            first = {s.episode: np.asarray(raw[s.episode][0], np.float64) for s in segments}
            last = {s.episode: np.asarray(raw[s.episode][1], np.float64) for s in segments}
            starts, reason = recover(segments, first, last)
            delivered = {s.episode: s.start for s in segments}
            orders.append(FileOrder(key, file, starts, delivered, reason))
    moved = [o for o in orders if o.moved()]
    summary["files_reordered"] = len(moved)
    if not moved:
        return found, summary
    delivered, recovered, n = cut_evidence(root, orders)
    summary |= {"cut_delivered": delivered, "cut_recovered": recovered, "cut_boundaries": n}
    confirmed = n > 0 and recovered - delivered >= CUT_GAIN
    summary["confirmed"] = bool(confirmed)
    stored: set[int] = set()
    try:
        from r4r.data.priors import load_priors
        from r4r.data.video_order import read_starts

        priors = load_priors(root)
        if priors.video_starts_path is not None:
            stored = {e for e, _ in read_starts(priors.video_starts_path)}
    except Exception:
        pass
    for o in moved:
        for e in o.moved():
            found[e] = "corrected" if e in stored else ("confirmed" if confirmed else "unconfirmed")
    summary["moved"] = len(found)
    return found, summary


def baselines(raw: pa.Table) -> dict[str, float]:
    """What a root's episodes typically do (medians and shares over the scanned episodes)."""

    out: dict[str, float] = {}
    names = raw.column_names
    count = max(raw.num_rows, 1)

    def col(name):
        return np.asarray(raw[name].to_numpy(zero_copy_only=False), dtype=np.float64)

    for name in names:
        if name.startswith("gripper_spread/"):
            arm = name.split("/", 1)[1]
            out[f"gripper_constant_share/{arm}"] = float(np.mean(col(name) == 0))
            if f"gripper_low/{arm}" in names:
                railed = _railed(col(f"gripper_low/{arm}"), col(f"gripper_high/{arm}"))
                out[f"gripper_railed_share/{arm}"] = float(np.mean(railed))
        elif name.startswith(("gripper_corr/", "gripper_lag/", "gripper_action_spread/")):
            values = col(name)
            out[name] = float(np.nanmedian(values)) if np.isfinite(values).any() else float("nan")
        elif name.startswith("arm_spread/"):
            out[f"arm_constant_share/{name.split('/', 1)[1]}"] = float(np.mean(col(name) == 0))
    for name in ("action_corr", "action_lag", "action_slope", "action_error", "repeat_share", "repeat_run_s"):
        if name in names:
            values = col(name)
            if np.isfinite(values).any():
                out[name] = float(np.nanmedian(values))
                if name in ("action_error", "repeat_run_s"):
                    out[f"{name}_p90"] = float(np.nanpercentile(values, 90))
    if "limit_rows" in names:
        share = col("limit_rows") / np.maximum(col("interior"), 1)
        out["limits_share"] = float(np.mean(share > LIMIT_SHARE))
    if "state_constant" in names:
        out["state_constant_share"] = float(np.mean(col("state_constant") > 0))
    out["episodes"] = float(count)
    return out


def _hand_of(arm: str, hands: list[str]) -> str | None:
    """The tracked pose of gripper channel `arm` (same name, a name prefix, or the only one)."""

    if arm in hands:
        return arm
    found = [h for h in hands if arm.startswith(h) or h.startswith(arm)]
    if len(found) == 1:
        return found[0]
    return hands[0] if len(hands) == 1 else None


def _railed(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return ((1 - low - high) < RAIL_BETWEEN) & (low >= RAIL_SHARE) & (high >= RAIL_SHARE)


def rules(raw: pa.Table, base: dict[str, float], real: bool, ignore: Sequence[str] = ()) -> dict[str, list]:
    """Per scanned episode, `{check: [bool]}` and `{check + '/detail': [str | None]}` from its
    raw metrics and the root's baselines (module doc; `docs/episode-integrity.md`)."""

    n = raw.num_rows
    names = set(raw.column_names)
    hits: dict[str, np.ndarray] = {c: np.zeros(n, bool) for c in CHECKS}
    detail: dict[str, list] = {c: [None] * n for c in CHECKS}

    def col(name, default=np.nan):
        if name not in names:
            return np.full(n, default, dtype=np.float64)
        return np.asarray(raw[name].to_numpy(zero_copy_only=False), dtype=np.float64)

    def mark(check, mask, text):
        mask = np.asarray(mask, bool)
        for i in np.flatnonzero(mask):
            said = text(i) if callable(text) else text
            detail[check][i] = said if not hits[check][i] else f"{detail[check][i]}; {said}"
        hits[check] |= mask

    interior = col("interior", 0)
    # an absolute action equal to the state (the root's median error 0): no evidence about it
    action_copied = base.get("action_error", np.nan) < 1e-6 or (
        base.get("action_corr", 0) >= 0.99 and base.get("action_lag", 1) == 0
    )
    pairs = np.maximum(col("pairs", 0), np.maximum(interior - 1, 1))
    # timestamps
    mark("timestamps_order", col("ts_back", 0) > 0, lambda i: f"{int(col('ts_back')[i])} steps back")
    bad_ts = (col("ts_dup", 0) + col("ts_gap", 0)) / np.maximum(col("rows", 1) - 1, 1)
    mark("timestamps_gaps", bad_ts > TIMESTAMP_SHARE,
         lambda i: f"{int(col('ts_dup')[i])} duplicate, {int(col('ts_gap')[i])} gaps")  # fmt: skip
    # nonfinite
    if "nonfinite_rows" in names:
        rows = col("nonfinite_rows", 0)
        listed = raw["nonfinite_columns"].to_pylist()
        common = _common_columns(listed)
        own = np.array([bool(set(c or []) - common) for c in listed])
        mark("nonfinite", (rows > 0) & own,
             lambda i: f"{int(rows[i])} rows: {','.join(sorted(set(listed[i]) - common))[:80]}")  # fmt: skip
    # whole state frozen
    if "state_constant" in names:
        const = col("state_constant", 0) > 0
        commanded = (col("action_spread", np.nan) > 1e-3) & (not action_copied)
        if real:
            mark("state_frozen", const, "every state column constant")
        else:
            mark("state_frozen", const & commanded, "every state column constant, action moves")
    # stale arm: an arm's joints exactly constant while its action moves (some real arms read a
    # still joint exactly, abc-130k's parked YAM arms: constancy alone is not a fault); arms with
    # no such evidence are checked against the video in `finalize` (`arms_still`)
    for name in [m for m in names if m.startswith("arm_spread/")]:
        arm = name.split("/", 1)[1]
        const = col(name) == 0
        action = col(f"action_arm_spread/{arm}", np.nan)
        mark("arm_stale", const & (action > 0.01) & (not action_copied), f"{arm}: joints constant while commanded")
    # real robots: every arm exactly constant while a gripper works (RoboMIND ur5e-real: 89 % of
    # its episodes, the arm moving in the video); a parked arm's gripper does not move
    spreads = [m for m in names if m.startswith("arm_spread/")]
    grips = [m for m in names if m.startswith("gripper_spread/")]
    if real and spreads and grips:
        still = np.all([col(m) == 0 for m in spreads], axis=0)
        working = np.any([col(m) > 0 for m in grips], axis=0)
        mark("arm_stale", still & working, "every arm constant while a gripper moves")
    # held rows (real datasets: a state stream that stopped updating)
    if real and "repeat_run_s" in names:
        run = col("repeat_run_s", 0)
        # by design when a tenth of the root's episodes hold as long (a robot whose encoders
        # read a still arm exactly, pauses of a teleoperated recording)
        typical = max(base.get("repeat_run_s", 0.0) * 3, base.get("repeat_run_s_p90", 0.0) * 1.5)
        mark("state_held", (run >= max(HELD_SECONDS, typical)) & ~hits["state_frozen"],
             lambda i: f"{run[i]:.1f} s repeated")  # fmt: skip
    # jumps: spikes (out and back) and teleports; a fast step alone is not one (teleoperated
    # arms reach 25 rad/s with their action, abc-130k)
    if "spike_steps" in names:
        steps = col("spike_steps", 0) + col("teleport_steps", 0)
        many = steps > np.maximum(JUMP_MANY * pairs, 2)
        joint = raw["jump_joint"].to_pylist() if "jump_joint" in names else [None] * n
        ratio = col("jump_ratio", 0)
        text = lambda i: (f"{int(col('spike_steps')[i])} spikes, {int(col('teleport_steps')[i])} "  # noqa: E731
                          f"teleports, up to {HINGE_SPEED * ratio[i]:.0f} rad/s ({joint[i]})")  # fmt: skip
        mark("jump_many", many, text)
        mark("jump", (steps > 0) & ~many, text)
    # limits, unless most of the root is out (a convention: a sign, an offset)
    if "limit_rows" in names and base.get("limits_share", 0) < DESIGN_SHARE:
        share = col("limit_rows", 0) / np.maximum(interior, 1)
        joint = raw["limit_joint"].to_pylist()
        excess = col("limit_excess", 0)
        mark("limits", share > LIMIT_SHARE, lambda i: f"{joint[i]} by {excess[i]:.3f} ({share[i]:.0%} of frames)")
    # grippers
    for name in [m for m in names if m.startswith("gripper_spread/")]:
        arm = name.split("/", 1)[1]
        spread = col(name)
        # an action that copies the state (r ≈ 1 at lag 0 in the root) says nothing about it
        # (a command leads its state by a frame or more; a copy does not)
        copied = base.get(f"gripper_corr/{arm}", 0.0) >= 0.99 and base.get(f"gripper_lag/{arm}", 1) == 0
        commanded = col(f"gripper_action_spread/{arm}", np.nan) if not copied else np.full(n, np.nan)
        usual = base.get(f"gripper_action_spread/{arm}", np.nan)
        # commanded: its action moves by a tenth of the root's typical episode (an untouched
        # gripper reads a little noise); a parked arm's gripper is by design
        moved = commanded > 0.1 * usual if np.isfinite(usual) and usual > 0 else commanded > 0
        arm_moves = col(f"arm_spread/{arm}", np.inf) > ARM_WORKS  # an arm that works, not one at rest
        hand = _hand_of(arm, [m.split("/", 1)[1] for m in names if m.startswith("pose_speed/")])
        if hand is not None:  # a handheld gripper: its device must move (an idle hand is not)
            if f"pose_travel/{hand}" in names:
                arm_moves &= col(f"pose_travel/{hand}", np.inf) > HAND_TRAVEL
            else:
                arm_moves &= col(f"pose_speed/{hand}", np.inf) > HAND_MOVING
        # constant in a sixth of the root's episodes or more: a hand or gripper often unused
        # (one-handed tasks on a bimanual record), by design
        moving_root = base.get(f"gripper_constant_share/{arm}", 1.0) < GRIPPER_IDLE_SHARE
        const = (spread == 0) & moving_root & ~hits["state_frozen"] & arm_moves
        if f"gripper_action_spread/{arm}" in names and not copied:
            const &= moved
        elif hand is None:
            # a robot's gripper with no command to compare: an arm repositioning without a grasp
            # keeps it still by design (robocoin lane04's left arm); only the wrist view can tell
            # (`r4r.checks.gripper_view`)
            const[:] = False
        mark("gripper_constant", const, f"{arm}: constant")
        if f"gripper_low/{arm}" in names:
            railed = _railed(col(f"gripper_low/{arm}"), col(f"gripper_high/{arm}"))
            continuous = base.get(f"gripper_railed_share/{arm}", 1.0) < 0.2
            # a channel that follows its action is right even on the rails (a full open/close)
            follows = (col(f"gripper_best/{arm}", np.nan) > 0.5) & (not copied)
            mark("gripper_binary", railed & continuous & ~const & ~follows, f"{arm}: only its rails")
        if f"gripper_corr/{arm}" in names and not copied:
            r0 = col(f"gripper_corr/{arm}")
            typical = base.get(f"gripper_corr/{arm}", np.nan)
            strong = commanded > 0.3 * usual if np.isfinite(usual) and usual > 0 else commanded > 0
            mark("gripper_inverted", (r0 < -0.5) & (typical > 0.5) & strong,
                 lambda i, r=r0: f"{arm}: r {r[i]:.2f} with its action")  # fmt: skip
            lag, best = col(f"gripper_lag/{arm}"), col(f"gripper_best/{arm}")
            edge = np.abs(lag) >= np.nanmax(np.abs(lag)) if np.isfinite(lag).any() else np.zeros(n, bool)
            normal = base.get(f"gripper_lag/{arm}", np.nan)
            off = np.abs(lag - normal) > 5
            mark("gripper_lag", off & ~edge & (best > 0.5) & (typical > 0.5) & strong,
                 lambda i, g=lag: f"{arm}: lag {g[i]:+.0f} frames (dataset {normal:+.0f})")  # fmt: skip
    # state against an absolute action
    if "action_corr" in names and np.isfinite(base.get("action_corr", np.nan)) and not action_copied:
        corr, lag, slope, err = col("action_corr"), col("action_lag"), col("action_slope"), col("action_error")
        typical = base["action_corr"]
        joints = col("action_joints", 0)
        if typical > 0.8:
            # one joint inverted in an episode whose other joints follow (a still robot's small
            # commands correlate by chance)
            mark("action_sign", (col("action_negative", 0) > 0) & (corr > 0.5),
                 lambda i: f"{int(col('action_negative')[i])} joints r < -0.5")  # fmt: skip
            usual = base.get("action_lag", 0.0)
            mark("action_lag", (np.abs(lag - usual) > 5) & (joints > 0),
                 lambda i: f"lag {lag[i]:+.0f} frames (dataset {usual:+.0f})")  # fmt: skip
            usual_slope = base.get("action_slope", 1.0)
            off = (slope / usual_slope > 2) | (slope / usual_slope < 0.5)
            mark("action_scale", off & (corr > 0.5), lambda i: f"slope {slope[i]:.2f} (dataset {usual_slope:.2f})")
        p90 = base.get("action_error_p90", np.nan)
        if np.isfinite(p90):
            far = (err > max(5 * p90, 0.05)) & ~hits["state_frozen"]
            mark("action_mismatch", far, lambda i: f"median |state - action| {err[i]:.3f} (dataset p90 {p90:.3f})")
    # tracked poses
    for name in [m for m in names if m.startswith("pose_lost/")]:
        hand = name.split("/", 1)[1]
        lost = col(name, 0)
        mark("tracking_lost_most", lost > 0.5, lambda i, v=lost: f"{hand}: {v[i]:.0%} of frames")
        mark("tracking_lost", (lost > 0) & (lost <= 0.5), lambda i, v=lost: f"{hand}: {v[i]:.2%} of frames")
        jumps = col(f"pose_jumps/{hand}", 0)
        speed = col(f"pose_speed/{hand}", 0)
        mark("pose_jump", jumps > 0, lambda i, j=jumps, s=speed: f"{hand}: {int(j[i])} steps, up to {s[i]:.1f} m/s")
        if f"gravity_x/{hand}" in names:
            # the accelerometer's gravity turned into the record's world frame by the tracked
            # orientation stays put when the orientation is right; the length of its mean unit
            # vector over the episode drops when the orientation is wrong (or wanders)
            g = np.stack([col(f"gravity_{a}/{hand}") for a in "xyz"], 1)
            norm = np.linalg.norm(g, axis=1)
            mark("gravity", np.isfinite(norm) & (norm > 0) & (norm < GRAVITY_RESULTANT),
                 lambda i, v=norm: f"{hand}: gravity in the world frame wanders (resultant {v[i]:.2f})")  # fmt: skip
    # a fault of nan or flag severity in half a root's episodes or more is the dataset's own way
    # (a joint's representation, chunked tracking): reported for the root (`systematic`), not
    # per episode; invalid faults stay (RoboMIND ur5e-real's stale arms are 89 % of it)
    if n >= 20:
        for check, (level, _) in CHECKS.items():
            if level != "invalid" and check in SYSTEMATIC and hits[check].mean() >= DESIGN_SHARE:
                base.setdefault("systematic", {})[check] = round(float(hits[check].mean()), 3)
                hits[check][:] = False
                detail[check] = [None] * n
    for check in ignore:
        if check in hits:
            hits[check][:] = False
            detail[check] = [None] * n
    return {**{c: list(hits[c]) for c in CHECKS}, **{f"{c}/detail": detail[c] for c in CHECKS}}


def _common_columns(listed: list) -> set[str]:
    """State columns non-finite in most episodes: padding by design, not a fault."""

    counts: dict[str, int] = defaultdict(int)
    for row in listed:
        for c in row or []:
            counts[c] += 1
    return {c for c, k in counts.items() if k >= DESIGN_SHARE * max(len(listed), 1)}


# Checks whose hand's gripper, aperture and fingertips the export writes NaN, with their fault
GRIPPER_FAULTS = {"gripper_constant": "constant", "gripper_binary": "railed", "gripper_inverted": "inverted"}


def gripper_faults_of(details: dict[str, str | None]) -> list[str]:
    """`arm=fault` entries from the gripper checks' details (`<arm>: ...; <arm>: ...`)."""

    out = []
    for check, text in details.items():
        for part in str(text or "").split("; "):
            arm = part.split(":", 1)[0].strip()
            if arm and f"{arm}={GRIPPER_FAULTS[check]}" not in out:
                out.append(f"{arm}={GRIPPER_FAULTS[check]}")
    return out


def severity(flags: dict[str, bool]) -> str | None:
    found = {CHECKS[c][0] for c, v in flags.items() if v}
    return next((s for s in SEVERITIES if s in found), None)


def finalize(
    root: Path,
    raw: pa.Table,
    scan_errors: list[dict],
    video_sample: int = 16,
    checks: Path | None = None,
    seed: int = 0,
    ignore: Sequence[str] = (),
    lay: Layout | None = None,
    cache: Path | None = None,
) -> tuple[pa.Table, dict]:
    """Pass 2 (module doc): every episode of `meta/episodes`, its flags, reasons and severity,
    and the root's summary."""

    began = time.time()
    info = _info(root)
    fps = float(info["fps"])
    lay = lay or layout(root)
    summary: dict = {"root": f"{root.parent.parent.name}/{root.name}", "real": lay.real, "fps": fps,
                     "layout_notes": lay.notes, "scan_errors": scan_errors[:20]}  # fmt: skip
    meta = episodes_meta(root)
    md = meta.to_pydict()
    episodes = np.asarray(md["episode_index"], np.int64)
    n = len(episodes)
    summary["episodes"] = n
    total = int(info.get("total_episodes", n))
    from r4r.source_view import is_view, removed

    gone = set(removed(root)) if is_view(root) else set()  # a view: its removed episodes absent
    expected = sorted(set(range(total)) - gone)
    summary["meta_episode_index"] = (
        "ok" if n == total - len(gone) and len(set(episodes.tolist())) == n and episodes.tolist() == expected
        else f"{n} rows for {total} episodes, {len(set(episodes.tolist()))} distinct"
    )  # fmt: skip
    # raw rows by episode (the first occurrence)
    raw_index = {int(e): i for i, e in reversed(list(enumerate(raw["episode"].to_pylist())))} if raw.num_rows else {}
    base = baselines(raw) if raw.num_rows else {}
    summary["baselines"] = base
    judged = rules(raw, base, lay.real, ignore) if raw.num_rows else {}
    # per-episode table, in meta order
    flags = {c: np.zeros(n, bool) for c in CHECKS}
    details: dict[str, list] = {c: [None] * n for c in CHECKS}
    checked = np.zeros(n, bool)
    take = np.array([raw_index.get(int(e), -1) for e in episodes])
    if raw.num_rows:
        for c in CHECKS:
            values = np.asarray(judged[c], bool)
            have = take >= 0
            flags[c][have] = values[take[have]]
            d = judged[f"{c}/detail"]
            for i in np.flatnonzero(flags[c]):
                details[c][i] = d[take[i]]
        checked = take >= 0
    unreadable = {e["data_file"] for e in scan_errors}
    data_path = info.get("data_path", "")
    chunks = md.get("data/chunk_index") or [0] * n
    numbers = md.get("data/file_index") or [0] * n
    names_of = {}
    for c, f in set(zip(chunks, numbers, strict=True)):
        names_of[(c, f)] = data_path.format(chunk_index=c or 0, file_index=f or 0)
    file_of = [names_of[(c, f)] for c, f in zip(chunks, numbers, strict=True)]
    for i in [i for i, name in enumerate(file_of) if name in unreadable]:
        flags["data_unreadable"][i] = True
        details["data_unreadable"][i] = file_of[i]
    # index consistency
    lengths = np.asarray(md["length"], np.int64)
    rows_col = _raw_col(raw, "rows", take)
    problems: dict[int, list[str]] = defaultdict(list)
    for i in np.flatnonzero(checked & (rows_col != lengths)):
        problems[i].append(f"{int(rows_col[i])} rows, length {lengths[i]}")
    for name, text in (("frame_index_ok", "frame_index"), ("index_ok", "index not contiguous")):
        ok = _raw_col(raw, name, take)
        for i in np.flatnonzero(checked & (ok == 0)):
            problems[i].append(text)
    if "dataset_from_index" in md:
        first_index = _raw_col(raw, "index_first", take)
        expected = np.array([np.nan if v is None else v for v in md["dataset_from_index"]], np.float64)
        for i in np.flatnonzero(checked & np.isfinite(first_index) & (first_index != expected)):
            problems[i].append("index start")
    # episodes of readable data files that the scan did not find
    scanned_files = set(raw["data_file"].to_pylist()) if raw.num_rows else set()
    for i in np.flatnonzero(~checked):
        if file_of[i] in scanned_files:
            problems[i].append("no rows in its data file")
            checked[i] = True
    for i, found in problems.items():
        flags["index"][i] = True
        details["index"][i] = ", ".join(found)
    # fps
    if "ts_step" in raw.column_names:
        step = _raw_col(raw, "ts_step", take)
        off = np.abs(step * fps - 1) > 0.05
        off &= lengths > 2
        flags["fps_mismatch"] |= off & checked
        for i in np.flatnonzero(off & checked):
            details["fps_mismatch"][i] = f"{1 / step[i]:.2f} fps" if step[i] > 0 else "zero step"
    # videos: segments and files
    keys = video_keys(info)
    starts_override = _video_starts(root)
    files_needed: dict[tuple[str, int, int], list[int]] = defaultdict(list)
    columns_of: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    spans: dict[str, np.ndarray] = {}
    for key in keys:
        cname, fname = f"videos/{key}/chunk_index", f"videos/{key}/file_index"
        a_name, b_name = f"videos/{key}/from_timestamp", f"videos/{key}/to_timestamp"
        if not all(x in md for x in (cname, fname, a_name, b_name)):
            continue
        chunk = np.array([-1 if v is None else v for v in md[cname]], np.int64)
        number = np.array([-1 if v is None else v for v in md[fname]], np.int64)
        start = np.array([np.nan if v is None else v for v in md[a_name]], np.float64)
        stop = np.array([np.nan if v is None else v for v in md[b_name]], np.float64)
        none = (chunk < 0) | (number < 0) | ~np.isfinite(start) | ~np.isfinite(stop)
        for i in np.flatnonzero(none):
            flags["video_missing"][i] = True
            details["video_missing"][i] = f"{key}: no segment"
        frames = (stop - start) * fps
        ratio = frames / np.maximum(lengths, 1)
        # a segment at k or 1/k times the episode's rate (k = 2, 3, ...) runs at its own rate,
        # every frame present (FineART's 3x timestamps; `r4r.data.tables.RATE_TOLERANCE`)
        with np.errstate(divide="ignore", invalid="ignore"):
            inverse = 1 / ratio
        own_rate = ((np.round(ratio) >= 2) & (np.abs(ratio / np.round(ratio) - 1) < 0.05)) | (
            (np.round(inverse) >= 2) & (np.abs(inverse / np.round(inverse) - 1) < 0.05)
        )
        summary.setdefault("video_own_rate", {})[key] = int(np.sum(own_rate & ~none))
        off = (np.abs(frames - lengths) > 1.5) & ~own_rate
        for i in np.flatnonzero(~none & off & ~flags["video_span"]):
            flags["video_span"][i] = True
            details["video_span"][i] = f"{key}: {frames[i]:.1f} frames of video for {lengths[i]} rows"
        moved_start = start.copy()
        if starts_override:
            position = {int(e): i for i, e in enumerate(episodes)}
            for (e, k), t in starts_override.items():
                if k == key and int(e) in position:
                    moved_start[position[int(e)]] = t
        columns_of[key] = (chunk, number, moved_start, none)
        spans[key] = stop - start
        for c, f in set(zip(chunk[~none].tolist(), number[~none].tolist(), strict=True)):
            files_needed[(key, c, f)] = []
        # the same segment named by two episodes
        seg_id = np.stack([chunk, number, np.round(moved_start * 1e4).astype(np.int64)], 1)
        _, inverse, counts = np.unique(seg_id[~none], axis=0, return_inverse=True, return_counts=True)
        rows = np.flatnonzero(~none)
        for g in np.flatnonzero(counts > 1):
            members = rows[inverse.ravel() == g]
            for i in members:
                flags["duplicate_video"][i] = True
                details["duplicate_video"][i] = f"{key}: same segment as episode {episodes[members[members != i][0]]}"
    durations = _durations(root, info, list(files_needed), cache)
    summary["video_files"] = len(durations)
    bad_files = {}
    absent_video = np.zeros(n, bool)
    for key, (chunk, number, start, none) in columns_of.items():
        seconds = np.full(n, np.nan)
        problem = np.full(n, None, dtype=object)
        for i in np.flatnonzero(~none):
            sec, why = durations[(key, int(chunk[i]), int(number[i]))]
            seconds[i], problem[i] = sec, why
            if why != "missing" and why and not np.isfinite(sec):
                bad_files[f"{key}/{chunk[i]}/{number[i]}"] = why
        # a file the local delivery does not hold (a subset) is not a fault: not checked
        absent = ~none & (problem == "missing")
        absent_video |= absent
        broken = ~none & ~absent & np.array([p is not None and not np.isfinite(t) for p, t in zip(problem, seconds, strict=True)])
        for i in np.flatnonzero(broken):
            flags["video_missing"][i] = True
            details["video_missing"][i] = f"{key}: file {problem[i]}"
        end = start + np.where(np.isfinite(spans[key]), spans[key], lengths / fps)
        late = ~none & ~broken & np.isfinite(seconds) & (end > seconds + 1.5 / fps)
        for i in np.flatnonzero(late & ~flags["video_truncated"]):
            flags["video_truncated"][i] = True
            details["video_truncated"][i] = f"{key}: ends {end[i]:.2f} s, file {seconds[i]:.2f} s"
    summary["bad_video_files"] = dict(list(bad_files.items())[:20])
    summary["bad_video_file_count"] = len(bad_files)
    summary["episodes_video_absent"] = int(absent_video.sum())
    summary["video_files_absent"] = sum(1 for _, why in durations.values() if why == "missing")
    # duplicate states
    if "state_hash" in raw.column_names:
        by_hash: dict[str, list[int]] = defaultdict(list)
        hashes = raw["state_hash"].to_pylist()
        # a state that never moves (a parked or stale record) matches others by chance
        spreads = [n for n in raw.column_names if n.startswith("arm_spread/")]
        constant = np.ones(raw.num_rows, bool) if spreads else np.zeros(raw.num_rows, bool)
        for name in spreads:
            constant &= np.asarray(raw[name].to_numpy(zero_copy_only=False), dtype=np.float64) == 0
        if "state_constant" in raw.column_names:
            constant |= np.asarray(raw["state_constant"].to_pylist(), dtype=bool)
        for i in np.flatnonzero(checked & (take >= 0) & (lengths > 2)):
            if not constant[take[i]]:
                by_hash[hashes[take[i]]].append(i)
        for group in by_hash.values():
            if len(group) > 1:
                group = sorted(group, key=lambda j: int(episodes[j]))
                for i in group:
                    other = [int(episodes[j]) for j in group if j != i][:3]
                    flags["duplicate_data"][i] = True
                    details["duplicate_data"][i] = f"same state as episode {', '.join(map(str, other))}"
                for i in group[1:]:  # the lowest index is the original
                    flags["duplicate_copy"][i] = True
                    details["duplicate_copy"][i] = f"copy of episode {int(episodes[group[0]])}"
    # video order (state continuity, confirmed by scene cuts)
    if "first_state" in raw.column_names and keys:
        ends = {int(e): (fs, ls) for e, fs, ls in zip(raw["episode"].to_pylist(), raw["first_state"].to_pylist(), raw["last_state"].to_pylist(), strict=True)}  # fmt: skip
        try:
            moved, order_summary = _video_order(root, info, meta, ends)
        except Exception as error:
            moved, order_summary = {}, {"error": f"{type(error).__name__}: {error}"[:200]}
        summary["video_order"] = order_summary
        position = {int(e): i for i, e in enumerate(episodes)}
        for e, state in moved.items():
            i = position.get(e)
            if i is not None and state == "confirmed":
                flags["video_order"][i] = True
                details["video_order"][i] = "segment misplaced (state continuity, scene cuts)"
            elif i is not None:
                summary.setdefault("video_order_not_flagged", defaultdict(int))[state] += 1
    # sync and frozen of a production run
    if checks is not None and (checks / "flags.parquet").exists():
        f = pq.read_table(checks / "flags.parquet").to_pydict()
        position = {int(e): i for i, e in enumerate(episodes)}
        for e, s, z, rho in zip(f["episode"], f["sync_flagged"], f["frozen"], f["sync_rho"], strict=True):
            i = position.get(int(e))
            if i is None:
                continue
            if s:
                flags["sync"][i] = True
                details["sync"][i] = f"sync rho {rho}"
            if z:
                flags["frozen"][i] = True
                details["frozen"][i] = "frozen (r4r check)"
    # sampled frames: random episodes and those already flagged by the state
    video_checked = np.zeros(n, bool)
    if video_sample > 0 and keys:
        rng = np.random.default_rng(seed)
        still = _arms_still(raw, take) & checked & ~flags["arm_stale"] & ~flags["state_frozen"]
        interesting = np.flatnonzero((flags["state_frozen"] | flags["arm_stale"] | flags["duplicate_data"]
                                      | flags["video_span"] | flags["video_order"] | still) & ~absent_video)  # fmt: skip
        pool = np.flatnonzero((lengths >= 4) & checked & ~absent_video)
        pick = set(rng.choice(pool, min(video_sample, len(pool)), replace=False).tolist()) if len(pool) else set()
        if len(interesting):
            pick |= set(rng.choice(interesting, min(video_sample, len(interesting)), replace=False).tolist())
        changes = {}
        for i in sorted(pick):
            row = {k: md[k][i] for k in md}
            try:
                found = sample_video(root, info, row, keys, starts_override)
            except Exception as error:
                found = {"undecodable": [f"{type(error).__name__}"], "black": [], "frozen_video": [], "video_change": {}, "moving_share": 0.0}
            video_checked[i] = True
            changes[int(episodes[i])] = found["video_change"]
            if found["undecodable"]:
                flags["video_undecodable"][i] = True
                details["video_undecodable"][i] = "; ".join(found["undecodable"])
            if found["black"]:
                flags["video_black"][i] = True
                details["video_black"][i] = ", ".join(found["black"])
            if still[i] and found["moving_share"] >= 0.5 and lay.real:
                flags["arm_stale"][i] = True
                details["arm_stale"][i] = f"every arm constant while the video moves ({found['moving_share']:.0%} of frame pairs)"
            moved_state = not (flags["state_frozen"][i]) and _moves(raw, take[i])
            if found["frozen_video"] and moved_state:
                flags["video_frozen"][i] = True
                details["video_frozen"][i] = ", ".join(found["frozen_video"])
        summary["video_sampled"] = int(video_checked.sum())
        summary["video_change"] = {str(k): v for k, v in list(changes.items())[:50]}
    # output
    columns: dict[str, object] = {
        "episode": pa.array(episodes, pa.int64()),
        "length": pa.array(lengths, pa.int64()),
        "scanned": pa.array(checked),
        "video_sampled": pa.array(video_checked),
        "video_absent": pa.array(absent_video),
    }
    video_checks = ("video_undecodable", "video_black", "video_frozen")
    reasons: list[list[str]] = [[] for _ in range(n)]
    for c in CHECKS:
        for i in np.flatnonzero(flags[c]):
            reasons[i].append(f"{c}: {details[c][i]}" if details[c][i] else c)
    worst = np.full(n, None, dtype=object)
    for level in reversed(SEVERITIES):  # the worst last, so it wins
        hit = np.zeros(n, bool)
        for c, (s, _) in CHECKS.items():
            if s == level:
                hit |= flags[c]
        worst[hit] = level
    for c in CHECKS:
        values = flags[c].tolist()
        if c in video_checks:
            values = [v if s else None for v, s in zip(values, video_checked, strict=True)]
        elif c in ("video_missing", "video_truncated"):
            values = [None if a else v for v, a in zip(values, absent_video, strict=True)]
        elif c not in ("video_span", "duplicate_video", "data_unreadable", "sync", "frozen"):
            values = [v if s else None for v, s in zip(values, checked, strict=True)]
        elif c in ("sync", "frozen") and checks is None:
            values = [None] * n
        columns[c] = pa.array(values, pa.bool_())
    columns["severity"] = pa.array(list(worst), pa.string())
    columns["gripper_faults"] = pa.array(
        [gripper_faults_of({c: details[c][i] for c in GRIPPER_FAULTS if flags[c][i]}) for i in range(n)]
        if any(flags[c].any() for c in GRIPPER_FAULTS) else [[] for _ in range(n)],
        pa.list_(pa.string()),
    )
    columns["reasons"] = pa.array(reasons, pa.list_(pa.string()))
    for name in METRICS:
        if name in raw.column_names:
            columns[f"metric/{name}"] = pa.array(_raw_col(raw, name, take), pa.float64())
    table = pa.table(columns)
    summary["counts"] = {c: int(np.sum(flags[c])) for c in CHECKS}
    summary["severity"] = {s: int(np.sum(worst == s)) for s in SEVERITIES}
    summary["scanned"] = int(checked.sum())
    summary["seconds_finalize"] = round(time.time() - began, 1)
    return table, summary


def _arms_still(raw: pa.Table, take: np.ndarray) -> np.ndarray:
    """Per meta row, every arm's joints exactly constant (and something to say so)."""

    names = [n for n in raw.column_names if n.startswith("arm_spread/")]
    if not names or raw.num_rows == 0:
        return np.zeros(len(take), bool)
    still = np.ones(raw.num_rows, bool)
    for name in names:
        still &= np.asarray(raw[name].to_numpy(zero_copy_only=False), dtype=np.float64) == 0
    return np.where(take >= 0, still[np.maximum(take, 0)], False)


def _moves(raw: pa.Table, k: int) -> bool:
    """Whether every arm works (joint spread > `ARM_WORKS`) or every handheld device travels
    (> `HAND_TRAVEL`) in scanned episode `k`: then every camera's view must change (a camera on
    a parked arm, or a static view of it, stays still by design)."""

    if k < 0:
        return False
    arms = [n for n in raw.column_names if n.startswith("arm_spread/")]
    hands = [n for n in raw.column_names if n.startswith("pose_travel/")]
    if not arms and not hands:
        return False

    def value(name: str) -> float:
        v = raw[name][k].as_py()
        return -1.0 if v is None else float(v)

    return all(value(n) > ARM_WORKS for n in arms) and all(value(n) > HAND_TRAVEL for n in hands)


def _raw_col(raw: pa.Table, name: str, take: np.ndarray) -> np.ndarray:
    if name not in raw.column_names or raw.num_rows == 0:
        return np.full(len(take), np.nan)
    values = np.asarray(raw[name].to_numpy(zero_copy_only=False), dtype=np.float64)
    return np.where(take >= 0, values[np.maximum(take, 0)], np.nan)


def _video_starts(root: Path) -> dict[tuple[int, str], float]:
    try:
        from r4r.data.priors import load_priors
        from r4r.data.video_order import read_starts

        priors = load_priors(root)
        if priors.video_starts_path is not None:
            return read_starts(priors.video_starts_path)
    except Exception:
        pass
    return {}


def _durations(root: Path, info: JsonObject, files: list[tuple[str, int, int]], cache: Path | None = None) -> dict:
    """Per video file (key, chunk, file): its duration and problem (`_container_seconds`).
    The files `cache` (a JSON beside the outputs, or one a post filled from the shared cache,
    `r4r.produce.integrity_step`) already holds are not probed again; the others are, and
    `cache` is written with all of them."""

    from concurrent.futures import ThreadPoolExecutor

    known: dict = {}
    if cache is not None and cache.exists():
        known = {tuple(json.loads(k)): tuple(v) for k, v in json.loads(cache.read_text()).items()}
    missing = [f for f in files if f not in known]
    found = dict(probe_videos(root, info, missing)) if missing else {}
    if cache is not None and found:
        merged = known | found
        cache.write_text(json.dumps({json.dumps(list(k)): list(v) for k, v in merged.items()}))
    return {f: known[f] if f in known else found[f] for f in files}


def probe_videos(root: Path, info: JsonObject, files: Sequence[tuple[str, int, int]], threads: int = 8) -> list:
    """[((key, chunk, file), (seconds, problem))] of the given video files of `root`."""

    from concurrent.futures import ThreadPoolExecutor

    def one(item):
        key, c, f = item
        path = root / info["video_path"].format(video_key=key, chunk_index=c, file_index=f)
        return item, _container_seconds(path)

    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(one, files))


def video_files(root: Path, info: JsonObject | None = None, meta: pa.Table | None = None) -> list[tuple[str, int, int]]:
    """Every video file (key, chunk, file) `meta/episodes` names, sorted: the files pass 2
    measures (`_durations`)."""

    info = info or _info(root)
    meta = meta if meta is not None else episodes_meta(root)
    found: set[tuple[str, int, int]] = set()
    for key in video_keys(info):
        names = (f"videos/{key}/chunk_index", f"videos/{key}/file_index")
        if not all(n in meta.column_names for n in names):
            continue
        for c, f in zip(meta[names[0]].to_pylist(), meta[names[1]].to_pylist(), strict=True):
            if c is not None and f is not None and c >= 0 and f >= 0:
                found.add((key, int(c), int(f)))
    return sorted(found)


DURATION_SCHEMA = pa.schema([("key", pa.string()), ("chunk", pa.int64()), ("file", pa.int64()),
                             ("seconds", pa.float64()), ("problem", pa.string())])  # fmt: skip


def durations_table(durations: dict) -> pa.Table:
    """`_durations`' result as a table (the shared cache, `jupiter/hf/video_lengths.py`)."""

    items = sorted(durations.items())
    return pa.table({"key": [k[0] for k, _ in items], "chunk": [k[1] for k, _ in items],
                     "file": [k[2] for k, _ in items], "seconds": [float(v[0]) for _, v in items],
                     "problem": [v[1] for _, v in items]}, schema=DURATION_SCHEMA)  # fmt: skip


def durations_of(table: pa.Table) -> dict:
    d = table.to_pydict()
    return {(k, int(c), int(f)): (float(s), p)
            for k, c, f, s, p in zip(d["key"], d["chunk"], d["file"], d["seconds"], d["problem"], strict=True)}  # fmt: skip


def write_duration_cache(cache: Path, durations: dict) -> None:
    """`durations` into the JSON `_durations` reads."""

    cache.write_text(json.dumps({json.dumps(list(k)): list(v) for k, v in durations.items()}))


# ------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------


def _target(out: Path, root: Path) -> Path:
    return out / root.parent.parent.name / root.name


def ignored(root: Path) -> tuple[str, ...]:
    """Checks a dataset's priors declare by design (`integrity: {"ignore": [...]}`)."""

    try:
        from r4r.data.priors import load_priors

        raw = load_priors(root).integrity or {}
    except Exception:
        return ()
    return tuple(raw.get("ignore", []))  # type: ignore[union-attr]


def write_final(root: Path, target: Path, video_sample: int, checks: Path | None) -> dict:
    parts = sorted(target.glob("raw-*.parquet"))
    tables = [pq.read_table(p) for p in parts]
    tables = [t for t in tables if t.num_rows]
    raw = pa.concat_tables(tables, promote_options="permissive") if tables else pa.table({"episode": pa.array([], pa.int64())})
    errors = []
    for p in sorted(target.glob("raw-*.errors.json")):
        errors += json.loads(p.read_text())
    table, summary = finalize(
        root, raw, errors, video_sample, checks, ignore=ignored(root), cache=target / "video_files.json"
    )
    pq.write_table(table, target / "integrity.parquet")
    (target / "integrity.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return summary


@dataclass(frozen=True, slots=True)
class Integrity:
    """Scan a dataset root for corrupted episodes (`docs/episode-integrity.md`): per-episode
    flags, reasons and severity in `OUT/<family>/<dataset>/integrity.parquet`."""

    dataset: tyro.conf.Positional[str]
    out: tyro.conf.Positional[Path] = Path("integrity")
    # This process's data files: `i/n` takes files k with k mod n = i
    shard: str = "0/1"
    # Scan only this many data files, spread evenly (0: all)
    max_files: int = 0
    # Gather the shards and apply the rules: `auto` when this process covers every file
    finalize: Literal["auto", "yes", "no", "only"] = "auto"
    # Episodes whose frames are decoded (random, plus as many already flagged)
    video_sample: int = 16
    # A `r4r produce` output directory of this root (its `flags.parquet`: sync and frozen)
    checks: Path | None = None
    threads: int = 4

    def run(self) -> None:
        import os

        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(name, str(self.threads))
        from r4r.cli import dataset_root

        root = dataset_root(self.dataset)
        target = _target(self.out, root)
        target.mkdir(parents=True, exist_ok=True)
        worker, workers = (int(v) for v in self.shard.split("/"))
        if self.finalize != "only":
            files = data_files(root)
            if self.max_files and len(files) > self.max_files:
                pick = np.unique(np.linspace(0, len(files) - 1, self.max_files).round().astype(int))
                files = [files[i] for i in pick]
            mine = files[worker::workers]
            began = time.time()
            lay = layout(root)
            result = scan_files(root, mine, lay)
            name = f"raw-{worker:03d}-of-{workers:03d}"
            pq.write_table(result.table, target / f"{name}.parquet")
            (target / f"{name}.errors.json").write_text(json.dumps(result.errors) + "\n")
            print(f"{self.dataset}: {len(mine)} files, {result.table.num_rows} episodes, "
                  f"{len(result.errors)} errors, {time.time() - began:.1f} s")  # fmt: skip
        if self.finalize in ("yes", "only") or (self.finalize == "auto" and workers == 1):
            summary = write_final(root, target, self.video_sample, self.checks)
            print(json.dumps({k: summary[k] for k in ("root", "episodes", "scanned", "severity", "counts")}))
