# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pyarrow"]
# ///
"""Replay a robot dataset's forward kinematics from the dataset alone (format `r4r/1`,
`meta/robot/schema.json`, docs/output-spec.md in the r4r repository).

A LeRobot v3 dataset with a robot description holds the joint states (`observation.state`, or
`observation.joints.*`), the floating-base features (`observation.base*.pose`), the per-episode
calibration (`meta/episodes` `r4r/*` columns), the joint map (`meta/robot.json`) and the URDF
(`meta/robot/*.urdf`). This file turns them into every link's pose, every camera's pose and
projection, every end effector, fingertip, gripper opening and aperture, per frame, exactly as
the dataset's published values (`check`).

One file, standalone on purpose: numpy and pyarrow only (`huggingface_hub` is used when present
to find a token, never required). Every dataset ships a copy as `meta/robot/replay.py`.

    uv run meta/robot/replay.py check                        # this dataset, a sample of episodes
    uv run meta/robot/replay.py check . --episodes 0 1 2     # max error per feature
    uv run meta/robot/replay.py dump . 0 --out ep0.npz       # every value of episode 0
    uv run meta/robot/replay.py links .                      # the URDF's links and joints
    uv run replay.py check finerobotics/abc-130k --subpath datasets/abc-640x480 --sample 3

    from replay import Replay
    r = Replay("/path/to/dataset")                      # or Replay("org/repo", "datasets/x")
    r.episode(0)                    # {"observation.camera.top.pose": [T, 7], ...}
    r.joint_positions(0)            # {"left_joint1": [T], ...}
    r.link_pose(0, "left_link6")    # [T, 7]
    r.point(0, "left_link6", [0, 0, 0.1])               # [T, 3]
    r.camera(0, "top")              # pose, intrinsics, distortion, lens, size
    r.project(0, "top", r.point(0, "left_link6", [0, 0, 0.1]))   # [T, 1, 2] pixels
"""

from __future__ import annotations

import functools
import io
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FORMAT = "r4r/1"
POSE = ("x", "y", "z", "qx", "qy", "qz", "qw")
WORLD = "world"
# The spec's replay tolerance: max(TOLERANCE, RELATIVE × |x|) per stored value x (a pose's
# position by its norm), TOLERANCE for rotations (rad): float32 storage rounding
TOLERANCE = 1e-6
RELATIVE = 2.4e-7


# --------------------------------------------------------------------------------------------
# Rigid transforms


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """`Rz(yaw) Ry(pitch) Rx(roll)` (URDF)."""

    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def pose_matrix(vector: np.ndarray) -> np.ndarray:
    """`[..., 7]` (`x y z qx qy qz qw`) → `[..., 4, 4]` (NaN stays NaN)."""

    vector = np.asarray(vector, dtype=np.float64)
    x, y, z, w = (vector[..., k] for k in (3, 4, 5, 6))
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    out = np.zeros((*vector.shape[:-1], 4, 4))
    out[..., 0, 0], out[..., 0, 1], out[..., 0, 2] = (
        1 - 2 * (y * y + z * z),
        2 * (x * y - z * w),
        2 * (x * z + y * w),
    )
    out[..., 1, 0], out[..., 1, 1], out[..., 1, 2] = (
        2 * (x * y + z * w),
        1 - 2 * (x * x + z * z),
        2 * (y * z - x * w),
    )
    out[..., 2, 0], out[..., 2, 1], out[..., 2, 2] = (
        2 * (x * z - y * w),
        2 * (y * z + x * w),
        1 - 2 * (x * x + y * y),
    )
    out[..., :3, 3] = vector[..., :3]
    out[..., 3, 3] = 1.0
    return out


def pose_vector(matrix: np.ndarray) -> np.ndarray:
    """`[..., 4, 4]` → `[..., 7]` (`x y z qx qy qz qw`, unit quaternion, `qw ≥ 0`)."""

    m = np.asarray(matrix, dtype=np.float64)
    r = m[..., :3, :3]
    # Shepperd: the largest of 4w², 4x², 4y², 4z² gives a well-conditioned square root
    t = np.stack(
        [
            1 + r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2],
            1 + r[..., 0, 0] - r[..., 1, 1] - r[..., 2, 2],
            1 - r[..., 0, 0] + r[..., 1, 1] - r[..., 2, 2],
            1 - r[..., 0, 0] - r[..., 1, 1] + r[..., 2, 2],
        ],
        -1,
    )
    pick = np.nanargmax(np.where(np.isfinite(t), t, -np.inf), axis=-1)
    s = np.sqrt(np.maximum(np.take_along_axis(t, pick[..., None], -1)[..., 0], 1e-300)) * 2
    candidates = np.stack(
        [
            np.stack(
                [
                    (r[..., 2, 1] - r[..., 1, 2]) / s,
                    (r[..., 0, 2] - r[..., 2, 0]) / s,
                    (r[..., 1, 0] - r[..., 0, 1]) / s,
                    s / 4,
                ],
                -1,
            ),
            np.stack(
                [
                    s / 4,
                    (r[..., 0, 1] + r[..., 1, 0]) / s,
                    (r[..., 0, 2] + r[..., 2, 0]) / s,
                    (r[..., 2, 1] - r[..., 1, 2]) / s,
                ],
                -1,
            ),
            np.stack(
                [
                    (r[..., 0, 1] + r[..., 1, 0]) / s,
                    s / 4,
                    (r[..., 1, 2] + r[..., 2, 1]) / s,
                    (r[..., 0, 2] - r[..., 2, 0]) / s,
                ],
                -1,
            ),
            np.stack(
                [
                    (r[..., 0, 2] + r[..., 2, 0]) / s,
                    (r[..., 1, 2] + r[..., 2, 1]) / s,
                    s / 4,
                    (r[..., 1, 0] - r[..., 0, 1]) / s,
                ],
                -1,
            ),
        ],
        -2,
    )
    q = np.take_along_axis(candidates, pick[..., None, None], -2)[..., 0, :]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., 3:] < 0, -q, q)
    out = np.concatenate([m[..., :3, 3], q], -1)
    finite = np.isfinite(m).all((-1, -2))
    out[~finite] = np.nan
    return out


def base_matrix(base: dict, vector: np.ndarray) -> np.ndarray:
    """A floating base's poses `[T, 4, 4]` from its column `[T, 7]`. The robot's base (`name`
    "base") NaN in every frame is a mobile base whose motion is unknown: every pose is then in
    the base frame at each frame (spec 'Episode frame'), so it is the identity. A device's NaN
    stays NaN (its tracking lost)."""

    if base.get("name") == "base" and len(vector) and np.isnan(vector).all():
        return np.broadcast_to(np.eye(4), (len(vector), 4, 4)).copy()
    return pose_matrix(vector)


def _rotations(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """`[T, 4, 4]` rotations about the unit `axis` by `angle [T]` (Rodrigues)."""

    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    out = np.zeros((len(angle), 4, 4))
    out[:, :3, :3] = np.eye(3) + s * k + (1 - c) * (k @ k)
    out[:, 3, 3] = 1.0
    return out


def turn_matrices(keys: object, count: int) -> np.ndarray:
    """`[count, 4, 4]` rotations about a link's origin, from keyframes `[K, 4]` (frame, then a
    rotation vector in rad, link frame): each component linear in time between keyframes,
    held beyond the first and last (spec 'Kinematics', `link_turns`)."""

    rows = [np.asarray(k, dtype=np.float64) for k in keys]  # type: ignore[union-attr]  # list or array
    keys = np.asarray(rows, dtype=np.float64).reshape(-1, 4)
    keys = keys[np.argsort(keys[:, 0], kind="stable")]
    t = np.arange(count, dtype=np.float64)
    v = np.stack([np.interp(t, keys[:, 0], keys[:, k]) for k in (1, 2, 3)], 1)
    angle = np.linalg.norm(v, axis=1)
    axis = v / np.where(angle > 1e-12, angle, 1.0)[:, None]
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    k = np.zeros((count, 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 0] = -z, y, z
    k[:, 1, 2], k[:, 2, 0], k[:, 2, 1] = -x, -y, x
    s, c = np.sin(angle)[:, None, None], (1 - np.cos(angle))[:, None, None]
    out = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
    out[:, :3, :3] = np.eye(3) + s * k + c * (k @ k)
    return out


# --------------------------------------------------------------------------------------------
# URDF


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str  # fixed | revolute | continuous | prismatic | floating
    parent: str
    child: str
    origin: np.ndarray  # 4×4
    axis: np.ndarray
    mimic: tuple[str, float, float] | None  # source joint, multiplier, offset


def parse_urdf(text: str) -> list[Joint]:
    """The URDF's joints, parents before children (from `world` or the root link)."""

    root = ET.fromstring(text)
    joints = []
    for j in root.iter("joint"):
        origin = np.eye(4)
        o = j.find("origin")
        if o is not None:
            origin[:3, :3] = rpy_matrix(*(float(v) for v in o.get("rpy", "0 0 0").split()))
            origin[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        axis_element = j.find("axis")
        axis = np.array(
            [
                float(v)
                for v in (axis_element.get("xyz") if axis_element is not None else "1 0 0").split()
            ]
        )
        mimic = j.find("mimic")
        joints.append(
            Joint(
                j.get("name", ""),
                j.get("type", "fixed"),
                j.find("parent").get("link"),  # type: ignore[union-attr]
                j.find("child").get("link"),  # type: ignore[union-attr]
                origin,
                axis / np.linalg.norm(axis),
                None
                if mimic is None
                else (
                    mimic.get("joint", ""),
                    float(mimic.get("multiplier", 1)),
                    float(mimic.get("offset", 0)),
                ),
            )
        )
    children = {j.child for j in joints}
    ordered, known = [], {j.parent for j in joints} - children
    while len(ordered) < len(joints):
        ready = [j for j in joints if j.parent in known and j.child not in known]
        assert ready, "the URDF is not a tree"
        ordered += ready
        known |= {j.child for j in ready}
    return ordered


SHARED = WORLD  # the frame group of bases without `frame` (spec 'Frame groups')


def frame_groups(robot: dict) -> dict[str, list[str]]:
    """Frame group id → the bases in it (`bases[].frame`; absent: the shared group `world`).
    Bodies of different groups are in unrelated frames: never drawn into each other's
    cameras."""

    out: dict[str, list[str]] = {}
    for b in robot.get("bases") or []:
        out.setdefault(b.get("frame") or SHARED, []).append(b["name"])
    return out


def link_frame(robot: dict, urdf: list[Joint], link: str) -> str:
    """The frame group of a URDF link: that of the nearest floating base at or above it, the
    shared group `world` when none is (a static camera, a fixed robot)."""

    groups = {b["link"]: b.get("frame") or SHARED for b in robot.get("bases") or [] if b.get("link")}
    parent = {j.child: j.parent for j in urdf}
    seen = set()
    while link not in groups and link in parent and link not in seen:
        seen.add(link)
        link = parent[link]
    return groups.get(link, SHARED)


def urdf_links(urdf: list[Joint]) -> list[str]:
    """Every link of a parsed URDF, parents before children (`world` included when a joint
    hangs from it)."""

    roots = list(dict.fromkeys(j.parent for j in urdf if j.parent not in {k.child for k in urdf}))
    return roots + [j.child for j in urdf]


# --------------------------------------------------------------------------------------------
# Joint map (spec 'Kinematics', steps 1-5)


def _backlash(value: np.ndarray, play: float) -> np.ndarray:
    out = value.copy()
    held = float(value[0])
    for t, x in enumerate(value.tolist()):
        held = min(max(held, x - play / 2), x + play / 2)
        out[t] = held
    return out


def resampled(value: np.ndarray, period: float) -> np.ndarray:
    """A low-rate channel repeated at the frame rate, interpolated between its samples.

    The samples are the frames where the value changes (each at the frame it first appears),
    plus the first frame. A gap longer than `1.5 · period` frames is a still channel: it gets
    one more sample `period` frames before the next change, holding the old value, so the
    motion starts one update before it shows. Between samples the curve is monotone cubic
    (Fritsch–Carlson PCHIP: no overshoot past either sample, flat at a held one); after the
    last sample the value holds. `value` `[T]`, `period` in frames (priors joint `period`).

    Ref: Fritsch & Carlson, SIAM J. Numer. Anal. 17(2), 1980
    """

    count = len(value)
    if count < 3 or not np.isfinite(value).all():
        return value
    knots = [0, *(np.flatnonzero(value[1:] != value[:-1]) + 1).tolist()]
    if len(knots) == 1:
        return value
    step = max(1, round(period))
    frames: list[int] = []
    for a, b in zip(knots, [*knots[1:], None]):
        frames.append(a)
        if b is not None and b - a > 1.5 * period:
            frames.append(b - step)
    x = np.asarray(frames, np.float64)
    y = value[np.asarray(frames)].astype(np.float64)  # an added sample holds the old value
    h = np.diff(x)
    slope = np.diff(y) / h
    m = np.zeros_like(y)
    # Interior: weighted harmonic mean of the neighbouring slopes, 0 at an extremum
    same = slope[:-1] * slope[1:] > 0
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = (w1 + w2) / (w1 / slope[:-1] + w2 / slope[1:])
    m[1:-1] = np.where(same, mean, 0.0)
    # Ends: the shape-preserving three-point formula (SciPy's); the slope with one segment
    two = len(h) > 1
    for end, near, far in ((0, 0, 1 if two else 0), (-1, -1, -2 if two else -1)):
        d0, d1, h0, h1 = slope[near], slope[far], h[near], h[far]
        edge = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(edge) != np.sign(d0):
            edge = 0.0
        elif np.sign(d0) != np.sign(d1) and abs(edge) > 3 * abs(d0):
            edge = 3 * d0
        m[end] = edge
    # Cubic Hermite between samples, held after the last
    t = np.arange(count, dtype=np.float64)
    out = value.astype(np.float64).copy()
    inside = t < x[-1]
    k = np.clip(np.searchsorted(x, t[inside], side="right") - 1, 0, len(h) - 1)
    s = (t[inside] - x[k]) / h[k]
    # Hermite basis written so a held span (equal samples, zero slopes) stays exactly flat
    h10, h01, h11 = s * (1 - s) ** 2, s**2 * (3 - 2 * s), s**2 * (s - 1)
    out[inside] = y[k] + h01 * (y[k + 1] - y[k]) + h[k] * (h10 * m[k] + h11 * m[k + 1])
    out[~inside] = y[-1]
    return out


def _shifted(value: np.ndarray, shift: float) -> np.ndarray:
    """`q(t + δt)`, linear between frames, clamped to the episode."""

    count = len(value)
    at = np.clip(np.arange(count, dtype=np.float64) + shift, 0, count - 1)
    below = np.floor(at).astype(np.int64)
    above = np.minimum(below + 1, count - 1)
    fraction = at - below
    return value[below] * (1 - fraction) + value[above] * fraction


def _number(value: object, default: float = 0.0) -> float:
    """A per-episode scalar; null (an older dataset without the column) is `default`."""

    return default if value is None else float(value)  # type: ignore[arg-type]


def joint_positions(
    robot: dict, episode: dict, columns: dict[str, np.ndarray], urdf: list[Joint]
) -> dict[str, np.ndarray]:
    """URDF joint values `[T]` per joint (spec 'Kinematics', steps 1-5): rows, map, lag,
    offsets, mimic. `columns`: the episode's features (`[T, n]`), `episode`: its row of
    `meta/episodes`."""

    count = int(episode["length"])
    rows = np.clip(np.arange(count) + int(_number(episode.get("r4r/state_shift"))), 0, count - 1)
    lag = robot.get("lag") or {}
    offsets = episode.get("r4r/joint_offsets")
    q: dict[str, np.ndarray] = {}
    for k, j in enumerate(robot["joints"]):
        if j.get("feature") is None:
            value = np.zeros(count)
        else:

            def mapped(feature: str, index: int, j: dict = j) -> np.ndarray:
                raw = np.asarray(columns[feature], np.float64).reshape(count, -1)[:, index]
                if j.get("period"):
                    raw = resampled(raw, j["period"])
                value = j.get("sign", 1.0) * raw[rows]
                if j.get("from") is not None and j.get("to") is not None:
                    (s0, s1), (t0, t1) = j["from"], j["to"]
                    value = t0 + (value - s0) * (t1 - t0) / (s1 - s0)
                return value

            value = mapped(j["feature"], j["index"])
            if j.get("squeeze"):
                # A force-controlled gripper motor past contact (Toyota HSR): the fingers rest
                # `offset` beyond the reading while the command exceeds it by `gap`
                s = j["squeeze"]
                command = mapped(s["feature"], s["index"])
                value = np.where(
                    command - value > s["gap"], np.minimum(value + s["offset"], command), value
                )
            if j.get("knots"):
                xs, qs = zip(*j["knots"])
                value = np.interp(value, xs, qs)
            if j.get("play"):
                value = _backlash(value, j["play"])
            if j.get("clip") is not None:
                value = np.clip(value, *j["clip"])
        extra = next(
            (
                v
                for e, v in (lag.get("joint_time_offsets") or {}).items()
                if re.fullmatch(e, j["joint"])
            ),
            0.0,
        )
        shift = _number(episode.get("r4r/time_offset")) + float(extra)
        if shift:
            value = _shifted(value, shift)
        # A full solve's own time offset, interpolated on top (offsets commute with it)
        solve = _number(episode.get("r4r/time_offset_solve"))
        if solve:
            value = _shifted(value, solve)
        offset = 0.0 if offsets is None else float(offsets[k])
        q[j["joint"]] = value + offset
    for joint in urdf:
        if joint.mimic is not None:
            source, multiplier, offset = joint.mimic
            q[joint.name] = offset + multiplier * q.get(source, np.zeros(count))
    return q


# --------------------------------------------------------------------------------------------
# Forward kinematics (spec 'Kinematics', steps 6-7)


def link_poses(
    urdf: list[Joint],
    q: dict[str, np.ndarray],
    bases: dict[str, np.ndarray],
    origins: dict[str, np.ndarray],
    count: int,
) -> dict[str, np.ndarray]:
    """Every link's pose `[T, 4, 4]` in the episode frame: floating joints take their child's
    pose from `bases` (link → `[T, 4, 4]`), `origins` replaces joint origins (joint → 4×4)."""

    eye = np.broadcast_to(np.eye(4), (count, 4, 4))
    poses: dict[str, np.ndarray] = {WORLD: eye}
    for joint in urdf:
        parent = poses.get(joint.parent, eye)
        if joint.kind == "floating":
            poses[joint.child] = bases[joint.child]
            continue
        local = origins.get(joint.name, joint.origin)
        value = q.get(joint.name, np.zeros(count))
        if joint.kind in ("revolute", "continuous"):
            local = local @ _rotations(joint.axis, value)
        elif joint.kind == "prismatic":
            motion = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
            motion[:, :3, 3] = joint.axis * value[:, None]
            local = local @ motion
        poses[joint.child] = parent @ local
    return poses


def _point(poses: dict[str, np.ndarray], link: str, offset: object) -> np.ndarray:
    """A point rigid on `link` (`offset` in the link frame) in the episode frame, `[T, 3]`."""

    at = poses[link]
    return (at[:, :3, :3] @ np.asarray(offset, np.float64)) + at[:, :3, 3]


def _opening(effector: dict, poses: dict[str, np.ndarray], link: str) -> np.ndarray:
    """A parallel gripper's opening `max((p_a - p_b) . y - closed, 0)` (m) from link poses."""

    y = (poses[link] @ pose_matrix(np.asarray(effector["link_from_ee"], np.float64)))[:, :3, 1]
    a, b = (_point(poses, p["link"], p["offset"]) for p in effector["pads"])
    return np.maximum(((a - b) * y).sum(-1) - effector["closed"], 0.0)


def floating_bases(robot: dict, columns: dict[str, np.ndarray], count: int) -> dict:
    """Floating-base link → its poses `[T, 4, 4]` (spec 'Kinematics', `B_t`)."""

    return {
        b["link"]: base_matrix(b, np.asarray(columns[b["feature"]], np.float64).reshape(count, 7))
        for b in robot.get("bases") or []
        if b.get("link")
    }


def joint_origins(episode: dict) -> dict[str, np.ndarray]:
    """The episode's joint origin overrides (`r4r/joint/<joint>/origin`), joint → 4×4."""

    return {
        key.split("/")[2]: pose_matrix(np.asarray(value, np.float64))
        for key, value in episode.items()
        if key.startswith("r4r/joint/") and key.endswith("/origin") and value is not None
    }


def camera_matrix(
    episode: dict, cam: str, poses: dict[str, np.ndarray], count: int
) -> np.ndarray:
    """A camera's poses `[T, 4, 4]` in the episode frame (OpenCV axes)."""

    link = episode.get(f"r4r/camera/{cam}/link") or WORLD
    value = episode.get(f"r4r/camera/{cam}/link_from_camera")
    mount = pose_matrix(np.full(7, np.nan) if value is None else np.asarray(value, np.float64))
    turns = episode.get(f"r4r/camera/{cam}/link_turns")
    if link == WORLD:
        return np.broadcast_to(mount, (count, 4, 4)).copy()
    if turns is not None and len(turns):  # a mount turned within the episode
        return poses[link] @ turn_matrices(turns, count) @ mount
    return poses[link] @ mount


def episode_values(
    robot: dict, episode: dict, columns: dict[str, np.ndarray], urdf: list[Joint]
) -> dict[str, np.ndarray]:
    """Every r4r value of one episode that forward kinematics gives (spec 'Kinematics')."""

    count = int(episode["length"])
    q = joint_positions(robot, episode, columns, urdf)
    bases = floating_bases(robot, columns, count)
    origins = joint_origins(episode)
    poses = link_poses(urdf, q, bases, origins, count)
    # Frames where a floating base (a handheld device) has no pose: its jaws' opening is taken
    # with the base at the origin (the opening is the same in any device pose)
    lost = any(not np.isfinite(m).all() for m in bases.values())

    @functools.lru_cache(maxsize=None)
    def rigid() -> dict[str, np.ndarray]:
        held = {
            k: np.where(np.isfinite(m).all((1, 2))[:, None, None], m, np.eye(4))
            for k, m in bases.items()
        }
        return link_poses(urdf, q, held, origins, count)

    out: dict[str, np.ndarray] = {}
    for cam in robot.get("cameras") or {}:
        out[f"observation.camera.{cam}.pose"] = pose_vector(
            camera_matrix(episode, cam, poses, count)
        )
    for arm, e in (robot.get("effectors") or {}).items():
        link = poses[e["link"]]
        value = episode.get(f"r4r/ee/{arm}/link_from_ee")
        mount = pose_matrix(np.asarray(e["link_from_ee"] if value is None else value, np.float64))
        pose = link @ mount
        # A per-episode correction of the end effector's position in the episode frame
        shift = episode.get(f"r4r/ee/{arm}/shift")
        if shift is not None:
            pose[:, :3, 3] += np.asarray(shift, np.float64)
        out[f"observation.ee.{arm}.pose"] = pose_vector(pose)
        width = None
        if e.get("type") == "parallel" and len(e.get("pads") or []) == 2:
            width = _opening(e, poses, e["link"])
            if np.isnan(width).any() and lost:  # a device's tracking lost: the same opening
                width = np.where(np.isnan(width), _opening(e, rigid(), e["link"]), width)
            out[f"observation.ee.{arm}.gripper"] = width
        tips = {n: _point(poses, p["link"], p["offset"]) for n, p in (e.get("fingertips") or {}).items()}
        if e.get("aperture") == "gripper" and width is not None:
            out[f"observation.ee.{arm}.aperture"] = width
        elif e.get("aperture") == "thumb-index":
            out[f"observation.ee.{arm}.aperture"] = np.linalg.norm(
                tips["thumb"] - tips["index"], axis=-1
            )
        if tips:
            out[f"observation.ee.{arm}.fingertips"] = np.stack(list(tips.values()), 1)
    return out


# --------------------------------------------------------------------------------------------
# Cameras


def distort(points: np.ndarray, distortion: np.ndarray, lens: str) -> np.ndarray:
    """Normalised image coordinates `[..., 2]` of camera-frame points `[..., 3]` through the
    lens: `ρ = d(s) = s (1 + k1 s² + k2 s⁴ + k3 s⁶ + k4 s⁸)` along the point's direction, with
    `s = r / z` (pinhole: OpenCV radial `k1 k2 k3`, the 4th is 0) or `s = atan2(r, z)`
    (fisheye: OpenCV fisheye / Kannala–Brandt `k1..k4`). `distortion [..., 4]` broadcasts."""

    p = np.asarray(points, np.float64)
    xy, z = p[..., :2], p[..., 2]
    r = np.sqrt(np.maximum((xy**2).sum(-1), 1e-24))
    k = np.nan_to_num(np.asarray(distortion, np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.arctan2(r, z) if lens == "fisheye" else r / z
    s2 = s * s
    k1, k2, k3, k4 = (k[..., i] for i in range(4))
    rho = s * (1 + s2 * (k1 + s2 * (k2 + s2 * (k3 + s2 * k4))))
    return xy * (rho / r)[..., None]


def project_points(
    points: np.ndarray, intrinsics: np.ndarray, distortion: np.ndarray, lens: str
) -> np.ndarray:
    """Pixels `[..., 2]` of camera-frame points `[..., 3]` (OpenCV axes, pixel centres at
    integers); intrinsics `fx fy cx cy`. Points at or behind the image plane (pinhole) or past
    the lens's half sphere (fisheye, z ≤ 0 too) are NaN."""

    p = np.asarray(points, np.float64)
    uv = distort(p, distortion, lens)
    f, c = np.asarray(intrinsics)[..., None, :2], np.asarray(intrinsics)[..., None, 2:4]
    if uv.ndim == 2:
        f, c = f[..., 0, :], c[..., 0, :]
    out = uv * f + c
    out[~(p[..., 2] > 0)] = np.nan
    return out


# --------------------------------------------------------------------------------------------
# Checking


def _legacy_nan(name: str, stored: np.ndarray, replayed: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Frames where a dataset written before a NaN refinement stores NaN and the replay a value
    (spec 'Compatibility'), restricted to `allowed` frames."""

    s = np.isnan(stored).reshape(len(stored), -1).any(1)
    r = np.isfinite(replayed).reshape(len(replayed), -1).all(1)
    return s & r & allowed


def compare(
    computed: dict[str, np.ndarray],
    stored: dict[str, np.ndarray],
    refinable: dict[str, np.ndarray] | None = None,
) -> dict[str, dict[str, float]]:
    """Per feature: `m` the largest difference (m or the value's unit; a position by its norm),
    `rad` the largest rotation (poses), `excess` the largest ratio to the spec tolerance (≤ 1:
    exact), `filled` the frames the replay fills where the dataset stores NaN under an earlier
    rule of the spec (`refinable`: feature → allowed frames `[T]`, spec 'Compatibility'). A NaN
    in one but not the other, elsewhere, is infinite."""

    out = {}
    refinable = refinable or {}
    for name, value in computed.items():
        other = np.asarray(stored[name], np.float64).reshape(value.shape).copy()
        value = value.copy()
        filled = 0
        if name in refinable:
            fill = _legacy_nan(name, other, value, refinable[name])
            filled = int(fill.sum())
            value[fill] = np.nan
            other[fill] = np.nan
        if (np.isnan(value) != np.isnan(other)).any():
            out[name] = {"m": math.inf, "rad": math.inf, "excess": math.inf, "filled": filled}
            continue
        if name.endswith(".pose"):
            finite = np.isfinite(value).all(-1)
            a, b = value[finite], other[finite]
            dot = np.abs((a[:, 3:] * b[:, 3:]).sum(-1) / np.linalg.norm(b[:, 3:], axis=-1))
            angle = 2 * np.arccos(np.clip(dot, -1, 1))
            position = np.linalg.norm(a[:, :3] - b[:, :3], axis=-1)
            scale = np.maximum(TOLERANCE, RELATIVE * np.linalg.norm(b[:, :3], axis=-1))
            d, r = float(position.max(initial=0)), float(angle.max(initial=0))
            excess = max(float((position / scale).max(initial=0)), r / TOLERANCE)
        else:
            diff = np.abs(value - other)
            scale = np.maximum(TOLERANCE, RELATIVE * np.abs(other))
            d, r = float(np.nanmax(diff, initial=0)), 0.0
            excess = float(np.nanmax(diff / scale, initial=0))
        out[name] = {"m": d, "rad": r, "excess": excess, "filled": filled}
    return out


def errors(
    computed: dict[str, np.ndarray], stored: dict[str, np.ndarray]
) -> dict[str, tuple[float, float]]:
    """Per feature, the largest difference (m or the value's unit) and rotation (rad, poses);
    a NaN in one but not the other counts as infinite."""

    return {k: (v["m"], v["rad"]) for k, v in compare(computed, stored).items()}


def refinable_frames(robot: dict, columns: dict[str, np.ndarray], count: int, names: list[str]) -> dict:
    """The frames where an earlier rule of the spec left a value NaN that the current replay
    gives (spec 'Compatibility'): (1) every value of an episode whose mobile base motion is
    unknown (`observation.base.pose` NaN in every frame; NaN before 2026-11-21); (2) a parallel
    gripper's `gripper` / `aperture` on frames where a floating base has no pose (a handheld
    device's tracking lost; NaN before 2026-11-24)."""

    out: dict[str, np.ndarray] = {}
    lost = np.zeros(count, bool)
    for b in robot.get("bases") or []:
        value = np.asarray(columns[b["feature"]], np.float64).reshape(count, 7)
        if b.get("name") == "base" and len(value) and np.isnan(value).all():
            return {n: np.ones(count, bool) for n in names}
        if b.get("link"):
            lost |= ~np.isfinite(value).all(1)
    if lost.any():
        for n in names:
            if n.endswith((".gripper", ".aperture")):
                out[n] = lost
    return out


# --------------------------------------------------------------------------------------------
# Descriptions


def description(robot: dict, group: str | None) -> dict:
    """The robot of a priors group (`robot.json` `groups`: a dataset mixing robots, each with
    its own URDF, chosen per episode by `r4r/group`); the top level when `group` is null."""

    return robot if not group else {**robot, **robot["groups"][group]}


def inputs(robot: dict) -> list[str]:
    """The features a replay reads: the joint map's and the floating bases'."""

    features = {j["feature"] for j in robot["joints"] if j.get("feature")}
    features |= {j["squeeze"]["feature"] for j in robot["joints"] if j.get("squeeze")}
    return sorted(features | {b["feature"] for b in robot.get("bases") or []})


# The `meta/episodes` columns a replay reads besides the `r4r/` ones (LeRobot's per-feature
# `stats/` and video columns are most of the bytes, and are not read)
EPISODE_COLUMNS = ("episode_index", "length", "data/chunk_index", "data/file_index")
# Bulky audit columns a replay never needs (`Replay.row` reads them)
AUDIT_COLUMNS = re.compile(r"^r4r/(record$|integrity/)")
# Per-frame features r4r publishes (besides the joint-state features it may add)
R4R_FEATURES = re.compile(r"^(observation\.(camera|ee|base)\.|r4r/)")


# --------------------------------------------------------------------------------------------
# Files: a local root, or a Hugging Face dataset read by HTTP range requests


class _Local:
    def __init__(self, root: Path) -> None:
        self.root = root

    def __str__(self) -> str:
        return str(self.root)

    def text(self, path: str) -> str:
        return (self.root / path).read_text()

    def exists(self, path: str) -> bool:
        return (self.root / path).exists()

    def list(self, folder: str, suffix: str) -> list[str]:
        base = self.root / folder
        return sorted(str(p.relative_to(self.root)) for p in base.rglob(f"*{suffix}"))

    def open(self, path: str) -> io.RawIOBase:
        return open(self.root / path, "rb")  # noqa: SIM115


def _token() -> str | None:
    """A Hugging Face token: `HF_TOKEN`, huggingface_hub's (when installed), or the CLI's
    token file; None for public datasets."""

    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from huggingface_hub import get_token  # type: ignore[import-not-found]

        return get_token()
    except Exception:  # noqa: BLE001  # not installed, or no token
        pass
    path = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token"
    return path.read_text().strip() if path.exists() else None


class _NoAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect without the Hub token when it leaves the Hub's host (signed CDN
    URLs reject a second credential)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(
            req.full_url
        ).netloc:
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


class Hub:
    """A dataset folder on the Hugging Face Hub, read over HTTPS: whole small files, range
    requests into parquet files (pinned to one commit). `requests` counts the HTTP requests;
    `pause` (s) spaces them."""

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    requests = 0
    pause = float(os.environ.get("R4R_REPLAY_PAUSE", "0"))

    def __init__(self, repo: str, subpath: str = "", revision: str | None = None, token: str | None = None) -> None:
        self.repo, self.subpath = repo, subpath.strip("/")
        self.token = token if token is not None else _token()
        self.opener = urllib.request.build_opener(_NoAuthOnRedirect())
        found = self.json(f"/api/datasets/{repo}/revision/{urllib.parse.quote(revision or 'main', safe='')}")
        self.revision = found["sha"]

    def __str__(self) -> str:
        return f"hf://datasets/{self.repo}@{self.revision[:10]}/{self.subpath}"

    def request(self, url: str, headers: dict | None = None):  # noqa: ANN201
        if Hub.pause:
            time.sleep(Hub.pause)
        Hub.requests += 1
        headers = dict(headers or {})
        if os.environ.get("R4R_REPLAY_DEBUG"):
            print(f"GET {url[:150]} {headers.get('Range', '')}", file=sys.stderr, flush=True)
        if self.token and url.startswith(self.endpoint):
            headers["Authorization"] = f"Bearer {self.token}"
        for attempt in range(5):
            try:
                return self.opener.open(urllib.request.Request(url, headers=headers), timeout=120)
            except urllib.error.HTTPError as error:
                if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                    raise
            except (urllib.error.URLError, TimeoutError):
                if attempt == 4:
                    raise
            time.sleep(2 ** (attempt + 1))
        raise AssertionError("unreachable")

    def json(self, path: str):  # noqa: ANN201
        with self.request(self.endpoint + path) as response:
            return json.loads(response.read())

    def url(self, path: str) -> str:
        full = "/".join(p for p in (self.subpath, path) if p)
        return f"{self.endpoint}/datasets/{self.repo}/resolve/{self.revision}/{urllib.parse.quote(full)}"

    def text(self, path: str) -> str:
        with self.request(self.url(path)) as response:
            return response.read().decode()

    def exists(self, path: str) -> bool:
        try:
            self.text(path)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return False
            raise
        return True

    def list(self, folder: str, suffix: str) -> list[str]:
        full = "/".join(p for p in (self.subpath, folder) if p)
        url = f"{self.endpoint}/api/datasets/{self.repo}/tree/{self.revision}/{urllib.parse.quote(full)}?recursive=true"
        found = []
        while url:
            with self.request(url) as response:
                found += json.loads(response.read())
                link = response.headers.get("Link") or ""
            match = re.search(r'<([^>]+)>;\s*rel="next"', link)
            url = match.group(1) if match else ""
        cut = len(self.subpath) + 1 if self.subpath else 0
        return sorted(
            f["path"][cut:] for f in found if f["type"] == "file" and f["path"].endswith(suffix)
        )

    def open(self, path: str) -> io.RawIOBase:
        return _RangeFile(self, self.url(path))


class _RangeFile(io.RawIOBase):
    """A remote file read by HTTP range requests, keeping what it fetched: the parquet footer
    in one or two requests (`tail`), a row group's columns in one (`prefetch`)."""

    tail = 1 << 18
    block = 1 << 20
    gap = 1 << 20

    def __init__(self, hub: Hub, url: str) -> None:
        self.hub, self.source, self.url, self.position = hub, url, url, 0
        self.spans: list[tuple[int, bytes]] = []
        with hub.request(url, {"Range": f"bytes=-{self.tail}"}) as response:
            data = response.read()
            self.url = response.geturl()  # the CDN's signed URL: no Hub request per range
            whole = response.headers.get("Content-Range")
        self.size = int(whole.rsplit("/", 1)[1]) if whole else len(data)
        self.spans.append((self.size - len(data), data))

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.position, 2: self.size}[whence]
        self.position = base + offset
        return self.position

    def _fetch(self, start: int, end: int) -> None:
        if start >= end:
            return
        headers = {"Range": f"bytes={start}-{end - 1}"}
        try:
            with self.hub.request(self.url, headers) as response:
                data = response.read()
        except urllib.error.HTTPError as error:  # an expired signed URL: resolve again
            if error.code not in (401, 403):
                raise
            with self.hub.request(self.source, headers) as response:
                data, self.url = response.read(), response.geturl()
        self.spans.append((start, data))

    def prefetch(self, start: int, end: int) -> None:
        if self._cached(start, end) is None:
            self._fetch(start, min(end, self.size))

    def _cached(self, start: int, end: int) -> bytes | None:
        for at, data in self.spans:
            if at <= start and end <= at + len(data):
                return data[start - at : end - at]
        return None

    def readinto(self, buffer) -> int:  # noqa: ANN001
        end = min(self.position + len(buffer), self.size)
        data = self._cached(self.position, end)
        if data is None:
            self._fetch(self.position, min(max(end, self.position + self.block), self.size))
            data = self._cached(self.position, end) or b""
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


class _Parquet:
    """A parquet file's footer and row groups, read lazily (one request per row group when
    remote)."""

    def __init__(self, files: _Local | Hub, path: str) -> None:
        import pyarrow.parquet as pq

        self.raw = files.open(path)
        self.file = pq.ParquetFile(self.raw)
        self.meta = self.file.metadata
        self.names = self.file.schema_arrow.names

    def ranges(self, column: str) -> list[tuple[int, int, int]] | None:
        """Per row group `(min, max, rows)` of an integer column, None without statistics."""

        index = self.file.schema_arrow.get_field_index(column)
        leaf = [k for k in range(self.meta.num_columns) if self.meta.schema.column(k).path == column]
        if index < 0 or not leaf:
            return None
        out = []
        for g in range(self.meta.num_row_groups):
            stats = self.meta.row_group(g).column(leaf[0]).statistics
            if stats is None or not stats.has_min_max:
                return None
            out.append((int(stats.min), int(stats.max), self.meta.row_group(g).num_rows))
        return out

    def read(self, groups: list[int], columns: list[str]):  # noqa: ANN201
        wanted = [c for c in columns if c in self.names]
        if isinstance(self.raw, _RangeFile):
            for g in groups:
                rg = self.meta.row_group(g)
                spans = []
                for k in range(rg.num_columns):
                    c = rg.column(k)
                    if c.path_in_schema.split(".")[0] not in wanted and not any(
                        c.path_in_schema == w or c.path_in_schema.startswith(w + ".") for w in wanted
                    ):
                        continue
                    start = c.dictionary_page_offset or c.data_page_offset
                    if c.dictionary_page_offset is not None and c.dictionary_page_offset > 0:
                        start = min(c.dictionary_page_offset, c.data_page_offset)
                    spans.append((start, start + c.total_compressed_size))
                # One request per run of wanted column chunks (gaps under `gap` read through)
                runs: list[list[int]] = []
                for start, end in sorted(spans):
                    if runs and start - runs[-1][1] < _RangeFile.gap:
                        runs[-1][1] = max(runs[-1][1], end)
                    else:
                        runs.append([start, end])
                for start, end in runs:
                    self.raw.prefetch(start, end)
        # One thread: the remote file is a Python object (pyarrow's pool would call into it)
        return self.file.read_row_groups(groups, columns=wanted, use_threads=False)


class _Episodes(Mapping):
    """`meta/episodes` rows by episode index, as dicts of the columns a replay reads (the
    `r4r/` ones and LeRobot's index columns), read one row group at a time (a dict of every
    row took 93 GB for 1.47M episodes; a remote dataset is read by range requests)."""

    def __init__(self, files: _Local | Hub, paths: list[str]) -> None:
        self.files, self.paths = files, paths
        self.parquets: dict[str, _Parquet] = {}
        self.where: list[tuple[int, int, str, int]] = []  # (first, last, path, row group)
        self.cache: OrderedDict = OrderedDict()
        self._indices: list[int] | None = None
        for path in paths:
            parquet = self.parquet(path)
            ranges = parquet.ranges("episode_index")
            if ranges is None:  # no statistics: read the index column
                for g in range(parquet.meta.num_row_groups):
                    column = parquet.read([g], ["episode_index"])["episode_index"].to_pylist()
                    if column:
                        self.where.append((min(column), max(column), path, g))
            else:
                self.where += [(a, b, path, g) for g, (a, b, n) in enumerate(ranges) if n]
        self.where.sort()

    def parquet(self, path: str) -> _Parquet:
        if path not in self.parquets:
            self.parquets[path] = _Parquet(self.files, path)
        return self.parquets[path]

    def _group(self, path: str, g: int) -> dict[int, dict]:
        key = (path, g)
        if key not in self.cache:
            parquet = self.parquet(path)
            wanted = [
                n
                for n in parquet.names
                if n in EPISODE_COLUMNS or (n.startswith("r4r/") and not AUDIT_COLUMNS.match(n))
            ]
            rows = parquet.read([g], wanted).to_pylist()
            self.cache[key] = {int(r["episode_index"]): r for r in rows}
            while len(self.cache) > 4:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def __getitem__(self, index: int) -> dict:
        for first, last, path, g in self.where:
            if first <= index <= last:
                rows = self._group(path, g)
                if index in rows:
                    return rows[index]
        raise KeyError(index)

    def indices(self) -> list[int]:
        if self._indices is None:
            out: list[int] = []
            for first, last, path, g in self.where:
                n = self.parquet(path).meta.row_group(g).num_rows
                if last - first + 1 == n:
                    out += range(first, last + 1)
                else:
                    out += sorted(self._group(path, g))
            self._indices = out
        return self._indices

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices())

    def __len__(self) -> int:
        return len(self.indices())


def _flat(column) -> np.ndarray:  # noqa: ANN001
    import pyarrow as pa

    column = column.combine_chunks() if hasattr(column, "combine_chunks") else column
    rows = len(column)
    while pa.types.is_fixed_size_list(column.type) or pa.types.is_list(column.type):
        column = column.flatten()
    return np.asarray(column.to_numpy(zero_copy_only=False), np.float64).reshape(rows, -1)


def _source(source: str | Path, subpath: str | None, revision: str | None, token: str | None) -> _Local | Hub:
    """A local dataset root; `hf://datasets/<org>/<name>[@rev]/<subpath>`; a Hub URL; or a
    repo id `<org>/<name>` with `subpath`."""

    text = str(source)
    if not text.startswith(("hf://", "http://", "https://")) and Path(text).exists():
        return _Local(Path(text))
    match = re.match(
        r"^(?:hf://datasets/|https?://[^/]+/datasets/)?([^/@]+/[^/@]+)(?:@([^/]+))?"
        r"(?:/(?:tree|resolve)/([^/]+))?(?:/(.*))?$",
        text,
    )
    if not match:
        raise FileNotFoundError(f"{source}: not a local dataset root or a Hub dataset")
    repo, at, tree, rest = match.groups()
    rev = revision or at or tree
    path = "/".join(p.strip("/") for p in (rest or "", subpath or "") if p and p.strip("/"))
    return Hub(repo, path, rev, token)


# --------------------------------------------------------------------------------------------
# The API


class Replay:
    """A dataset's forward kinematics, from the dataset alone.

    `Replay(root)` a local LeRobot v3 root; `Replay("org/name", "datasets/x")`,
    `Replay("hf://datasets/org/name/datasets/x")` or a Hub URL read it from the Hugging Face Hub
    (range requests: only the metadata and the episode's rows are fetched; `revision` pins a
    commit, `token` defaults to `HF_TOKEN` or the stored one).
    """

    def __init__(
        self,
        root: str | Path,
        subpath: str | None = None,
        *,
        revision: str | None = None,
        token: str | None = None,
    ) -> None:
        self.files = _source(root, subpath, revision, token)
        self.root = self.files.root if isinstance(self.files, _Local) else str(self.files)
        self.info = json.loads(self.files.text("meta/info.json"))
        self.robot = json.loads(self.files.text("meta/robot.json"))
        if not str(self.robot.get("format", "")).startswith("r4r/"):
            raise ValueError(f"{self.root}: meta/robot.json format {self.robot.get('format')!r}")
        self.urdfs: dict[str, list[Joint]] = {}
        self.episodes = _Episodes(self.files, self.files.list("meta/episodes", ".parquet"))
        self._data: dict[str, _Parquet] = {}

    # ---- what the dataset has

    @property
    def fps(self) -> float:
        return float(self.info["fps"])

    def _descriptions(self) -> list[dict]:
        return [self.robot, *(description(self.robot, g) for g in self.robot.get("groups") or {})]

    @property
    def groups(self) -> list[str]:
        """The robots of a dataset mixing robots (`r4r/group` names one per episode)."""

        return list(self.robot.get("groups") or {})

    @property
    def cameras(self) -> dict[str, dict]:
        """Camera name → `{video, lens, mount}` (every group's)."""

        return {k: v for d in self._descriptions() for k, v in (d.get("cameras") or {}).items()}

    @property
    def effectors(self) -> dict[str, dict]:
        """End effector name → its description (`type`, `link`, `pads`, `fingertips`, ...)."""

        return {k: v for d in self._descriptions() for k, v in (d.get("effectors") or {}).items()}

    @property
    def bases(self) -> list[dict]:
        return list(self.robot.get("bases") or [])

    @property
    def frames(self) -> dict[str, list[str]]:
        """Frame group → its bases (one group, `world`, unless the bases say otherwise):
        bodies of different groups are in unrelated frames (spec 'Frame groups')."""

        out: dict[str, list[str]] = {}
        for d in self._descriptions():
            for group, names in frame_groups(d).items():
                out.setdefault(group, [])
                out[group] += [n for n in names if n not in out[group]]
        return out

    def frame_of(self, index: int, name: str) -> str:
        """The frame group of a URDF link, a camera or an end effector in one episode."""

        robot, urdf = self.description(index)
        if name in (robot.get("cameras") or {}):
            link = self.episodes[index].get(f"r4r/camera/{name}/link") or WORLD
        elif name in (robot.get("effectors") or {}):
            link = robot["effectors"][name]["link"]
        elif name in self.frames:
            return name
        else:
            link = name
        return link_frame(robot, urdf, link)

    @property
    def joints(self) -> list[str]:
        """The URDF joints the joint map drives (top-level robot), in `r4r/joint_offsets`
        order."""

        return [j["joint"] for j in self.robot["joints"]]

    def urdf(self, group: str | None = None) -> list[Joint]:
        """A robot's parsed URDF (the top level, or a group's)."""

        path = description(self.robot, group)["urdf"]
        if path not in self.urdfs:
            self.urdfs[path] = parse_urdf(self.files.text(f"meta/{path}"))
        return self.urdfs[path]

    @property
    def links(self) -> list[str]:
        """Every URDF link of the top-level robot, parents first."""

        return urdf_links(self.urdf())

    def description(self, index: int) -> tuple[dict, list[Joint]]:
        """The episode's robot (`description`) and its parsed URDF."""

        group = self.episodes[index].get("r4r/group")
        return description(self.robot, group), self.urdf(group)

    # ---- reading

    def row(self, index: int) -> dict:
        """The episode's whole `meta/episodes` row but LeRobot's `stats/*` (`episodes[index]`
        holds the replay's columns only): quality, QA verdicts, `r4r/record`, integrity."""

        for first, last, path, g in self.episodes.where:
            if first <= index <= last:
                parquet = self.episodes.parquet(path)
                names = [n for n in parquet.names if not n.startswith("stats/")]
                for r in parquet.read([g], names).to_pylist():
                    if int(r["episode_index"]) == index:
                        return r
        raise KeyError(index)

    def _data_file(self, path: str) -> _Parquet:
        if path not in self._data:
            self._data[path] = _Parquet(self.files, path)
        return self._data[path]

    def columns(self, index: int, names: list[str]) -> dict[str, np.ndarray]:
        """The episode's stored per-frame features `[T, n]` (float64; NaN for nulls)."""

        row = self.episodes[index]
        path = self.info["data_path"].format(
            chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
        )
        parquet = self._data_file(path)
        missing = [n for n in names if n not in parquet.names]
        if missing:
            raise KeyError(f"{path}: no feature {missing}")
        ranges = parquet.ranges("episode_index")
        if ranges is None:
            groups = list(range(parquet.meta.num_row_groups))
        else:
            groups = [g for g, (a, b, _) in enumerate(ranges) if a <= index <= b]
        table = parquet.read(groups, ["episode_index", *names])
        table = table.filter(np.asarray(table["episode_index"]) == index)
        return {name: _flat(table[name]) for name in names}

    def stored(self, index: int, names: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """The episode's published values as stored: `names`, or every r4r per-frame feature
        (`observation.camera.*`, `observation.ee.*`, `observation.base*`, `r4r/*`). Shapes as
        the features' (`[T, 7]` poses, `[T]` scalars, `[T, F, 3]` fingertips)."""

        if names is None:
            names = [n for n in self.info["features"] if R4R_FEATURES.match(n)]
        raw = self.columns(index, list(names))
        return {n: self._shaped(n, v) for n, v in raw.items()}

    def _shaped(self, name: str, value: np.ndarray) -> np.ndarray:
        shape = (self.info["features"].get(name) or {}).get("shape")
        if not shape:
            return value
        if list(shape) == [1]:
            return value[:, 0]
        return value.reshape(len(value), *shape)

    def _inputs(self, index: int) -> tuple[dict, list[Joint], dict, dict[str, np.ndarray]]:
        robot, urdf = self.description(index)
        row = self.episodes[index]
        return robot, urdf, row, self.columns(index, inputs(robot))

    # ---- kinematics

    def joint_positions(self, index: int) -> dict[str, np.ndarray]:
        """URDF joint values `[T]` per joint: the joint map, lag, offsets and mimic joints
        applied (the old `observation.state_aligned`)."""

        robot, urdf, row, columns = self._inputs(index)
        return joint_positions(robot, row, columns, urdf)

    def link_poses(
        self, index: int, links: Sequence[str] | None = None, *, matrix: bool = False
    ) -> dict[str, np.ndarray]:
        """Link → its pose per frame in the episode frame, `[T, 7]` (`x y z qx qy qz qw`) or
        `[T, 4, 4]` with `matrix`; every link when `links` is None."""

        poses = self._poses(index)
        chosen = list(poses) if links is None else list(links)
        unknown = [k for k in chosen if k not in poses]
        if unknown:
            raise KeyError(f"no link {unknown} (see `links`)")
        return {k: poses[k] if matrix else pose_vector(poses[k]) for k in chosen}

    def link_pose(self, index: int, link: str, *, matrix: bool = False) -> np.ndarray:
        return self.link_poses(index, [link], matrix=matrix)[link]

    def point(self, index: int, link: str, offset: Sequence[float] | np.ndarray = (0, 0, 0)) -> np.ndarray:
        """A point rigid on `link` (`offset` in the link frame, m) per frame in the episode
        frame: `[T, 3]`, or `[T, N, 3]` for `offset [N, 3]` (a custom tracked point)."""

        at = self.link_pose(index, link, matrix=True)
        offset = np.asarray(offset, np.float64)
        if offset.ndim == 1:
            return at[:, :3, :3] @ offset + at[:, :3, 3]
        return np.einsum("tij,nj->tni", at[:, :3, :3], offset) + at[:, None, :3, 3]

    @functools.lru_cache(maxsize=2)  # noqa: B019  # one replay object per dataset
    def _poses(self, index: int) -> dict[str, np.ndarray]:
        robot, urdf, row, columns = self._inputs(index)
        count = int(row["length"])
        q = joint_positions(robot, row, columns, urdf)
        return link_poses(urdf, q, floating_bases(robot, columns, count), joint_origins(row), count)

    def replayed(self, index: int) -> dict[str, np.ndarray]:
        """Every value forward kinematics gives: camera and end-effector poses, gripper,
        aperture, fingertips."""

        robot, urdf, row, columns = self._inputs(index)
        return episode_values(robot, row, columns, urdf)

    def episode(self, index: int) -> dict[str, np.ndarray]:
        """All of the episode's r4r per-frame features: the replayed ones (`replayed`) and the
        stored ones forward kinematics does not give (intrinsics, distortion, base poses,
        actuation, r4r-derived joint features)."""

        values = self.replayed(index)
        rest = [n for n in self.info["features"] if R4R_FEATURES.match(n) and n not in values]
        return self.stored(index, rest) | values

    def camera(self, index: int, cam: str) -> dict:
        """A camera in one episode: `pose [T, 7]` and `matrix [T, 4, 4]` (camera → episode
        frame, OpenCV axes), `intrinsics [T, 4]` (`fx fy cx cy`, pixels of the video),
        `distortion [T, 4]`, `lens`, `width`, `height`, `video`, `link`, `link_from_camera`
        (NaN throughout: not calibrated in this episode)."""

        robot, urdf, row, columns = self._inputs(index)
        cameras = robot.get("cameras") or {}
        if cam not in cameras:
            raise KeyError(f"no camera {cam!r}: {list(cameras)}")
        count = int(row["length"])
        matrix = camera_matrix(row, cam, self._poses(index), count)
        key = f"observation.camera.{cam}"
        stored = self.columns(index, [f"{key}.intrinsics", f"{key}.distortion"])
        video = cameras[cam].get("video", f"observation.images.{cam}")
        feature = self.info["features"].get(video) or {}
        size = dict(zip(feature.get("names") or [], feature.get("shape") or []))
        return {
            "pose": pose_vector(matrix),
            "matrix": matrix,
            "intrinsics": stored[f"{key}.intrinsics"],
            "distortion": stored[f"{key}.distortion"],
            "lens": cameras[cam].get("lens", "pinhole"),
            "width": size.get("width"),
            "height": size.get("height"),
            "video": video,
            "link": row.get(f"r4r/camera/{cam}/link"),
            "link_from_camera": row.get(f"r4r/camera/{cam}/link_from_camera"),
        }

    def project(
        self,
        index: int,
        cam: str,
        points: np.ndarray,
        *,
        frame: str | None = None,
        depth: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Pixels `[T, N, 2]` of points in the episode frame (`[N, 3]` fixed, or `[T, N, 3]` /
        `[T, 3]` per frame, e.g. from `point`) in camera `cam`'s video, through its lens
        (pinhole radial or fisheye). NaN behind the camera or where it is not calibrated.
        With `depth`, also the camera-frame z `[T, N]`.

        `frame`: what the points are attached to (a URDF link, an end effector, a camera or a
        frame group id). Required when the dataset has several frame groups (spec 'Frame
        groups'): points of another group than the camera's are NaN, never drawn."""

        groups = self.frames
        if frame is None and len(groups) > 1:
            raise ValueError(
                f"several frame groups {sorted(groups)}: say which the points belong to (frame=)"
            )
        foreign = frame is not None and self.frame_of(index, frame) != self.frame_of(index, cam)
        c = self.camera(index, cam)
        count = len(c["matrix"])
        p = np.asarray(points, np.float64)
        if p.ndim == 2 and p.shape[0] == count and p.shape[1] == 3 and count != 3:
            p = p[:, None]  # [T, 3]: one point per frame
        if p.ndim == 2:
            p = np.broadcast_to(p, (count, *p.shape))
        inverse = np.linalg.inv(np.nan_to_num(c["matrix"]))
        inverse[~np.isfinite(c["matrix"]).all((1, 2))] = np.nan
        local = np.einsum("tij,tnj->tni", inverse[:, :3, :3], p) + inverse[:, None, :3, 3]
        uv = project_points(local, c["intrinsics"], c["distortion"][:, None], c["lens"])
        if foreign:  # unrelated frames: no pixel
            uv[:], local[..., 2] = np.nan, np.nan
        return (uv, local[..., 2]) if depth else uv

    # ---- checking

    def compare(self, index: int) -> dict[str, dict[str, float]]:
        """Per replayed feature: the largest difference to the stored value (`m`, `rad`),
        its ratio to the spec tolerance (`excess`, ≤ 1: exact) and the frames the replay fills
        where the dataset stores NaN under an earlier rule of the spec (`filled`)."""

        robot, urdf, row, columns = self._inputs(index)
        values = episode_values(robot, row, columns, urdf)
        stored = self.columns(index, list(values))
        refinable = refinable_frames(robot, columns, int(row["length"]), list(values))
        return compare(values, stored, refinable)

    def check(self, index: int) -> dict[str, tuple[float, float]]:
        """Per replayed feature, the largest difference (m or unit) and rotation (rad)."""

        return {k: (v["m"], v["rad"]) for k, v in self.compare(index).items()}


# --------------------------------------------------------------------------------------------
# Command line


def _here() -> str | None:
    """The dataset this file ships in (`<root>/meta/robot/replay.py`), if any."""

    root = Path(__file__).resolve().parents[2]
    return str(root) if (root / "meta" / "robot.json").exists() else None


def _skip(row: dict) -> bool:
    return row.get("r4r/route") in ("failed", "not_produced")  # NaN throughout


def _sample(replay: Replay, count: int) -> list[int]:
    indices = replay.episodes.indices()
    if count >= len(indices):
        return indices
    picks = np.linspace(0, len(indices) - 1, count).round().astype(int)
    return sorted({indices[k] for k in picks})


def command_check(replay: Replay, episodes: list[int], quiet: bool = False) -> dict:
    worst: dict[str, dict[str, float]] = {}
    checked = skipped = 0
    for index in episodes:
        if _skip(replay.episodes[index]):
            skipped += 1
            continue
        checked += 1
        for name, v in replay.compare(index).items():
            w = worst.setdefault(name, {"m": 0.0, "rad": 0.0, "excess": 0.0, "filled": 0})
            for k in ("m", "rad", "excess"):
                w[k] = max(w[k], v[k])
            w["filled"] += v["filled"]
    excess = max((w["excess"] for w in worst.values()), default=0.0)
    if not quiet:
        for name, w in sorted(worst.items()):
            note = f", {w['filled']} legacy-NaN frames filled" if w["filled"] else ""
            print(f"{name}: {w['m']:.3g} (m or unit), {w['rad']:.3g} rad, {w['excess']:.2f} of tolerance{note}")
        total = max((max(w["m"], w["rad"]) for w in worst.values()), default=0.0)
        verdict = "exact" if excess <= 1 else "NOT within the spec tolerance"
        print(f"{checked} episodes ({skipped} failed skipped), max error {total:.3g} ({verdict})")
    return {"episodes": checked, "skipped": skipped, "excess": excess, "features": worst}


def command_dump(replay: Replay, index: int, out: str, links: list[str] | None) -> None:
    values = {k: np.asarray(v) for k, v in replay.episode(index).items()}
    for joint, q in replay.joint_positions(index).items():
        values[f"joint/{joint}"] = q
    for link, pose in replay.link_poses(index, links or None).items():
        values[f"link/{link}"] = pose
    if out.endswith(".json"):
        Path(out).write_text(
            json.dumps({k: np.where(np.isfinite(v), v, None).tolist() for k, v in values.items()})
        )
    else:
        np.savez_compressed(out, **values)
    print(f"episode {index}: {len(values)} arrays -> {out}")


def command_links(replay: Replay, group: str | None) -> None:
    urdf = replay.urdf(group)
    robot = description(replay.robot, group)
    several = len(frame_groups(robot)) > 1
    floating = {b["link"]: b["feature"] for b in replay.bases if b.get("link")}
    mounted: dict[str, list[str]] = {}
    for cam in replay.cameras:
        mounted.setdefault(f"camera {cam}", [])
    for arm, e in replay.effectors.items():
        mounted.setdefault(e["link"], []).append(f"effector {arm}")
    for joint in urdf:
        extra = f"  <- {floating[joint.child]}" if joint.child in floating else ""
        tags = ", ".join(mounted.get(joint.child, []))
        if several:
            extra += f"  frame {link_frame(robot, urdf, joint.child)}"
        print(f"{joint.child}  ({joint.kind} {joint.name} from {joint.parent}){extra}{'  [' + tags + ']' if tags else ''}")


def main(argv: list[str]) -> int:
    import argparse

    commands = ("check", "dump", "links", "info")
    if argv and argv[0] not in commands and argv[0] not in ("-h", "--help"):
        argv = ["check", *argv]  # the r4r/1 form: replay.py ROOT [--episodes ...]
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in commands:
        p = sub.add_parser(name)
        p.add_argument("root", nargs="?" if name != "dump" else None, default=_here())
        if name == "dump":
            p.add_argument("index", type=int)
            p.add_argument("--out", default=None)
            p.add_argument("--links", nargs="*", default=None)
        if name == "check":
            p.add_argument("--episodes", type=int, nargs="*", default=None)
            p.add_argument("--sample", type=int, default=None, help="evenly spread episodes")
            p.add_argument("--json", action="store_true")
        if name == "links":
            p.add_argument("--group", default=None)
        p.add_argument("--subpath", default=None)
        p.add_argument("--revision", default=None)
    args = parser.parse_args(argv)
    if args.root is None:
        parser.error("give a dataset root (a folder, or a Hub repo id with --subpath)")
    replay = Replay(args.root, args.subpath, revision=args.revision)
    if args.command == "check":
        if args.episodes:
            chosen = args.episodes
        elif args.sample:
            chosen = _sample(replay, args.sample)
        else:
            chosen = replay.episodes.indices() if isinstance(replay.files, _Local) else _sample(replay, 3)
        result = command_check(replay, chosen, quiet=args.json)
        if args.json:
            print(json.dumps(result))
        return 0 if result["excess"] <= 1 else 1
    if args.command == "dump":
        command_dump(replay, args.index, args.out or f"episode_{args.index:06d}.npz", args.links)
    elif args.command == "links":
        command_links(replay, args.group)
    else:
        print(json.dumps({"format": replay.robot.get("format"), "embodiment": replay.robot.get("embodiment"),
                          "episodes": len(replay.episodes), "fps": replay.fps, "groups": replay.groups,
                          "joints": replay.joints, "bases": replay.bases, "frames": replay.frames, "cameras": replay.cameras,
                          "effectors": list(replay.effectors), "links": len(replay.links)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
