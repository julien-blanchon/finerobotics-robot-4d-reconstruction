"""Replay r4r's forward kinematics from a published dataset alone (docs/output-spec.md, format
`r4r/1`): `observation.state`, the floating-base features, `meta/episodes`, `meta/robot.json` and
the URDF give back every camera, end-effector, fingertip, gripper and aperture value.

Standalone on purpose (numpy and pyarrow only, no r4r import): the dataset ships a copy as
`meta/robot/replay.py`. `r4r merge` computes the published values with these same functions.

    python replay.py DATASET_ROOT [--episodes 0 1 2]     # prints the max error per feature
"""

from __future__ import annotations

import functools
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

POSE = ("x", "y", "z", "qx", "qy", "qz", "qw")
WORLD = "world"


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


def base_matrix(base: dict, vector: np.ndarray) -> np.ndarray:
    """A floating base's poses `[T, 4, 4]` from its column `[T, 7]`. The robot's base (`name`
    "base") NaN in every frame is a mobile base whose motion is unknown: every pose is then in
    the base frame at each frame (spec 'Episode frame'), so it is the identity. A device's NaN
    stays NaN (its tracking lost)."""

    if base.get("name") == "base" and len(vector) and np.isnan(vector).all():
        return np.broadcast_to(np.eye(4), (len(vector), 4, 4)).copy()
    return pose_matrix(vector)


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


def _rotations(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """`[T, 4, 4]` rotations about the unit `axis` by `angle [T]` (Rodrigues)."""

    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    out = np.zeros((len(angle), 4, 4))
    out[:, :3, :3] = np.eye(3) + s * k + (1 - c) * (k @ k)
    out[:, 3, 3] = 1.0
    return out


@dataclass(frozen=True, slots=True)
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
    for a, b in zip(knots, [*knots[1:], None], strict=True):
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


def joint_positions(
    robot: dict, episode: dict, columns: dict[str, np.ndarray], urdf: list[Joint]
) -> dict[str, np.ndarray]:
    """URDF joint values `[T]` per joint (spec 'Kinematics', steps 1-5): rows, map, lag,
    offsets, mimic. `columns`: the episode's features (`[T, n]`), `episode`: its row of
    `meta/episodes`."""

    count = int(episode["length"])
    rows = np.clip(np.arange(count) + int(episode["r4r/state_shift"]), 0, count - 1)
    lag = robot["lag"]
    q: dict[str, np.ndarray] = {}
    for k, j in enumerate(robot["joints"]):
        if j.get("feature") is None:
            value = np.zeros(count)
        else:

            def mapped(feature: str, index: int) -> np.ndarray:
                raw = np.asarray(columns[feature], np.float64).reshape(count, -1)[:, index]
                if j.get("period"):
                    raw = resampled(raw, j["period"])
                value = j["sign"] * raw[rows]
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
                xs, qs = zip(*j["knots"], strict=True)
                value = np.interp(value, xs, qs)
            if j.get("play"):
                value = _backlash(value, j["play"])
            if j.get("clip") is not None:
                value = np.clip(value, *j["clip"])
        extra = next(
            (
                v
                for e, v in lag.get("joint_time_offsets", {}).items()
                if re.fullmatch(e, j["joint"])
            ),
            0.0,
        )
        shift = float(episode["r4r/time_offset"]) + float(extra)
        if shift:
            value = _shifted(value, shift)
        # A full solve's own time offset, interpolated on top (offsets commute with it)
        solve = float(episode.get("r4r/time_offset_solve") or 0.0)
        if solve:
            value = _shifted(value, solve)
        q[j["joint"]] = value + float(episode["r4r/joint_offsets"][k])
    for joint in urdf:
        if joint.mimic is not None:
            source, multiplier, offset = joint.mimic
            q[joint.name] = offset + multiplier * q.get(source, np.zeros(count))
    return q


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


def _opening(effector: dict, poses: dict[str, np.ndarray], link: str) -> np.ndarray:
    """A parallel gripper's opening `max((p_a - p_b) . y - closed, 0)` (m) from link poses."""

    def point(p: dict) -> np.ndarray:
        at = poses[p["link"]]
        return (at[:, :3, :3] @ np.asarray(p["offset"], np.float64)) + at[:, :3, 3]

    y = (poses[link] @ pose_matrix(np.asarray(effector["link_from_ee"], np.float64)))[:, :3, 1]
    a, b = (point(p) for p in effector["pads"])
    return np.maximum(((a - b) * y).sum(-1) - effector["closed"], 0.0)


def episode_values(
    robot: dict, episode: dict, columns: dict[str, np.ndarray], urdf: list[Joint]
) -> dict[str, np.ndarray]:
    """Every r4r value of one episode that forward kinematics gives (spec 'Kinematics')."""

    count = int(episode["length"])
    q = joint_positions(robot, episode, columns, urdf)
    bases = {
        b["link"]: base_matrix(b, np.asarray(columns[b["feature"]], np.float64).reshape(count, 7))
        for b in robot["bases"]
        if b.get("link")
    }
    origins = {
        key.split("/")[2]: pose_matrix(np.asarray(value, np.float64))
        for key, value in episode.items()
        if key.startswith("r4r/joint/") and key.endswith("/origin") and value is not None
    }
    poses = link_poses(urdf, q, bases, origins, count)
    # Frames where a floating base (a handheld device) has no pose: its jaws' opening is taken
    # with the base at the origin (the opening is the same in any device pose)
    lost = any(not np.isfinite(m).all() for m in bases.values())

    @functools.cache
    def rigid() -> dict[str, np.ndarray]:
        held = {
            k: np.where(np.isfinite(m).all((1, 2))[:, None, None], m, np.eye(4))
            for k, m in bases.items()
        }
        return link_poses(urdf, q, held, origins, count)

    out: dict[str, np.ndarray] = {}
    for cam in robot["cameras"]:
        link = episode[f"r4r/camera/{cam}/link"]
        mount = pose_matrix(np.asarray(episode[f"r4r/camera/{cam}/link_from_camera"], np.float64))
        turns = episode.get(f"r4r/camera/{cam}/link_turns")
        if link == WORLD:
            at = np.broadcast_to(mount, (count, 4, 4))
        elif turns is not None and len(turns):  # a mount turned within the episode
            at = poses[link] @ turn_matrices(turns, count) @ mount
        else:
            at = poses[link] @ mount
        out[f"observation.camera.{cam}.pose"] = pose_vector(at)
    for arm, e in robot["effectors"].items():
        link = poses[e["link"]]
        mount = pose_matrix(np.asarray(episode[f"r4r/ee/{arm}/link_from_ee"], np.float64))
        pose = link @ mount
        # A per-episode correction of the end effector's position in the episode frame
        shift = episode.get(f"r4r/ee/{arm}/shift")
        if shift is not None:
            pose[:, :3, 3] += np.asarray(shift, np.float64)
        out[f"observation.ee.{arm}.pose"] = pose_vector(pose)

        def point(p: dict) -> np.ndarray:
            at = poses[p["link"]]
            return (at[:, :3, :3] @ np.asarray(p["offset"], np.float64)) + at[:, :3, 3]

        width = None
        if e["type"] == "parallel" and len(e["pads"]) == 2:
            width = _opening(e, poses, e["link"])
            if np.isnan(width).any() and lost:  # a device's tracking lost: the same opening
                width = np.where(np.isnan(width), _opening(e, rigid(), e["link"]), width)
            out[f"observation.ee.{arm}.gripper"] = width
        tips = {n: point(p) for n, p in e["fingertips"].items()}
        if e.get("aperture") == "gripper":
            out[f"observation.ee.{arm}.aperture"] = width  # type: ignore[assignment]
        elif e.get("aperture") == "thumb-index":
            out[f"observation.ee.{arm}.aperture"] = np.linalg.norm(
                tips["thumb"] - tips["index"], axis=-1
            )
        if tips:
            out[f"observation.ee.{arm}.fingertips"] = np.stack(list(tips.values()), 1)
    return out


def errors(
    computed: dict[str, np.ndarray], stored: dict[str, np.ndarray]
) -> dict[str, tuple[float, float]]:
    """Per feature, the largest difference (m or the value's unit) and rotation (rad, poses);
    a NaN in one but not the other counts as infinite."""

    out = {}
    for name, value in computed.items():
        other = np.asarray(stored[name], np.float64).reshape(value.shape)
        mismatch = np.isnan(value) != np.isnan(other)
        if mismatch.any():
            out[name] = (math.inf, math.inf)
            continue
        if name.endswith(".pose"):
            finite = np.isfinite(value).all(-1)
            a, b = value[finite], other[finite]
            dot = np.abs((a[:, 3:] * b[:, 3:]).sum(-1) / np.linalg.norm(b[:, 3:], axis=-1))
            angle = 2 * np.arccos(np.clip(dot, -1, 1))
            position = np.linalg.norm(a[:, :3] - b[:, :3], axis=-1)
            out[name] = (float(position.max(initial=0)), float(angle.max(initial=0)))
        else:
            diff = np.abs(value - other)
            out[name] = (float(np.nanmax(diff, initial=0)), 0.0)
    return out


def description(robot: dict, group: str | None) -> dict:
    """The robot of a priors group (`robot.json` `groups`: a dataset mixing robots, each with
    its own URDF, chosen per episode by `r4r/group`); the top level when `group` is null."""

    return robot if not group else robot | robot["groups"][group]


def inputs(robot: dict) -> list[str]:
    """The features a replay reads: the joint map's and the floating bases'."""

    features = {j["feature"] for j in robot["joints"] if j.get("feature")}
    features |= {j["squeeze"]["feature"] for j in robot["joints"] if j.get("squeeze")}
    return sorted(features | {b["feature"] for b in robot["bases"]})


# The `meta/episodes` columns a replay reads besides the `r4r/` ones (LeRobot's per-feature
# `stats/` and video columns are most of the bytes, and are not read)
EPISODE_COLUMNS = ("episode_index", "length", "data/chunk_index", "data/file_index")


class _Episodes(Mapping):
    """`meta/episodes` rows by episode index, as dicts of the columns a replay reads, made on
    access (a dict of every row of every column took 93 GB for 1.47M episodes)."""

    def __init__(self, paths: list[Path]) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        tables = []
        for path in paths:
            names = pq.read_schema(path).names
            wanted = [n for n in names if n in EPISODE_COLUMNS or n.startswith("r4r/")]
            tables.append(pq.read_table(path, columns=wanted))
        self.table = pa.concat_tables(tables, promote_options="default") if tables else None
        indices = [] if self.table is None else self.table["episode_index"].to_pylist()
        self.rows = {int(e): k for k, e in enumerate(indices)}

    def __getitem__(self, index: int) -> dict:
        return self.table.slice(self.rows[index], 1).to_pylist()[0]  # type: ignore[union-attr]

    def __iter__(self) -> Iterator[int]:
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)


class Replay:
    """A published dataset's replay: `episode(i)` the values, `check(i)` their errors."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        meta = self.root / "meta"
        self.info = json.loads((meta / "info.json").read_text())
        self.robot = json.loads((meta / "robot.json").read_text())
        self.urdfs: dict[str, list[Joint]] = {}
        self.episodes = _Episodes(sorted((meta / "episodes").glob("*/*.parquet")))

    def columns(self, index: int, names: list[str]) -> dict[str, np.ndarray]:
        import pyarrow as pa
        import pyarrow.parquet as pq

        row = self.episodes[index]
        path = self.root / self.info["data_path"].format(
            chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
        )
        table = pq.read_table(path, columns=["episode_index", *names])
        table = table.filter(np.asarray(table["episode_index"]) == index)
        out = {}
        for name in names:
            column = table[name].combine_chunks()
            while pa.types.is_fixed_size_list(column.type) or pa.types.is_list(column.type):
                column = column.flatten()
            out[name] = np.asarray(column.to_numpy(zero_copy_only=False), np.float64).reshape(
                table.num_rows, -1
            )
        return out

    def description(self, index: int) -> tuple[dict, list[Joint]]:
        """The episode's robot (`description`) and its parsed URDF."""

        robot = description(self.robot, self.episodes[index].get("r4r/group"))
        if robot["urdf"] not in self.urdfs:
            text = (self.root / "meta" / robot["urdf"]).read_text()
            self.urdfs[robot["urdf"]] = parse_urdf(text)
        return robot, self.urdfs[robot["urdf"]]

    def joint_positions(self, index: int) -> dict[str, np.ndarray]:
        robot, urdf = self.description(index)
        columns = self.columns(index, inputs(robot))
        return joint_positions(robot, self.episodes[index], columns, urdf)

    def episode(self, index: int) -> dict[str, np.ndarray]:
        robot, urdf = self.description(index)
        columns = self.columns(index, inputs(robot))
        return episode_values(robot, self.episodes[index], columns, urdf)

    def check(self, index: int) -> dict[str, tuple[float, float]]:
        values = self.episode(index)
        stored = self.columns(index, list(values))
        return errors(values, stored)


def main(argv: list[str]) -> None:
    root = Path(argv[0])
    replay = Replay(root)
    chosen = (
        [int(a) for a in argv[argv.index("--episodes") + 1 :]]
        if "--episodes" in argv
        else sorted(replay.episodes)
    )
    worst: dict[str, list[float]] = {}
    for index in chosen:
        if replay.episodes[index].get("r4r/route") in ("failed", "not_produced"):
            continue  # NaN throughout: nothing to replay
        for name, (d, r) in replay.check(index).items():
            w = worst.setdefault(name, [0.0, 0.0])
            w[0], w[1] = max(w[0], d), max(w[1], r)
    for name, (d, r) in sorted(worst.items()):
        print(f"{name}: {d:.3g} (m or unit), {r:.3g} rad")
    total = max((max(v) for v in worst.values()), default=0.0)
    print(f"{len(chosen)} episodes, max error {total:.3g}")


if __name__ == "__main__":
    main(sys.argv[1:])
