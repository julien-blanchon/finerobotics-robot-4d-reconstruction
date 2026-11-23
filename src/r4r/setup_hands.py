"""Setup stage `hand_rotation` of `r4r produce`: a static scene camera's rotation per episode from
the hands that hold tracked devices, for datasets whose camera is re-tilted between episodes but
sits at the record's origin.

hy-embodied (handheld UMI grippers, `priors/onboarding/umi.md`): both devices are recorded in a
frame anchored at the top camera (`cam_high`), whose tilt changes from one episode to the next
(workstations interleave in the episode order and the camera is nudged within a station). With
the camera at the origin only its rotation is unknown, and a few directions pin it.

Per episode, `frames` frames spread over it (never the first or last) are segmented by SAM 3 for
`prompt` ("hand": the hand holds the device rigidly; "gripper" finds nothing), through `r4r hands`
on the GPU (`r4r.rago.hands`: one model load per `BATCH` episodes, batched across episodes at
`size` px, decoding overlapped; centroids only). Each hand's point is `X = p + R o` (device pose
from the state, `o` a fixed point in the device frame, fitted once). Instances are matched to hands
by the nearer projection under the start rotation (within `match_px`); when that matches fewer than
`min_seed` pairs, the left hand is taken as the left of two instances in the image. The rotation is
the Kabsch solution on the bearings (focal `focal`, principal point at the image centre), re-
matched `rounds` times. Gate: at least `min_pairs` matched hands and a median residual of the
centroids at most `max_residual_px` (native px). A passing episode gets its camera row (`x, y, z =
0`, `qw, qx, qy, qz`, `fx, fy, cx, cy`): a recorded pose, held by `r4r reconstruct`; a failing one
keeps none (the priors' start-only block leaves the camera NaN). `hands_n.<camera>` and
`hands_res.<camera>` record the attempt, so a later run skips the episode.

`offset` (optional): when the rotation-only gate fails, the camera's position is solved too
(`solve_offset`). In some hy-embodied episodes the record's frame is not anchored at the camera
(the camera sits up to ~0.4 m behind the origin along its axis), so no rotation alone fits the
hands. The fallback fits rotation and position to the same centroids by robust Levenberg-Marquardt
(Huber, several seeds, re-matched), with a prior that keeps the position along the optical axis
(`lateral_m` across it, `depth_m` along it: across-axis shifts trade off against the rotation
with hands at one depth, along-axis shifts change the hands' spread and are seen). Gate: at
least `min_pairs` matched hands, a median residual at most `max_residual_px` and the halves
check: the solve repeated on the odd and on the even frames from the full solution, the p90 gap
between the two halves' projections of the TCPs (`tcp`, per hand, device frame) at most
`max_split_px`. A passing episode's row has the position as `x, y, z`; `hands_mode.<camera>` is 1
for a rotation-only row, 2 for an offset row, and `hands_split.<camera>` the halves gap.

    python -m r4r.setup_hands solve INSTANCES.parquet DATASET OPTIONS.json OUT.parquet [--workers N]
        [--episodes EPISODES.json]       # only these episodes of the instances (a re-solve)
    python -m r4r.setup_hands write ROWS.parquet DATASET CAMERA     # into the episodes table
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from r4r.produce import SetupContext

PAIRS = "hands_n."
RESIDUAL = "hands_res."
MODE = "hands_mode."  # 1: rotation at the origin, 2: rotation and position (`offset`)
SPLIT = "hands_split."  # the offset solve's halves gap (px)
BATCH = 5000  # episodes per model load, segmented and written per round


@dataclass(frozen=True, slots=True)
class Options:
    """The stage's options in `priors/production.json` (`{"stage": "hand_rotation", ...}`)."""

    camera: str
    # Per hand: the state column of its position (x, y, z) and of its quaternion (x, y, z, w)
    hands: dict[str, tuple[int, int]] = field(default_factory=dict)
    point: tuple[float, float, float] = (0.0, 0.0, 0.0)  # `o` in the device frame (m)
    focal: float = 200.0
    # The camera's start orientation (w, x, y, z; optical axes, camera to record frame)
    start: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    feature: str = "observation.state"
    prompt: str = "hand"
    frames: int = 8
    # SAM 3 input side (px, a multiple of 336), images per forward, decoding processes
    size: int = 336
    batch: int = 64
    workers: int = 4
    match_px: float = 60.0
    min_seed: int = 6
    rounds: int = 3
    min_pairs: int = 12
    max_residual_px: float = 14.0
    limit: int = 0  # episodes per run at most (0: all)
    # The camera-position fallback (`solve_offset`), off when empty: `lateral_m`, `depth_m`,
    # `min_pairs`, `max_residual_px`, `max_split_px`, `tcp` ({hand: [x, y, z]} device frame)
    offset: dict = field(default_factory=dict)
    note: str = ""


@dataclass(frozen=True, slots=True)
class Offset:
    """`Options.offset`, parsed."""

    tcp: dict[str, np.ndarray]
    lateral_m: float = 0.03
    depth_m: float = 0.5
    seed_depth_m: float = 0.25  # a second seed this far behind the camera along its axis
    huber_px: float = 6.0
    prior_px: float = 8.0  # the prior's weight: one sigma costs as much as this residual
    min_pairs: int = 12
    max_residual_px: float = 6.0
    max_split_px: float = 10.0
    rounds: int = 4
    iterations: int = 25

    @classmethod
    def of(cls, raw: dict) -> Offset | None:
        if not raw:
            return None
        raw = dict(raw)
        raw.pop("note", None)
        tcp = {k: np.array(v, float) for k, v in raw.pop("tcp").items()}
        return cls(tcp=tcp, **raw)


def options(raw: dict) -> Options:
    raw = dict(raw)
    raw.pop("stage", None)
    raw["hands"] = {k: tuple(v) for k, v in raw.get("hands", {}).items()}
    for k in ("point", "start"):
        if k in raw:
            raw[k] = tuple(raw[k])
    return Options(**raw)


def quat_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a unit quaternion (w, x, y, z)."""

    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_quat(m: np.ndarray) -> list[float]:
    """Unit quaternion (w, x, y, z, w ≥ 0) of a rotation matrix."""

    t = np.trace(m)
    if t > 0:
        s = 2 * np.sqrt(1 + t)
        q = [s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + m[i, i] - m[j, j] - m[k, k])
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = s / 4
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.array(q) / np.linalg.norm(q)
    return (q if q[0] >= 0 else -q).tolist()


def kabsch(bearings: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """The rotation Q (record frame to camera optical axes) with `bearings ≈ Q directions`."""

    h = directions.T @ bearings
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def project(q: np.ndarray, focal: float, centre: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Pixels of record-frame `points` [N, 3] for a camera at the origin with rotation `q`
    (NaN behind the camera)."""

    cam = points @ q.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = cam[:, :2] / cam[:, 2:3] * focal + centre
    uv[cam[:, 2] <= 0.05] = np.nan
    return uv


def project_at(
    q: np.ndarray, position: np.ndarray, focal: float, centre: np.ndarray, points: np.ndarray
) -> np.ndarray:
    """`project` for a camera at `position` (record frame)."""

    return project(q, focal, centre, points - position)


def _bearing(c: np.ndarray, focal: float, centre: np.ndarray) -> np.ndarray:
    b = np.array([(c[0] - centre[0]) / focal, (c[1] - centre[1]) / focal, 1.0])
    return b / np.linalg.norm(b)


def _points(hands: dict[str, tuple[np.ndarray, np.ndarray]], o: Options) -> dict[str, np.ndarray]:
    return {a: p + r @ np.array(o.point) for a, (p, r) in hands.items()}


def _matched(
    q: np.ndarray,
    frames: dict[int, list[dict]],
    devices: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]],
    o: Options,
    centre: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """(bearing, direction) of each hand matched to the nearer instance under rotation `q`,
    within `match_px` and nearer to it than the other hand's projection."""

    out = []
    for frame, found in frames.items():
        if not found or frame not in devices:
            continue
        xs = _points(devices[frame], o)
        uv = {a: project(q, o.focal, centre, x[None])[0] for a, x in xs.items()}
        cs = np.array([i["c"] for i in found], float)
        for a, x in xs.items():
            if not np.isfinite(uv[a]).all():
                continue
            d = np.linalg.norm(cs - uv[a], axis=1)
            k = int(np.argmin(d))
            others = [b for b in xs if b != a and np.isfinite(uv[b]).all()]
            if d[k] > o.match_px or any(np.linalg.norm(cs[k] - uv[b]) < d[k] for b in others):
                continue
            out.append((_bearing(cs[k], o.focal, centre), x / np.linalg.norm(x)))
    return out


def _seed(
    frames: dict[int, list[dict]],
    devices: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]],
    o: Options,
    centre: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    """A start rotation from frames with exactly two instances, the left hand taken as the left
    one in the image (`q` unchanged when too few)."""

    if not {"left", "right"} <= set(o.hands):
        return q
    seed = []
    for frame, found in frames.items():
        if len(found) != 2 or frame not in devices:
            continue
        xs = _points(devices[frame], o)
        left, right = sorted((i["c"] for i in found), key=lambda c: c[0])
        for a, c in (("left", left), ("right", right)):
            seed.append((_bearing(np.array(c), o.focal, centre), xs[a] / np.linalg.norm(xs[a])))
    if len(seed) < o.min_seed:
        return q
    return kabsch(np.array([s[0] for s in seed]), np.array([s[1] for s in seed]))


def solve_episode(
    frames: dict[int, list[dict]],
    devices: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]],
    o: Options,
    centre: np.ndarray,
) -> tuple[np.ndarray | None, int, float]:
    """(rotation Q or None, matched hands, median residual px) of one episode: `frames` maps a
    frame to its instances (`c`: centroid), `devices` a frame to each hand's (position,
    rotation matrix)."""

    q = quat_matrix(np.array(o.start)).T  # record -> optical
    if len(_matched(q, frames, devices, o, centre)) < o.min_seed:
        q = _seed(frames, devices, o, centre, q)
    for _ in range(o.rounds):
        pairs = _matched(q, frames, devices, o, centre)
        if len(pairs) < 3:
            return None, len(pairs), float("nan")
        q = kabsch(np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]))
    pairs = _matched(q, frames, devices, o, centre)
    if len(pairs) < 3:
        return None, len(pairs), float("nan")
    seen = np.array([p[0] for p in pairs])
    drawn = np.array([p[1] for p in pairs]) @ q.T
    to_px = lambda b: b[:, :2] / b[:, 2:3] * o.focal  # noqa: E731
    residual = float(np.median(np.linalg.norm(to_px(seen) - to_px(drawn), axis=1)))
    return q, len(pairs), residual


def _rotvec(w: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3)
    k = w / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * kx + (1 - np.cos(theta)) * kx @ kx


def _offset_pairs(
    q: np.ndarray,
    position: np.ndarray,
    frames: dict[int, list[dict]],
    points: dict[int, dict[str, np.ndarray]],
    o: Options,
    centre: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """(hand points [N, 3], centroids [N, 2]): each hand matched to its nearest instance under
    the pose, within `match_px` and nearer to it than the other hand's projection."""

    xs, cs = [], []
    for frame, found in frames.items():
        if not found or frame not in points:
            continue
        hands = points[frame]
        names = list(hands)
        uv = project_at(q, position, o.focal, centre, np.array([hands[a] for a in names]))
        inst = np.array([i["c"] for i in found], float)
        for k, a in enumerate(names):
            if not np.isfinite(uv[k]).all():
                continue
            d = np.linalg.norm(inst - uv[k], axis=1)
            j = int(np.argmin(d))
            others = [uv[m] for m in range(len(names)) if m != k and np.isfinite(uv[m]).all()]
            if d[j] > o.match_px or any(np.linalg.norm(inst[j] - u) < d[j] for u in others):
                continue
            xs.append(hands[a])
            cs.append(inst[j])
    return np.array(xs, float).reshape(-1, 3), np.array(cs, float).reshape(-1, 2)


def _offset_fit(
    q: np.ndarray,
    position: np.ndarray,
    xs: np.ndarray,
    cs: np.ndarray,
    o: Options,
    f: Offset,
    centre: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Levenberg-Marquardt on (rotation increment, position): Huber-weighted pixel residuals and
    the position prior in the camera's axes (`lateral_m` across, `depth_m` along)."""

    def residuals(p: np.ndarray) -> np.ndarray:
        qq = _rotvec(p[:3]) @ q
        uv = project_at(qq, p[3:], o.focal, centre, xs)
        r = (uv - cs).ravel()
        r = np.where(np.isfinite(r), r, 200.0)
        a = np.abs(r)
        w = np.where(a < f.huber_px, 1.0, np.sqrt(f.huber_px / np.maximum(a, 1e-9)))
        axes = qq @ p[3:]
        prior = np.concatenate([axes[:2] / f.lateral_m, axes[2:] / f.depth_m]) * f.prior_px
        return np.concatenate([r * w, prior])

    p = np.concatenate([np.zeros(3), position])
    r0 = residuals(p)
    cost, damping = float(r0 @ r0), 1e-2
    for _ in range(f.iterations):
        jac = np.zeros((len(r0), 6))
        for k in range(6):
            step = np.zeros(6)
            step[k] = 1e-6
            jac[:, k] = (residuals(p + step) - r0) / 1e-6
        a = jac.T @ jac
        step = -np.linalg.solve(a + damping * np.diag(np.diag(a) + 1e-9), jac.T @ r0)
        r1 = residuals(p + step)
        if float(r1 @ r1) < cost:
            p, r0, cost, damping = p + step, r1, float(r1 @ r1), damping * 0.3
        else:
            damping *= 10
        if np.linalg.norm(step) < 1e-7:
            break
    return _rotvec(p[:3]) @ q, p[3:]


def _offset_refine(
    q: np.ndarray,
    position: np.ndarray,
    frames: dict[int, list[dict]],
    points: dict[int, dict[str, np.ndarray]],
    o: Options,
    f: Offset,
    centre: np.ndarray,
    rounds: int,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """(rotation, position, matched hands, median residual px) after `rounds` of matching and
    fitting from a seed."""

    for _ in range(rounds):
        xs, cs = _offset_pairs(q, position, frames, points, o, centre)
        if len(xs) < 4:
            break
        q, position = _offset_fit(q, position, xs, cs, o, f, centre)
    xs, cs = _offset_pairs(q, position, frames, points, o, centre)
    if len(xs) < 4:
        return q, position, len(xs), float("nan")
    error = np.linalg.norm(project_at(q, position, o.focal, centre, xs) - cs, axis=1)
    return q, position, len(xs), float(np.nanmedian(error))


def solve_offset(
    frames: dict[int, list[dict]],
    devices: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]],
    o: Options,
    centre: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None, int, float, float]:
    """(rotation Q or None, camera position, matched hands, median residual px, halves gap px)
    of one episode with the camera off the record's origin (`Options.offset`)."""

    f = Offset.of(o.offset)
    assert f is not None, "solve_offset needs `offset` options"
    points = {fr: _points(hands, o) for fr, hands in devices.items()}
    start = quat_matrix(np.array(o.start)).T
    behind = -f.seed_depth_m * start[2]  # the optical axis in the record frame, backwards
    seeds = [start, _seed(frames, devices, o, centre, start)]
    best = None
    for q0 in seeds:
        for p0 in (np.zeros(3), behind):
            q, position, n, residual = _offset_refine(
                q0, p0, frames, points, o, f, centre, f.rounds
            )
            if n < 4:
                continue
            if best is None or (n >= best[2] - 1 and residual < best[3]) or n > best[2] + 1:
                best = (q, position, n, residual)
    if best is None:
        return None, None, 0, float("nan"), float("nan")
    q, position, n, residual = best
    # Halves: each half of the frames refitted from the full solution, the TCPs' gap
    order = sorted(frames)
    tcps = np.array(
        [p + r @ f.tcp[a] for fr in order if fr in devices for a, (p, r) in devices[fr].items()]
    )
    drawn = []
    for half in (order[0::2], order[1::2]):
        part = {fr: frames[fr] for fr in half}
        qh, ph, _, _ = _offset_refine(q, position, part, points, o, f, centre, 1)
        drawn.append(project_at(qh, ph, o.focal, centre, tcps))
    gap = np.linalg.norm(drawn[0] - drawn[1], axis=1)
    split = float(np.nanpercentile(gap, 90)) if np.isfinite(gap).any() else float("nan")
    return q, position, n, residual, split


def device_poses(
    root: Path, episode: int, o: Options, frames: list[int]
) -> dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Each hand's recorded position and rotation at `frames`."""

    from r4r.data.lerobot import _root

    rows = _root(root).tables.rows(episode, ["frame_index", o.feature])
    index = {int(f): i for i, f in enumerate(np.asarray(rows["frame_index"]).reshape(-1))}
    state = np.asarray(rows[o.feature], dtype=np.float64)
    out = {}
    for f in frames:
        if f not in index:
            continue
        s = state[index[f]]
        hands = {}
        for arm, (pos, quat) in o.hands.items():
            x, y, z, w = s[quat : quat + 4]
            hands[arm] = (s[pos : pos + 3], quat_matrix(np.array([w, x, y, z])))
        out[f] = hands
    return out


def frame_picks(count: int, frames: int) -> list[int]:
    """`frames` frames spread over 5-95 % of an episode of `count` frames, never its first or
    last."""

    picks = {round(float(x)) for x in np.linspace(0.05 * count, 0.95 * count, frames)}
    return sorted(f for f in picks if 0 < f < count - 1)


def solve(
    root: Path, instances: dict[str, dict[str, list[dict]]], o: Options, size: tuple[int, int]
) -> list[dict]:
    """Per episode of `instances`: the gate's numbers and, when it passes, the camera row."""

    centre = np.array([(size[0] - 1) / 2, (size[1] - 1) / 2])
    rows: list[dict[str, object]] = []
    for episode, by_frame in instances.items():
        frames = {int(f): v for f, v in by_frame.items()}
        try:
            devices = device_poses(root, int(episode), o, sorted(frames))
        except Exception as error:  # one unreadable episode must not stop the others
            rows.append({"episode": int(episode), "error": f"{type(error).__name__}: {error}"})
            continue
        q, n, residual = solve_episode(frames, devices, o, centre)
        ok = q is not None and n >= o.min_pairs and residual <= o.max_residual_px
        row: dict[str, object] = {
            "episode": int(episode), "pairs": n, "residual": round(residual, 2), "ok": ok,
        }  # fmt: skip
        if ok:
            assert q is not None
            row["pose"] = [0.0, 0.0, 0.0, *matrix_quat(q.T)]
            row["mode"] = 1
        elif o.offset:
            f = Offset.of(o.offset)
            assert f is not None
            q, position, n, residual, split = solve_offset(frames, devices, o, centre)
            ok = (
                q is not None
                and n >= f.min_pairs
                and residual <= f.max_residual_px
                and split <= f.max_split_px
            )
            row.update(pairs=n, residual=round(residual, 2), split=round(split, 2), ok=ok)
            if ok:
                assert q is not None and position is not None
                row["pose"] = [*map(float, position), *matrix_quat(q.T)]
                row["mode"] = 2
        if ok:
            row["intrinsics"] = [o.focal, o.focal, float(centre[0]), float(centre[1])]
        rows.append(row)
    return rows


def untried(root: Path, camera: str, episodes: tuple[int, ...]) -> list[int]:
    """`episodes` with no `hands_n.<camera>` value yet."""

    import pyarrow.parquet as pq

    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    if not path.exists():
        return list(episodes)
    table = pq.read_table(path)
    column = PAIRS + camera
    if column not in table.column_names:
        return list(episodes)
    done = {
        int(e)
        for e, c, n in zip(
            table["episode"].to_pylist(),
            table["camera"].to_pylist(),
            table[column].to_pylist(),
            strict=True,
        )
        if c == camera and n is not None
    }
    return [e for e in episodes if e not in done]


def write(root: Path, camera: str, found: list[dict]) -> None:
    """The solved episodes into the episodes table: a row per (episode, `camera`) added where
    missing; the pose and intrinsics where the gate passed; the attempt's numbers on every
    solved episode. Episodes that failed to load are left out (tried again next run)."""

    found = [r for r in found if "error" not in r]
    if not found:
        return

    import pyarrow as pa
    import pyarrow.parquet as pq

    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    table = pq.read_table(path) if path.exists() else None
    have = set()
    if table is not None:
        have = set(zip(table["episode"].to_pylist(), table["camera"].to_pylist(), strict=True))
    new = [r["episode"] for r in found if (r["episode"], camera) not in have]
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
    by_episode = {r["episode"]: r for r in found}
    numbers, cams = table["episode"].to_pylist(), table["camera"].to_pylist()
    pose, intrinsics = ("x", "y", "z", "qw", "qx", "qy", "qz"), ("fx", "fy", "cx", "cy")
    columns = {
        **{k: (lambda r, i=i: r.get("pose", [None] * 7)[i]) for i, k in enumerate(pose)},
        **{k: (lambda r, i=i: r.get("intrinsics", [None] * 4)[i]) for i, k in enumerate(intrinsics)},  # noqa: E501
        PAIRS + camera: lambda r: float(r["pairs"]),
        RESIDUAL + camera: lambda r: None if r["residual"] != r["residual"] else r["residual"],
        MODE + camera: lambda r: float(r["mode"]) if r.get("mode") else None,
        SPLIT + camera: lambda r: r.get("split") if r.get("split") == r.get("split") else None,
    }  # fmt: skip
    for column, value in columns.items():
        old = table[column].to_pylist() if column in table.column_names else [None] * len(numbers)
        values = [
            value(by_episode[e]) if c == camera and e in by_episode else v
            for e, c, v in zip(numbers, cams, old, strict=True)
        ]
        array = pa.array(values, pa.float64())
        if column in table.column_names:
            table = table.set_column(table.column_names.index(column), column, array)
        else:
            table = table.append_column(column, array)
    table = table.sort_by([("episode", "ascending"), ("camera", "ascending")])
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)


def produce_stage(context: SetupContext, raw: dict[str, object]) -> None:
    """`r4r produce`'s entry (`SETUP_STAGES["hand_rotation"]`): this worker's episodes with no
    recorded attempt, in batches of `BATCH`: frames picked, SAM 3 instances on the GPU, solved,
    written."""

    import os
    import shutil

    from r4r.data.lerobot import _root
    from r4r.produce import _locked

    o = options(raw)
    todo = untried(context.root, o.camera, context.episodes)[: o.limit or None]
    print(f"setup hand_rotation {o.camera}: {len(todo)} episodes to solve")
    tables = _root(context.root).tables
    feature = tables.features[f"observation.images.{o.camera}"]
    shape = feature.get("shape") or [0, 0, 0]
    names = feature.get("names") or []
    height, width = (shape[0], shape[1]) if names[:1] == ["height"] else (shape[1], shape[2])
    sam3 = os.environ.get("R4R_SAM3_PYTHON", "")
    for start in range(0, len(todo), BATCH):
        batch = todo[start : start + BATCH]
        work = context.target / f"hands-{o.camera}-{batch[0]}"
        work.mkdir(parents=True, exist_ok=True)
        selection = work / "selection.json"
        selection.write_text(json.dumps(pick_frames(tables, batch, o.frames)))
        began = time.perf_counter()
        context.gpu(
            ["hands", context.dataset, o.camera, str(selection), str(work / "hands.parquet")]
            + ["--prompt", o.prompt, "--size", str(o.size), "--batch", str(o.batch)]
            + ["--workers", str(o.workers)]
            + (["--python", sam3] if sam3 else [])
        )
        gpu_s = time.perf_counter() - began
        instances = read_instances(work / "hands.parquet")
        began = time.process_time()
        found = solve(context.root, instances, o, (width, height))
        with _locked(context.target / ".setup-hands.lock"):
            write(context.root, o.camera, found)
            with (context.target / "setup-hands.jsonl").open("a") as log:
                for row in found:
                    log.write(json.dumps(row) + "\n")
        shutil.rmtree(work, ignore_errors=True)
        passed = sum(bool(r.get("ok")) for r in found)
        print(
            f"hand_rotation {start + len(batch)}/{len(todo)}: {passed} of {len(found)} pass "
            f"({gpu_s:.0f} s GPU wall, {time.process_time() - began:.1f} CPU-s)"
        )


def pick_frames(tables: object, episodes: list[int], frames: int) -> dict[str, list[int]]:
    """episode -> its frames to segment (`frame_picks`, lengths from `meta/episodes`)."""

    chosen = {}
    for e in episodes:
        if picks := frame_picks(tables.length(e), frames):  # type: ignore[attr-defined]
            chosen[str(e)] = picks
    return chosen


def read_instances(path: Path) -> dict[str, dict[str, list[dict]]]:
    """`r4r hands`' parquet as `solve` takes it (no SAM 3 import)."""

    import pyarrow.parquet as pq

    table = pq.read_table(path).to_pydict()
    out: dict[str, dict[str, list[dict]]] = {}
    for i, (e, f) in enumerate(zip(table["episode"], table["frame"], strict=True)):
        frame = out.setdefault(str(e), {}).setdefault(str(f), [])
        if table["u"][i] is not None:
            frame.append({"c": [table["u"][i], table["v"][i]], "area": table["area"][i]})
    return out


def _solve_main(
    instances: Path,
    dataset: str,
    raw: Path,
    out: Path,
    workers: int = 1,
    episodes: set[int] | None = None,
) -> None:
    from r4r.cli import dataset_root
    from r4r.data.lerobot import _root

    root = dataset_root(dataset)
    o = options(json.loads(raw.read_text()))
    shape = _root(root).tables.features[f"observation.images.{o.camera}"]["shape"]
    if instances.suffix == ".parquet":
        found_instances = read_instances(instances)
    else:
        found_instances = json.loads(instances.read_text())
        found_instances = found_instances.get("hands", found_instances)
    if episodes is not None:
        found_instances = {k: v for k, v in found_instances.items() if int(k) in episodes}
    size = (shape[1], shape[0])
    if workers > 1:  # episodes read their state files independently: split over processes
        from concurrent.futures import ProcessPoolExecutor

        keys = sorted(found_instances)
        parts = [{k: found_instances[k] for k in keys[i::workers]} for i in range(workers)]
        with ProcessPoolExecutor(workers) as pool:
            found = [r for part in pool.map(solve, [root] * workers, parts, [o] * workers,
                                            [size] * workers) for r in part]  # fmt: skip
    else:
        found = solve(root, found_instances, o, size)
    if out.suffix == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        keys = ("pose", "intrinsics", "split", "mode")  # every row has every column
        pq.write_table(pa.Table.from_pylist([{**r, **{k: r.get(k) for k in keys}}
                                             for r in found]), out)  # fmt: skip
    else:
        out.write_text(json.dumps(found, indent=1))
    print(f"{sum(bool(r.get('ok')) for r in found)} of {len(found)} pass")


def _write_main(rows: Path, dataset: str, camera: str) -> None:
    """Solved rows (`solve`'s parquet or JSON, e.g. gathered from HF jobs) into the episodes
    table of the priors in use (`$R4R_PRIORS`)."""

    from r4r.cli import dataset_root

    if rows.suffix == ".parquet":
        import pyarrow.parquet as pq

        found = pq.read_table(rows).to_pylist()
        found = [{k: v for k, v in r.items() if v is not None} for r in found]
    else:
        found = json.loads(rows.read_text())
    write(dataset_root(dataset), camera, found)
    print(f"{len(found)} episodes written, {sum(bool(r.get('ok')) for r in found)} with a pose")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["solve"]:
        workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 1
        chosen = None
        if "--episodes" in args:
            chosen = {
                int(e) for e in json.loads(Path(args[args.index("--episodes") + 1]).read_text())
            }
        _solve_main(Path(args[1]), args[2], Path(args[3]), Path(args[4]), workers, chosen)
    elif args[:1] == ["write"]:
        _write_main(Path(args[1]), args[2], args[3])
    else:
        raise SystemExit(__doc__)
