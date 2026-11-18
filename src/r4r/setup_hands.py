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

    python -m r4r.setup_hands solve INSTANCES.parquet DATASET OPTIONS.json OUT.parquet [--workers N]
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
    note: str = ""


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


def _solve_main(instances: Path, dataset: str, raw: Path, out: Path, workers: int = 1) -> None:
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

        pq.write_table(pa.Table.from_pylist([{**r, "pose": r.get("pose"),
                       "intrinsics": r.get("intrinsics")} for r in found]), out)  # fmt: skip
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
        _solve_main(Path(args[1]), args[2], Path(args[3]), Path(args[4]), workers)
    elif args[:1] == ["write"]:
        _write_main(Path(args[1]), args[2], args[3])
    else:
        raise SystemExit(__doc__)
