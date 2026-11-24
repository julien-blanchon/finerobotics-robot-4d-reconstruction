"""Where each episode's video really starts in a concatenated LeRobot v3 video file.

Some deliveries split long recordings into two episodes (the second part numbered far later,
e.g. AgiBot G1 cohort-04 96633 → 166443) and wrote each video file in recording order, every
continuation right after the part it continues, while `meta/episodes` gives the
`from_timestamp`s in episode-index order (all first parts, then all continuations). Every
episode after the first continuation of a file then decodes another episode's frames: its
state does not drive its video (the AgiBot "sync-flagged" episodes, `docs/verification.md`).

Continuations are found from the joint state alone: a second part starts where its first part
ends, `jump(A, B) = median_j |q_first(B)_j − q_last(A)_j| ≈ 0` (G1: ≤ 0.005, other pairs mostly
≥ 0.1; the median ignores a gripper that moves between the two frames). Per video file (one per
camera key) the true order is the merge of its runs of consecutive indices (each run keeps its
order) in which every episode of a later run directly follows the episode it continues: the
merge of least total jump with every such jump ≤ `CONTINUOUS`, by dynamic programming over the
runs (episodes at a common rest pose tie on the jump alone; the runs' orders settle them). The
true start of each episode is the sum of the spans before it. A file with no such merge is
left as delivered.

State continuity alone also links unrelated episodes that start and end at one rest pose
(bimanual YAM, RoboCook). Scene cuts settle it: a new recording starts with a cut, so on a
sample of reordered files (`CUT_FILES`) the share of segment boundaries that fall on a strong
cut (frame change > `CUT` × the local median) must rise from the delivered order to the
recovered one by `CUT_GAIN`, or nothing is written (AgiBot G2 cohort-02: 0.06 → 0.41; YAM
0.81 → 0.22 and RoboCook 0.62 → 0.12, refused).

    r4r video-order DATASET [--write]

`--write` stores the starts that differ from the delivery in
`priors/<family>/<dataset>.video-starts.parquet` (`episode_index`, `video_key`,
`from_timestamp`), which the priors name as `video_starts` and `LeRobotTables` reads.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tyro

if TYPE_CHECKING:
    from collections.abc import Sequence

CONTINUOUS = 0.02  # largest state jump (state units, median over columns) of a continuation
CUT = 5.0  # a boundary's frame change over the median change of the second around it
CUT_FILES = 12  # reordered files sampled for the cut evidence
CUT_GAIN = 0.2  # least rise of the strong-cut share from the delivered to the recovered order


@dataclass(frozen=True, slots=True)
class Segment:
    """One episode's part of a video file, as `meta/episodes` gives it."""

    episode: int
    start: float  # from_timestamp (seconds)
    span: float  # to_timestamp − from_timestamp


@dataclass(frozen=True, slots=True)
class FileOrder:
    """The recovered order of one video file: its true starts (episode -> seconds), or why it
    was left as delivered."""

    key: str
    file: tuple[int, int]
    starts: dict[int, float]
    delivered: dict[int, float]
    reason: str  # "single run", "reordered", "unresolved: …"

    def moved(self) -> dict[int, float]:
        """The starts that differ from the delivery."""

        return {e: t for e, t in self.starts.items() if abs(t - self.delivered[e]) > 1e-6}


def runs(segments: Sequence[Segment]) -> list[list[Segment]]:
    """Runs of consecutive episode indices, in file order."""

    out = [[segments[0]]]
    for a, b in pairwise(segments):
        if b.episode == a.episode + 1:
            out[-1].append(b)
        else:
            out.append([b])
    return out


def jump(end: np.ndarray, start: np.ndarray) -> float:
    """How far a state `start` is from continuing a state `end` (median over columns)."""

    return float(np.median(np.abs(start - end)))


def recover(
    segments: Sequence[Segment], first: dict[int, np.ndarray], last: dict[int, np.ndarray]
) -> tuple[dict[int, float], str]:
    """True starts of a file's episodes (segments in delivered order) from the states each
    episode starts (`first`) and ends (`last`) with; the delivered starts when unresolved."""

    found = runs(segments)
    delivered = {s.episode: s.start for s in segments}
    if len(found) == 1:
        return delivered, "single run"
    sizes = tuple(len(r) for r in found)
    # best[(placed per run, run placed last)] = (total jump, order); the first run's episodes
    # open new recordings (no jump), a later run's must continue the episode placed before it
    start = (tuple(0 for _ in found), -1)
    best: dict[tuple[tuple[int, ...], int], tuple[float, list[Segment]]] = {start: (0.0, [])}
    for total in range(len(segments)):
        for (placed, _), (cost, order) in [(k, v) for k, v in best.items() if sum(k[0]) == total]:
            for run, count in enumerate(placed):
                if count == sizes[run]:
                    continue
                segment = found[run][count]
                step = 0.0
                if run > 0:
                    if not order:
                        continue
                    step = jump(last[order[-1].episode], first[segment.episode])
                    if step > CONTINUOUS:
                        continue
                key = (tuple(c + (i == run) for i, c in enumerate(placed)), run)
                if key not in best or cost + step < best[key][0]:
                    best[key] = (cost + step, [*order, segment])
    ends = [v for k, v in best.items() if k[0] == sizes]
    if not ends:
        return delivered, "unresolved: no merge where every continuation follows its part"
    starts, time = {}, segments[0].start
    for segment in min(ends, key=lambda v: v[0])[1]:
        starts[segment.episode] = time
        time += segment.span
    return starts, "reordered"


def video_files(root: Path, key: str) -> dict[tuple[int, int], list[Segment]]:
    """Each video file of `key` (chunk, file) with its segments in delivered order."""

    files: dict[tuple[int, int], list[Segment]] = defaultdict(list)
    names = [
        "episode_index",
        *(
            f"videos/{key}/{c}"
            for c in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
        ),
    ]
    for path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        table = pq.read_table(path, columns=names).to_pydict()
        for e, c, f, a, b in zip(*(table[n] for n in names), strict=True):
            files[(int(c), int(f))].append(Segment(int(e), float(a), float(b) - float(a)))
    for segments in files.values():
        segments.sort(key=lambda s: s.start)
    return files


def end_states(
    root: Path, feature: str, episodes: set[int]
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """The first and last row of `feature` of each episode in `episodes` (rows `index` =
    `dataset_from_index` and `dataset_to_index − 1` of `meta/episodes`), data file by file."""

    info = json.loads((root / "meta" / "info.json").read_text())
    names = ["episode_index", "dataset_from_index", "dataset_to_index", "data/chunk_index"]
    where: dict[tuple[int, int], dict[int, tuple[int, int]]] = defaultdict(dict)
    for path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        table = pq.read_table(path, columns=[*names, "data/file_index"]).to_pydict()
        for e, a, b, c, f in zip(*table.values(), strict=True):
            if e in episodes:
                where[(int(c), int(f))][int(e)] = (int(a), int(b) - 1)
    first, last = {}, {}
    for (chunk, file), spans in sorted(where.items()):
        from r4r.source_view import data_file

        path = data_file(root, info["data_path"].format(chunk_index=chunk, file_index=file))
        rows = sorted({r for span in spans.values() for r in span})
        table = pq.read_table(path, columns=["index", feature], filters=[("index", "in", rows)])
        index = table["index"].to_numpy()
        values = np.asarray(table[feature].to_pylist(), dtype=np.float64)
        at = {int(i): v for i, v in zip(index, values, strict=True)}
        for e, (a, b) in spans.items():
            first[e], last[e] = at[a], at[b]
    return first, last


def dataset_orders(root: Path, feature: str, keys: Sequence[str]) -> list[FileOrder]:
    """The recovered order of every video file of every key."""

    layouts = {key: video_files(root, key) for key in keys}
    needed = {
        s.episode
        for files in layouts.values()
        for segments in files.values()
        if len(runs(segments)) > 1
        for s in segments
    }
    first, last = end_states(root, feature, needed)
    out = []
    for key, files in layouts.items():
        for file, segments in sorted(files.items()):
            starts, reason = recover(segments, first, last)
            delivered = {s.episode: s.start for s in segments}
            out.append(FileOrder(key, file, starts, delivered, reason))
    return out


def cut_strengths(path: Path, times: Sequence[float]) -> np.ndarray:
    """Per boundary time (seconds in a video file): the change between the frames before and at
    it, over the median frame change within ±0.6 s (80×60 grey)."""

    import av
    import cv2

    out = []
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        base = float(stream.time_base or 1.0)
        for time in times:
            container.seek(int(max(time - 1.0, 0.0) / base), stream=stream)
            previous, changes = None, []
            for frame in container.decode(stream):
                at = float(frame.pts * base)
                grey = cv2.resize(
                    frame.to_ndarray(format="gray"), (80, 60), interpolation=cv2.INTER_AREA
                )
                grey = grey.astype(np.float32)
                if previous is not None and at > time - 0.6:
                    changes.append((at, float(np.abs(grey - previous).mean())))
                previous = grey
                if at > time + 0.6:
                    break
            if not changes:
                out.append(np.nan)
                continue
            middle = float(np.median([c for _, c in changes]))
            out.append(min(changes, key=lambda c: abs(c[0] - time))[1] / (middle + 1e-3))
    finally:
        container.close()
    return np.array(out)


def cut_evidence(
    root: Path, orders: Sequence[FileOrder], seed: int = 0
) -> tuple[float, float, int]:
    """Strong-cut share of the segment boundaries in the delivered and in the recovered order,
    on up to `CUT_FILES` reordered files with moved episodes, and the boundaries counted."""

    import random

    info = json.loads((root / "meta" / "info.json").read_text())
    moved = [o for o in orders if o.moved()]
    random.Random(seed).shuffle(moved)
    shares: dict[str, list[float]] = {"delivered": [], "recovered": []}
    for order in moved[:CUT_FILES]:
        path = root / info["video_path"].format(
            video_key=order.key, chunk_index=order.file[0], file_index=order.file[1]
        )
        for name, starts in (("delivered", order.delivered), ("recovered", order.starts)):
            first = min(starts.values())
            times = sorted(t for t in starts.values() if t > first + 1e-6)
            shares[name] += list(cut_strengths(path, times) > CUT)
    n = len(shares["delivered"])
    if not n:
        return float("nan"), float("nan"), 0
    return float(np.mean(shares["delivered"])), float(np.mean(shares["recovered"])), n


def moved_table(orders: Sequence[FileOrder]) -> pa.Table:
    """Rows (`episode_index`, `video_key`, `from_timestamp`) of the starts that differ from the
    delivery."""

    rows = [(e, o.key, t) for o in orders for e, t in sorted(o.moved().items())]
    return pa.table(
        {
            "episode_index": pa.array([r[0] for r in rows], pa.int64()),
            "video_key": pa.array([r[1] for r in rows], pa.string()),
            "from_timestamp": pa.array([r[2] for r in rows], pa.float64()),
        }
    )


def read_starts(path: Path) -> dict[tuple[int, str], float]:
    """A starts table as {(episode, video key): from_timestamp}."""

    table = pq.read_table(path).to_pydict()
    return {
        (int(e), str(k)): float(t)
        for e, k, t in zip(
            table["episode_index"], table["video_key"], table["from_timestamp"], strict=True
        )
    }


@dataclass(frozen=True, slots=True)
class VideoOrder:
    """Find episodes whose video segment the delivery misplaces (module doc); `--write` stores
    their true starts beside the priors and names them as `video_starts`."""

    dataset: tyro.conf.Positional[str]
    write: bool = False

    def run(self) -> None:
        from r4r.cli import dataset_root
        from r4r.data.lerobot import state_feature
        from r4r.data.priors import priors_path

        root = dataset_root(self.dataset)
        info = json.loads((root / "meta" / "info.json").read_text())
        keys = [k for k, f in info["features"].items() if f["dtype"] == "video"]
        feature = state_feature(root)
        assert isinstance(feature, str), "video-order reads one state feature"
        orders = dataset_orders(root, feature, keys)
        moved = moved_table(orders)
        reasons = Counter(o.reason.split(":")[0] for o in orders)
        episodes = len(set(moved["episode_index"].to_pylist()))
        print(
            f"{self.dataset}: {len(orders)} video files {dict(reasons)}; {episodes} episodes moved"
        )
        for o in orders:
            if o.reason.startswith("unresolved"):
                print(f"  {o.key} {o.file}: {o.reason}")
        delivered, recovered, n = cut_evidence(root, orders)
        confirmed = n > 0 and recovered - delivered >= CUT_GAIN
        print(
            f"scene cuts at segment boundaries ({n}): delivered {delivered:.2f}, recovered "
            f"{recovered:.2f}: {'confirmed' if confirmed else 'not confirmed, nothing to write'}"
        )
        if self.write and confirmed:
            path = priors_path(root)
            target = path.with_suffix(".video-starts.parquet")
            pq.write_table(moved, target)
            raw = json.loads(path.read_text())
            raw["video_starts"] = str(target.relative_to(path.parent.parent))
            path.write_text(json.dumps(raw, indent=2) + "\n")
            print(f"wrote {target} ({moved.num_rows} starts) and `video_starts` in {path}")
