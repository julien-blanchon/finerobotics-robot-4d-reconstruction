"""Read a LeRobot v3 root's tables with pyarrow: only the rows and columns an episode needs.

LeRobot's own loader converts every `meta/episodes` file (with its per-episode statistics) and
filters every data file into an Arrow cache for each new set of episodes: minutes and
gigabytes per call on a dataset of millions of episodes. Here an episode costs its row of
`meta/episodes` (the index columns of its file, read once per file) and the row groups of its
data file that hold it (found from the row groups' `episode_index` statistics). Both are kept
for the next episode, so consecutive episodes of a process share the reads.

Renamed features: the finerobotics Hub copy of a root may keep a delivered feature under
`publisher.<name>` (FetchMan's `observation.joint_pos`, RoboBrain-X0's `source.numeric.*`). A
name the root lacks is read from `publisher.<name>` when that exists (`LeRobotTables.resolve`),
so priors written against the delivery read the Hub copy unchanged.

Video starts (the priors' `video_starts`, `r4r.data.video_order`) replace the delivery's
`from_timestamp` of episodes whose video segment it misplaces.

A side table (`SideTable`, the priors' `side_table`) adds features the delivery dropped, kept
outside the root: a directory of parquet files with `episode_index`, `frame_index` and the
features' columns, one row per frame and a row group per episode (e.g. joint states recovered
from a simulator's upstream records). `LeRobotTables.rows` reads a side feature like any other.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from einops import rearrange

from .priors import IMAGE_PREFIX

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from r4r.finger_reading import FingerReading
    from r4r.gripper_recovery import GripperRecovery

    from .priors import JsonObject

# A column of an episode's rows: a tensor with one row per frame, or text (e.g. JSON records)
type Column = Tensor | list[str]

# Columns of `meta/episodes` that locate an episode's rows and video segments
INDEX_COLUMNS = ("episode_index", "length", "data/chunk_index", "data/file_index")
VIDEO_COLUMNS = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
# The prefix under which the finerobotics Hub copy keeps a delivered feature it renames
PUBLISHER_PREFIX = "publisher."
# A video segment longer or shorter than the episode's frames at the dataset's fps by more than
# this share (and two frames) runs at its own rate: FineART stores 597 episodes' videos with 3x
# timestamps (every frame present, at 90 fps); normal segments differ by under 1 %
RATE_TOLERANCE = 0.05


@dataclass(frozen=True, slots=True)
class EpisodeFiles:
    """Where an episode lives: its data file and, per video key, its video file and the
    episode's start in it (seconds); `rates`: video seconds per episode second, per video key
    (1 unless the segment's span says otherwise, `RATE_TOLERANCE`)."""

    data: Path
    videos: dict[str, tuple[Path, float]]
    rates: dict[str, float] = field(default_factory=dict)

    def times(self, key: str, timestamps: Sequence[float]) -> list[float]:
        """Video times (seconds in the file) of episode timestamps."""

        start = self.videos[key][1]
        rate = self.rates.get(key, 1.0)
        return [start + rate * t for t in timestamps]


class LeRobotTables:
    """A LeRobot v3 root's `meta/info.json`, `meta/episodes` and `data` tables, read lazily."""

    def __init__(
        self,
        root: Path,
        side: Path | None = None,
        starts: Path | None = None,
        recovery: GripperRecovery | None = None,
        reading: tuple[FingerReading, ...] = (),
        grid_timestamps: bool = False,
    ) -> None:
        self.root = root
        # `timestamp` read as `frame_index` / fps (the priors' `timestamps_from_frame_index`)
        self.grid_timestamps = grid_timestamps
        # The read caches below are shared by the threads of a process (SAM 3 decode threads,
        # `r4r.sam3_engine.stream`): reads that fill or use them hold this lock
        self._lock = threading.RLock()
        # {(episode, video key): from_timestamp} replacing the delivery's (`video_order`)
        self.starts: dict[tuple[int, str], float] = {}
        if starts is not None and not _starts_on_main(root):
            from .video_order import read_starts

            self.starts = read_starts(starts)
        self.info: JsonObject = json.loads((root / "meta" / "info.json").read_text())
        self.side = None if side is None else SideTable(side)
        # Features computed from the command column (`r4r.gripper_recovery`)
        self.recovery = recovery
        self._stops = None
        derived: JsonObject = {}
        if recovery is not None:
            from r4r.gripper_recovery import StopTable, features

            self._stops = StopTable(recovery.stops)
            derived = features(recovery)
        # The drawn finger angles per frame (`r4r.finger_reading`), by feature name
        self.reading = {c.name: c for c in reading}
        self._readings = {}
        if reading:
            from r4r.finger_reading import ReadingTable
            from r4r.finger_reading import features as reading_features

            for c in reading:
                self._readings[c.name] = ReadingTable(c.readings)
                derived = derived | reading_features(c)
        own: JsonObject = self.info["features"]
        # Delivered name -> the root's own name, for features kept as `publisher.<name>`
        self.renamed: dict[str, str] = {
            name.removeprefix(PUBLISHER_PREFIX): name
            for name in own
            if name.startswith(PUBLISHER_PREFIX) and name.removeprefix(PUBLISHER_PREFIX) not in own
        }
        self.features: JsonObject = (
            own
            | {name: own[stored] for name, stored in self.renamed.items()}
            | ({} if self.side is None else self.side.features)
            | derived
        )
        self.derived = frozenset(derived)
        self.fps = float(self.info["fps"])
        # The camera videos: those under `observation.images.` when the root has any (the Hub
        # copy keeps other streams apart, SharpaDex's `observation.tactile.*`), else every video
        # (FetchMan's delivery: `observation.<name>`)
        videos = [k for k, f in own.items() if f["dtype"] == "video"]
        images = [k for k in videos if k.startswith(IMAGE_PREFIX)]
        self.video_keys = tuple(images or videos)
        self.total_episodes = int(self.info["total_episodes"])
        # The `meta/episodes` files (in episode order) and the (first, last) episode of those
        # whose footer was read
        self._episode_files: list[Path] | None = None
        self._spans: dict[int, tuple[int, int]] = {}
        # The index columns of the last `meta/episodes` file read
        self._episode_rows: tuple[Path, dict[str, np.ndarray]] | None = None
        # The last data file opened, with each row group's (first, last) episode
        self._data: tuple[Path, pq.ParquetFile, np.ndarray] | None = None

    def resolve(self, name: str) -> str:
        """The root's own name of feature `name` (`publisher.<name>` when the root keeps it
        renamed; see the module doc)."""

        return self.renamed.get(name, name)

    def files(self, episode: int) -> EpisodeFiles:
        """The data and video files of `episode` to read: `source_files`, each replaced by its
        local copy when one was fetched (`r4r.data.prefetch`)."""

        from .prefetch import folder, local

        found = self.source_files(episode)
        if folder() is None:
            return found
        videos = {k: (local(p, self.root), start) for k, (p, start) in found.videos.items()}
        return EpisodeFiles(local(found.data, self.root), videos, found.rates)

    def source_files(self, episode: int) -> EpisodeFiles:
        """The data and video files of `episode` in the root, from its row of `meta/episodes`."""

        row = self._episode_row(episode)
        data = self.info["data_path"].format(
            chunk_index=int(row["data/chunk_index"]), file_index=int(row["data/file_index"])
        )
        videos, rates = {}, {}
        duration = int(row["length"]) / self.fps
        for key in self.video_keys:
            path = self.info["video_path"].format(
                video_key=key,
                chunk_index=int(row[f"videos/{key}/chunk_index"]),
                file_index=int(row[f"videos/{key}/file_index"]),
            )
            start = float(row[f"videos/{key}/from_timestamp"])
            span = row.get(f"videos/{key}/to_timestamp")
            moved = self.starts.get((episode, key))
            if moved is not None:
                span, start = None if span is None else span - start + moved, moved
            videos[key] = (self.root / path, start)
            if (
                span is not None
                and duration > 0
                and abs(span - start - duration) > max(RATE_TOLERANCE * duration, 2 / self.fps)
            ):
                rates[key] = (span - start) / duration
        from r4r.source_view import data_file

        return EpisodeFiles(data_file(self.root, data), videos, rates)

    def rows(self, episode: int, columns: Sequence[str]) -> dict[str, Column]:
        """`columns` of `episode`'s frames, in file order: numbers as tensors `[T, ...]` of the
        stored dtype (vectors and matrices flattened to `[T, n]`), text as lists."""

        read = [c for c in columns if c in self.reading]
        if read:
            from r4r.finger_reading import columns as read_columns

            rest = [c for c in columns if c not in read]
            inputs = [i for c in read for i in self.reading[c].inputs]
            got = self.rows(episode, list(dict.fromkeys([*rest, *inputs])))
            out = {c: got[c] for c in rest}
            for c in read:
                values = read_columns(got, self._readings[c](episode), self.reading[c])
                out[c] = torch.from_numpy(values[c])
            return {name: out[name] for name in columns}
        derived = [c for c in columns if c in self.derived]
        if derived:
            from r4r.gripper_recovery import columns as recovered

            assert self.recovery is not None and self._stops is not None
            rest = [c for c in columns if c not in self.derived]
            got = self.rows(episode, list(dict.fromkeys([*rest, self.recovery.feature])))
            command = got[self.recovery.feature]
            assert torch.is_tensor(command)
            signal = command[:, self.recovery.index].double().numpy()
            values = recovered(signal, self._stops(episode), self.recovery)
            out = {c: got[c] for c in rest} | {c: torch.from_numpy(values[c]) for c in derived}
            return {name: out[name] for name in columns}
        with self._lock:
            side = [] if self.side is None else [c for c in columns if c in self.side.features]
            path = self.files(episode).data
            if self._data is None or self._data[0] != path:
                handle = pq.ParquetFile(path)
                self._data = (path, handle, _row_group_episodes(handle))
            _, handle, spans = self._data
            groups = np.flatnonzero((spans[:, 0] <= episode) & (spans[:, 1] >= episode)).tolist()
            grid = self.grid_timestamps and "timestamp" in columns
            wanted = list(dict.fromkeys(["episode_index", *(c for c in columns if c not in side)]))
            if grid:
                wanted = [c for c in wanted if c != "timestamp"] + ["frame_index"]
            stored = [self.resolve(c) for c in wanted]
            table = handle.read_row_groups(groups, columns=list(dict.fromkeys(stored)))
            table = table.filter(pa.array(table["episode_index"].to_numpy() == episode))
            out = {
                name: _column(table[own]) for name, own in zip(wanted[1:], stored[1:], strict=True)
            }
            if grid:  # the frame's own time on the video grid
                frames = table["frame_index"].to_numpy().astype(np.float64)
                out["timestamp"] = torch.from_numpy((frames / self.fps).astype(np.float32))
            if side:
                assert self.side is not None
                extra = self.side.rows(episode, side)
                if len(extra[side[0]]) != table.num_rows:
                    raise ValueError(
                        f"{self.side.directory}: episode {episode} has {len(extra[side[0]])} rows, "
                        f"the dataset {table.num_rows}"
                    )
                out |= extra
            return {name: out[name] for name in columns}

    def length(self, episode: int) -> int:
        """How many frames `episode` has (its row of `meta/episodes`)."""

        return int(self._episode_row(episode)["length"])

    def simulated(self) -> bool | None:
        """Whether the dataset is simulated (`source/is_simulation` of its first episode in
        `meta/episodes`; None when the column is absent)."""

        path = min((self.root / "meta" / "episodes").glob("*/*.parquet"))
        if "source/is_simulation" not in pq.read_schema(path).names:
            return None
        value = pq.read_table(path, columns=["source/is_simulation"])[0][0].as_py()
        return None if value is None else bool(value)

    def episode_statistic(self, stat: str) -> tuple[np.ndarray, np.ndarray]:
        """Every episode's `stats/<stat>` of `meta/episodes` (e.g. `observation.state/q99`):
        the episode indices `[E]` and the values `[E, n]` (float64), in episode order."""

        episodes, values = [], []
        feature, _, kind = stat.rpartition("/")
        stored = f"stats/{self.resolve(feature)}/{kind}"
        for path in sorted((self.root / "meta" / "episodes").glob("*/*.parquet")):
            table = pq.read_table(path, columns=["episode_index", stored])
            episodes.append(table["episode_index"].to_numpy())
            column = table[stored].to_pylist()
            values.append(np.asarray(column, dtype=np.float64).reshape(len(column), -1))
        order = np.concatenate(episodes)
        rows = np.concatenate(values)
        sort = np.argsort(order, kind="stable")
        return order[sort], rows[sort]

    def _episode_row(self, episode: int) -> dict[str, float]:
        with self._lock:
            path = self._episode_file(episode)
            if self._episode_rows is None or self._episode_rows[0] != path:
                names = [
                    *INDEX_COLUMNS,
                    *(f"videos/{k}/{c}" for k in self.video_keys for c in VIDEO_COLUMNS),
                ]
                names = [n for n in names if n in pq.read_schema(path).names]
                table = pq.read_table(path, columns=names)
                self._episode_rows = (path, {n: table[n].to_numpy() for n in names})
            rows = self._episode_rows[1]
            i = int(np.searchsorted(rows["episode_index"], episode))
            if i == len(rows["episode_index"]) or rows["episode_index"][i] != episode:
                raise IndexError(f"{self.root}: no episode {episode} in {path}")
            return {name: values[i].item() for name, values in rows.items()}

    def _episode_file(self, episode: int) -> Path:
        """The `meta/episodes` file holding `episode`: the files hold consecutive runs of
        episodes in path order, so a binary search reads a few footers, not all."""

        if self._episode_rows is not None:  # most often the file of the previous episode
            rows = self._episode_rows[1]["episode_index"]
            if rows[0] <= episode <= rows[-1]:
                return self._episode_rows[0]
        if self._episode_files is None:
            self._episode_files = sorted((self.root / "meta" / "episodes").glob("*/*.parquet"))
        low, high = 0, len(self._episode_files) - 1
        while low <= high:
            middle = (low + high) // 2
            if middle not in self._spans:
                self._spans[middle] = _episode_span(self._episode_files[middle])
            first, last = self._spans[middle]
            if episode < first:
                high = middle - 1
            elif episode > last:
                low = middle + 1
            else:
                return self._episode_files[middle]
        raise IndexError(f"{self.root}: no episode {episode} in meta/episodes")


class SideTable:
    """Features kept apart from a root (see the module doc): parquet files of a directory,
    each holding a run of episodes; an episode's rows are found from the row groups'
    `episode_index` statistics, sorted by `frame_index`."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._lock = threading.RLock()  # as `LeRobotTables`: threads share the open file
        self.paths = sorted(directory.glob("*.parquet"))
        self.paths = [p for p in self.paths if "frame_index" in pq.read_schema(p).names]
        if not self.paths:
            raise FileNotFoundError(f"{directory}: no side table files")
        schema = pq.read_schema(self.paths[0])
        self.features: JsonObject = {
            name: {
                "dtype": str(_leaf(schema.field(name).type)),
                "shape": [_width(schema.field(name).type)],
            }
            for name in schema.names
            if name not in ("episode_index", "frame_index")
        }
        # Each file's row groups' (first, last) episode, read when first needed
        self._spans: dict[Path, np.ndarray] = {}
        self._open: tuple[Path, pq.ParquetFile] | None = None

    def rows(self, episode: int, columns: Sequence[str]) -> dict[str, Column]:
        """`columns` of `episode`'s frames in frame order (as `LeRobotTables.rows`)."""

        with self._lock:
            for path in self.paths:
                if path not in self._spans:
                    handle = pq.ParquetFile(path)
                    self._spans[path] = _row_group_episodes(handle)
                    self._open = (path, handle)
                spans = self._spans[path]
                groups = np.flatnonzero(
                    (spans[:, 0] <= episode) & (spans[:, 1] >= episode)
                ).tolist()
                if not groups:
                    continue
                if self._open is None or self._open[0] != path:
                    self._open = (path, pq.ParquetFile(path))
                wanted = ["episode_index", "frame_index", *columns]
                table = self._open[1].read_row_groups(groups, columns=wanted)
                table = table.filter(pa.array(table["episode_index"].to_numpy() == episode))
                if not table.num_rows:  # row groups spanning the episode without holding it
                    continue
                table = table.sort_by("frame_index")
                return {name: _column(table[name]) for name in columns}
            raise IndexError(f"{self.directory}: no episode {episode}")


def _leaf(kind: pa.DataType) -> pa.DataType:
    while pa.types.is_list(kind) or pa.types.is_fixed_size_list(kind):
        kind = kind.value_type
    return kind


def _width(kind: pa.DataType) -> int:
    return kind.list_size if pa.types.is_fixed_size_list(kind) else 1


def _episode_span(path: Path) -> tuple[int, int]:
    """The first and last `episode_index` of a `meta/episodes` file (footer statistics)."""

    spans = _row_group_episodes(pq.ParquetFile(path))
    return int(spans[:, 0].min()), int(spans[:, 1].max())


def _row_group_episodes(handle: pq.ParquetFile) -> np.ndarray:
    """Each row group's (first, last) `episode_index` `[groups, 2]`, from the footer's
    statistics (the column itself where a row group has none)."""

    meta = handle.metadata
    # Leaf column index (nested columns before it count one per leaf)
    column = next(
        i for i in range(meta.num_columns) if meta.schema.column(i).path == "episode_index"
    )
    spans = []
    for g in range(meta.num_row_groups):
        stats = meta.row_group(g).column(column).statistics
        if stats is not None and stats.has_min_max:
            spans.append((stats.min, stats.max))
            continue
        values = handle.read_row_group(g, columns=["episode_index"])["episode_index"].to_numpy()
        spans.append((values.min(), values.max()))
    return np.array(spans, dtype=np.int64).reshape(-1, 2)


def _column(values: pa.ChunkedArray) -> Column:
    """One column as a tensor `[T]` or `[T, n]` (lists flattened), or a list of strings."""

    kind = values.type
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return values.to_pylist()
    count = len(values)
    flat = values.combine_chunks() if values.num_chunks != 1 else values.chunk(0)
    nested = False
    while pa.types.is_list(flat.type) or pa.types.is_fixed_size_list(flat.type):
        flat = flat.flatten()
        nested = True
    tensor = torch.from_numpy(np.array(flat.to_numpy(zero_copy_only=False)))
    return rearrange(tensor, "(t n) -> t n", t=count) if nested else tensor


def _starts_on_main(root: Path) -> bool:
    """Whether `root` is a view of a published root (`r4r.source_view`) whose `meta/episodes`
    already point at the corrected video starts (`jupiter/hf/fix_video_starts.py`,
    `meta/info.json` `r4r.video_starts_applied`): main's files may be cut on a timeline the
    priors' starts do not describe, so they must not be applied again."""

    marker = root / "meta" / "r4r_view.json"
    if not marker.exists():
        return False
    main = Path(json.loads(marker.read_text())["main"])
    info = main / "meta" / "info.json"
    return info.exists() and bool(
        (json.loads(info.read_text()).get("r4r") or {}).get("video_starts_applied")
    )
