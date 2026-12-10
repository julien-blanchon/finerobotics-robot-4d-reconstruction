"""The r4r/1 export in parts, for production (docs/output-spec.md; docs/production.md
'Production run'): the dataset `r4r merge` writes, built per delivered data file so that many
processes or jobs share a large dataset, and in the delivered file layout: each data file is the
delivered one with r4r's columns added (same rows, same order), `meta/episodes` keeps the
delivered files and every delivered column. Removed episodes leave every file
(`r4r.export_layout`): their data rows, their footage (video files cut, timestamps moved) and
files left empty; data files over LeRobot's size limit are cut.

    python -m r4r.export context DATASET RECON           # once, after `r4r produce --finalize`
    python -m r4r.export files DATASET RECON DEST --part i/n --workers W
    python -m r4r.export videos DATASET DEST --part i/n --workers W
    python -m r4r.export assemble DATASET RECON DEST

1. `context`: each output part's layout and record keys (`r4r.merge.record_keys`) and the
   episode -> shard index, read once from every shard (`RECON/export-context.json`,
   `RECON/export-index.parquet`), so every part of the export publishes the same description.
2. `files`: per delivered data file (the files `k mod n = i`), `DEST/<data_path>` and its
   episodes' `meta/episodes` rows (`DEST/.parts/episodes-<chunk>-<file>.parquet`, with a
   `.json` of its counts and checks). Each episode's values come from the published replayer
   and must be within 1e-4 m / rad of the reconstruction (`r4r.merge`); then the written file
   and rows are read back and replayed (`r4r.replay`, as `meta/robot/replay.py` does), which
   must give every value back within max(1e-6, 2.4e-7 × |value|) (`replay_excess`: float32
   rounding of values far from the origin). An episode failing either is refused: written NaN,
   its reason in `r4r/error`; the file is still exported.
   Done files are skipped (resumable). Episodes the priors exclude (`exclude`,
   `r4r.data.lerobot.excluded_episodes`) are left out: their rows and `meta/episodes` rows are
   not written, and the others are renumbered so that `episode_index`, `index` and
   `dataset_from_index` / `dataset_to_index` stay contiguous (`Renumbering`; LeRobot finds an
   episode by its position); a file all of whose episodes are excluded is not written.
3. `videos` (with removed episodes): per delivered video file holding a removed episode
   (the files `k mod n = i`), `DEST/<video_path>` with the kept episodes only and
   `DEST/.parts/videos/<key>/chunk-C-file-F.json` (their new timestamps); a file of removed
   episodes only is dropped (`r4r.export_layout.export_videos`, `r4r.video_cut`).
4. `assemble`: every delivered episode present; the data files laid out within
   `data_files_size_in_mb` (`r4r.export_layout.relayout_data`; the delivered layout when every
   file fits); `meta/episodes` in the delivered files (one schema; data files and cut videos'
   timestamps updated), `meta/info.json`, `meta/stats.json` (delivered entries; r4r's features
   aggregated from the per-episode statistics), `meta/robot.json` + `meta/robot/`, the card
   (`DEST/.parts/README.md`), `DEST/.parts/stale.json` (the delivered files the export no
   longer names: the push deletes them), the layout checked (`check_layout`), and
   `DEST/.parts/summary.json`: valid, flagged and risk shares per camera, the worst replay and
   reconstruction differences.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute
import pyarrow.parquet as pq

from r4r import episodes_parquet, export_layout, removed, replay
from r4r.checks.gripper_sample import is_sample, summary_of
from r4r.checks.gripper_view import view_files, views_of
from r4r.merge import (
    INTERNAL,
    NOT_PRODUCED,
    QUANTILES,
    MergeConfig,
    _array,
    _column,
    _features,
    _nan_params,
    _nulls,
    _parts,
    _provenance,
    _published,
    _quality,
    _set,
    _side_values,
    _stats,
    _union,
    _video_widths,
    _write_card,
    _write_robot,
    checks_of,
    gripper_checked,
    integrity_gripper,
    mapping_groups,
    model_from_keys,
    not_produced,
    record_keys,
    verdicts_of,
    with_integrity,
)
from r4r.output import LAYOUT_KEY
from r4r.data.lerobot import _root
from r4r.source_view import data_file, drop_made, source_files
from r4r.reconstruction import EPISODES_KEY

if TYPE_CHECKING:
    from r4r.data.priors import JsonObject
    from r4r.merge import _Model

REPLAY_TOLERANCE = 1e-6
# The written-file replay of a value of magnitude |x| holds within max(1e-6, this × |x|): a
# couple of float32 ULPs (2^-23 ≈ 1.2e-7 relative) of the stored value; a position several
# metres from the origin rounds by more than 1e-6 (GR00T r1-pro--39bd0a191b52dd3c: 1.04e-6)
REPLAY_RELATIVE = 2.4e-7
CONTEXT = "export-context.json"
INDEX = "export-index.parquet"
PARTS = ".parts"


# -- 1. context --------------------------------------------------------------------------


def context(root: Path, reconstruction: Path) -> JsonObject:
    """Each part's layout, record keys and counts, and the episode -> shard index (module doc),
    written beside the shards."""

    from r4r.data.lerobot import excluded_episodes

    # an excluded episode's record (produced before an earlier push removed it: the view of
    # main has no row for it) never names the description's episode (g1 children-table: the
    # first reconstructed episode 0 was gone, `load_episode` failed)
    excluded = set(excluded_episodes(root))
    parts, index_rows = [], {"episode": [], "group": [], "shard": []}
    for part_group, shards in _parts(root, reconstruction):
        layout, records, where = None, {}, {}
        for path in shards:
            metadata = pq.read_schema(path).metadata or {}
            if LAYOUT_KEY in metadata and layout is None:
                layout = json.loads(metadata[LAYOUT_KEY])
            for record in json.loads(metadata.get(EPISODES_KEY, b"[]")):
                episode = int(record["episode"])
                # Only what the keys need: the record's replay entries and error
                records[episode] = {k: record[k] for k in ("error", "replay") if k in record} | {
                    "episode": episode
                }
                where[episode] = str(path.relative_to(reconstruction))
        # A part of no own description whose priors groups map the state differently: one
        # published description per such group (`r4r.merge.mapping_groups`)
        split = None
        if part_group is None and layout is not None:
            split = mapping_groups(root, layout, list(records))
        for group, own_layout, members in split or [(part_group, layout, list(records))]:
            mine = {e: records[e] for e in members}
            for episode in members:
                index_rows["episode"].append(episode)
                index_rows["group"].append(group or "")
                index_rows["shard"].append(where[episode])
            usable = {e: r for e, r in mine.items() if e not in excluded}
            good = [e for e, r in usable.items() if "error" not in r]
            if good and not any("replay" in r for r in usable.values()):
                raise ValueError(f"{group}: shards without replay records (reconstruct again)")
            parts.append(
                {
                    "group": group,
                    "directory": str(shards[0].parent.relative_to(reconstruction)),
                    "layout": own_layout,
                    "keys": record_keys(usable) if good else None,
                    "episodes": len(mine),
                    "failed": sum("error" in r for r in mine.values()),
                }
            )
    out = {"dataset": f"{root.parent.parent.name}/{root.name}", "parts": parts}
    (reconstruction / CONTEXT).write_text(json.dumps(out) + "\n")
    table = pa.table(index_rows)
    pq.write_table(table, reconstruction / INDEX)
    if len(set(index_rows["episode"])) != len(index_rows["episode"]):
        raise ValueError("an episode is in two shards")
    return out


# -- shared state ------------------------------------------------------------------------


@dataclass
class _Part:
    group: str | None
    layout: JsonObject


class State:
    """What every export process needs: the context, the published description (staged), the
    layout, checks and verdicts, and the delivered dataset's info."""

    def __init__(
        self,
        root: Path,
        reconstruction: Path,
        robot_dir: Path | None = None,
        episodes: set[int] | None = None,
    ) -> None:
        """`episodes`: only these episodes' checks, verdicts and shards are loaded (a worker's
        share of a large dataset); None: all."""

        from r4r.describe import Assets

        self.root, self.reconstruction = root, reconstruction
        self.context = json.loads((reconstruction / CONTEXT).read_text())
        self.info = json.loads((root / "meta" / "info.json").read_text())
        self.renumbering = Renumbering.of(root)
        parts = [p for p in self.context["parts"] if p["layout"] is not None]
        self.assets = Assets()
        self.models: dict[str | None, _Model] = {
            p["group"]: model_from_keys(root, p["layout"], p["keys"], self.assets)
            for p in parts
            if p["keys"] is not None
        }
        if not self.models:
            raise ValueError("no reconstructed episode in any part")
        self.layout = _union([_Part(p["group"], p["layout"]) for p in parts], self.models)  # type: ignore[arg-type]
        self.features = {n: f for n, f in self.layout["features"].items() if n not in INTERNAL}
        self.layouts = {p["group"]: p["layout"] for p in parts}
        staging = robot_dir or Path(tempfile.mkdtemp(prefix="r4r-robot-"))
        (staging / "meta" / "robot").mkdir(parents=True, exist_ok=True)
        if (staging / "meta" / "robot" / "source").exists():
            shutil.rmtree(staging / "meta" / "robot" / "source")
        self.robot_json = _write_robot(staging, root, self.models, self.assets)
        self.staging = staging
        self.urdfs: dict[str, list[replay.Joint]] = {}
        self.checks: dict[int, JsonObject] = {}
        self.verdicts: dict[int, JsonObject] = {}
        wanted = None if episodes is None else pa.array(sorted(episodes), pa.int64())

        def rows(path: Path) -> list[dict]:
            if not path.exists():
                return []
            table = pq.read_table(path)
            if wanted is not None:
                column = table["episode"].cast(pa.int64())
                table = table.filter(pa.compute.is_in(column, value_set=wanted))
            return table.to_pylist()

        # The wrist-view gripper check (`r4r.checks.gripper_view`), when it was run on every
        # episode: its column exists for every episode (null where not checked), in every worker
        # alike; a sample (`r4r.checks.gripper_sample`) is published in `meta/info.json` only
        self.gripper_views: dict[int, dict[str, str]] | None = None
        widths = _video_widths(self.info)
        for name in dict.fromkeys(p["directory"] for p in self.context["parts"]):
            directory = reconstruction / name
            self.checks |= checks_of(rows(directory / "checks.parquet"), widths)
            with_integrity(self.checks, rows(directory / "integrity.parquet"))
            self.verdicts |= verdicts_of(rows(directory / "verdicts.parquet"))
            for path in [] if is_sample(directory) else view_files(directory):
                self.gripper_views = (self.gripper_views or {}) | views_of(rows(path))
        index = pq.read_table(reconstruction / INDEX)
        if wanted is not None:
            index = index.filter(
                pa.compute.is_in(index["episode"].cast(pa.int64()), value_set=wanted)
            )
        index = index.to_pydict()
        self.shard_of = {
            int(e): (g or None, s)
            for e, g, s in zip(index["episode"], index["group"], index["shard"], strict=True)
        }
        self._shards: OrderedDict[str, tuple[dict[int, JsonObject], dict[int, pa.Table]]] = (
            OrderedDict()
        )

    def urdf(self, name: str) -> list[replay.Joint]:
        if name not in self.urdfs:
            self.urdfs[name] = replay.parse_urdf((self.staging / "meta" / name).read_text())
        return self.urdfs[name]

    def shard(self, name: str) -> tuple[dict[int, JsonObject], dict[int, pa.Table]]:
        """A shard's records and per-episode rows (the last few kept)."""

        if name not in self._shards:
            path = self.reconstruction / name
            metadata = pq.read_schema(path).metadata or {}
            records = {int(r["episode"]): r for r in json.loads(metadata.get(EPISODES_KEY, b"[]"))}
            from r4r.merge import _r4r_rows

            rows = dict(_r4r_rows([path]))
            self._shards[name] = (records, rows)
            while len(self._shards) > 2:
                self._shards.popitem(last=False)
        return self._shards[name]


# -- 2. data files -----------------------------------------------------------------------


def data_files(root: Path, episodes: set[int] | None = None) -> list[tuple[int, int]]:
    """The delivered data files (chunk, file) in order, from `meta/episodes`; with `episodes`,
    only the files holding one of them."""

    found = set()
    for path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        columns = ["episode_index", "data/chunk_index", "data/file_index"]
        table = pq.read_table(path, columns=columns)
        found |= {
            (c, f)
            for e, c, f in zip(
                table["episode_index"].to_pylist(),
                table["data/chunk_index"].to_pylist(),
                table["data/file_index"].to_pylist(),
                strict=True,
            )
            if episodes is None or int(e) in episodes
        }
    return sorted((int(c), int(f)) for c, f in found)


def produced(reconstruction: Path) -> set[int]:
    """The episodes the reconstruction's shards hold (the export index `context` wrote)."""

    return {int(e) for e in pq.read_table(reconstruction / INDEX)["episode"].to_pylist()}


class _Meta:
    """The delivered `meta/episodes` rows (every column, delivered types) per data file, read
    one delivered `meta/episodes` file at a time (the last one kept)."""

    def __init__(self, root: Path) -> None:
        self.files: dict[tuple[int, int], list[Path]] = {}
        for path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
            keys = pq.read_table(path, columns=["data/chunk_index", "data/file_index"])
            pairs = zip(
                keys["data/chunk_index"].to_pylist(),
                keys["data/file_index"].to_pylist(),
                strict=True,
            )
            for pair in {(int(c), int(f)) for c, f in pairs}:
                self.files.setdefault(pair, []).append(path)
        self._last: tuple[Path, pa.Table] | None = None

    def rows(self, chunk: int, file: int) -> pa.Table:
        tables = []
        for path in self.files[(chunk, file)]:
            if self._last is None or self._last[0] != path:
                self._last = (path, pq.read_table(path))
            table = self._last[1]
            mask = (np.asarray(table["data/chunk_index"]) == chunk) & (
                np.asarray(table["data/file_index"]) == file
            )
            tables.append(table.filter(pa.array(mask)))
        return pa.concat_tables(tables)


@dataclass(frozen=True)
class Renumbering:
    """Delivered -> exported numbers when the priors exclude episodes: an episode moves down by
    the excluded episodes before it, a frame's global `index` by their frames."""

    excluded: np.ndarray  # sorted delivered episode indices left out
    frames_before: np.ndarray  # [len(excluded) + 1]: frames of excluded[:k]
    total_frames: int  # delivered frames left out

    @classmethod
    def of(cls, root: Path) -> Renumbering:
        from r4r.data.lerobot import excluded_episodes

        excluded = np.array(sorted(excluded_episodes(root)), np.int64)
        lengths: dict[int, int] = {}
        if len(excluded):
            wanted = pa.array(excluded)
            for path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
                table = pq.read_table(path, columns=["episode_index", "length"])
                hit = table.filter(pa.compute.is_in(table["episode_index"], value_set=wanted))
                lengths |= dict(
                    zip(hit["episode_index"].to_pylist(), hit["length"].to_pylist(), strict=True)
                )
        from r4r.source_view import removed

        # a view of a published root: the episodes its export removed are not in its tables
        lengths = {e: n for e, (n, _) in removed(root).items()} | lengths
        sizes = np.array([int(lengths[int(x)]) for x in excluded], np.int64)
        before = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        return cls(excluded, before, int(before[-1]))

    def __bool__(self) -> bool:
        return bool(len(self.excluded))

    def is_excluded(self, episode: int) -> bool:
        k = int(np.searchsorted(self.excluded, episode))
        return k < len(self.excluded) and int(self.excluded[k]) == episode

    def episode(self, episode: int) -> int:
        return episode - int(np.searchsorted(self.excluded, episode))

    def frame_shift(self, episode: int) -> int:
        return int(self.frames_before[int(np.searchsorted(self.excluded, episode))])


def _replace(table: pa.Table, name: str, values: np.ndarray) -> pa.Table:
    """`table` with column `name` (if present) replaced by `values`, in its own type."""

    if name not in table.column_names:
        return table
    k = table.column_names.index(name)
    return table.set_column(k, name, pa.array(values).cast(table.schema.field(name).type))


def _renumbered_rows(table: pa.Table, numbers: Renumbering) -> pa.Table:
    """Data rows of one episode, or `meta/episodes` rows, in the exported numbering."""

    old = table["episode_index"].to_numpy().astype(np.int64)
    new = np.array([numbers.episode(int(x)) for x in old], np.int64)
    shift = np.array([numbers.frame_shift(int(x)) for x in old], np.int64)
    table = _replace(table, "episode_index", new)
    for name in ("index", "dataset_from_index", "dataset_to_index"):
        if name in table.column_names:
            table = _replace(table, name, table[name].to_numpy().astype(np.int64) - shift)
    return table


def part_name(chunk: int, file: int) -> str:
    return f"episodes-{chunk:03d}-{file:03d}"


def export_file(
    state: State,
    chunk: int,
    file: int,
    meta: pa.Table,
    dest: Path,
    refuse: dict[int, str] | None = None,
) -> JsonObject:
    """One delivered data file with r4r's columns, its episodes' rows, both replayed back. An
    episode the written file does not replay within tolerance (`replay_excess`) is refused
    (written NaN with the reason) and the file written again; `refuse`: those episodes."""

    root, info, config = state.root, state.info, MergeConfig()
    relative = info["data_path"].format(chunk_index=chunk, file_index=file)
    source = pq.read_table(data_file(root, relative))
    order = source["episode_index"].to_numpy()
    cuts = np.flatnonzero(np.diff(order)) + 1
    starts = [0, *cuts.tolist()]
    stops = [*cuts.tolist(), len(order)]
    spans = {int(order[a]): (a, b) for a, b in zip(starts, stops, strict=True)}
    if len(spans) != len(starts):
        raise ValueError(f"{relative}: an episode's rows are not contiguous")
    default = next(iter(state.models.values()))
    # The delivered rows of the file's episodes, in the file's order
    where = {int(e): k for k, e in enumerate(meta["episode_index"].to_pylist())}
    if set(where) != set(spans):
        raise ValueError(f"{relative}: episodes differ from meta/episodes")
    numbers = state.renumbering
    kept = [a for a in starts if not numbers.is_excluded(int(order[a]))]
    meta = meta.take(pa.array([where[int(order[a])] for a in kept], pa.int64()))
    extra, worst, counts = [], (0.0, 0.0), {"episodes": 0, "failed": 0, "not_produced": 0}
    counts["excluded"] = len(starts) - len(kept)
    out = dest / relative
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f".{out.name}.partial")
    writer = None
    for row in meta.to_pylist():
        number = int(row["episode_index"])
        start, stop = spans[number]
        count = stop - start
        if count != int(row["length"]):
            raise ValueError(f"episode {number}: {count} rows, length {row['length']}")
        base = source.slice(start, count)
        if _root(root).priors.timestamps_from_frame_index and "timestamp" in base.column_names:
            frames = base["frame_index"].to_numpy().astype(np.float64)
            base = _replace(base, "timestamp", frames / float(info["fps"]))
        if numbers:
            base = _renumbered_rows(base, numbers)
        group, shard = state.shard_of.get(number, (None, None))
        record: JsonObject = not_produced(number)
        ours = None
        if shard is not None:
            records, rows = state.shard(shard)
            record = dict(records[number])
            ours = rows.get(number)
        model = state.models.get(group, default)
        named = group if group in state.robot_json["groups"] else None
        robot = replay.description(state.robot_json, named)
        values: dict[str, np.ndarray] = {}
        refused = None if refuse is None else refuse.get(number)
        if refused is None and "error" not in record and ours is not None:
            try:
                frames = ours["frame_index"].to_numpy()
                if not np.array_equal(frames, np.arange(count)):
                    raise ValueError(f"frames {len(frames)} of {count}")
                side = _side_values(root, model, number, count)
                record = record | integrity_gripper(state.checks.get(number))
                values, params, check = _published(
                    root, model, robot, record, base, ours, state.layouts[group], side
                )
                if check[0] > config.check_m or check[1] > config.check_rad:
                    raise ValueError(
                        f"replay differs from r4r by {check[0]:.3g} m / {check[1]:.3g} rad"
                    )
                worst = (max(worst[0], check[0]), max(worst[1], check[1]))
            except Exception as error:  # one episode must not stop its root: NaN, with why
                refused = f"export refused: {type(error).__name__}: {error}"[:300]
                values = {}
        if refused is not None:
            record = {k: v for k, v in record.items() if k != "replay"} | {"error": refused}
            counts.setdefault("refused", []).append(number)  # type: ignore[union-attr]
        if not values:
            params = _nan_params(model, robot)
            counts["not_produced" if record.get("route") == NOT_PRODUCED else "failed"] += 1
        stats: dict[str, object] = {}
        table = base
        for name, f in state.features.items():
            value = values.get(name)
            if value is None:  # failed, or a feature of another group's robot
                value = np.full((count, *f["shape"]), np.nan)
            value = np.asarray(value, np.float64).reshape(count, *f["shape"])
            table = _set(table, name, _column(value, list(f["shape"])))
            stats |= {f"stats/{name}/{k}": v for k, v in _stats(value).items()}
        if _root(root).priors.timestamps_from_frame_index:  # the rewritten timestamps' own
            column = np.asarray(table["timestamp"].to_numpy(), np.float64).reshape(count, 1)
            stats |= {f"stats/timestamp/{k}": v for k, v in _stats(column).items()}
        if writer is None:
            writer = pq.ParquetWriter(partial, table.schema)
        writer.write_table(table, row_group_size=max(table.num_rows, 1))
        extra.append(
            stats
            | {"r4r/group": named}
            | _quality(
                record,
                number,
                state.checks.get(number),
                state.verdicts.get(number),
                model,
                gripper_checked(root),
                None if state.gripper_views is None else state.gripper_views.get(number, {}),
            )
            | params
        )
        counts["episodes"] += 1
    parts = dest / PARTS
    parts.mkdir(parents=True, exist_ok=True)
    name = part_name(chunk, file)
    if writer is None:  # every episode of the file excluded: no data file, no rows
        summary = counts | {"file": relative, "empty": True, "check_m": 0.0, "check_rad": 0.0,
                            "replay_m": 0.0, "replay_rad": 0.0, "replay_excess": 0.0}  # fmt: skip
        (parts / f"{name}.json").write_text(json.dumps(summary) + "\n")
        return summary
    writer.close()
    rows_table = _renumbered_rows(meta, numbers) if numbers else meta
    added = pa.Table.from_pylist(extra)
    for column in added.column_names:
        rows_table = _set(rows_table, column, added[column])
    pq.write_table(rows_table, parts / f".{name}.parquet.partial")
    replayed, bad, excess = _replay_back(state, partial, parts / f".{name}.parquet.partial")
    if numbers:  # back to the delivered numbers the records use
        delivered = {numbers.episode(int(e)): int(e) for e in meta["episode_index"].to_pylist()}
        bad = {delivered[e]: why for e, why in bad.items()}
    if bad:  # those episodes only: NaN with the reason, the file written again
        if refuse and set(bad) <= set(refuse):
            raise ValueError(f"{relative}: refused episodes {sorted(bad)} still replay off")
        reasons = {
            e: f"export refused: written file replays off: {why}"[:300] for e, why in bad.items()
        }
        return export_file(state, chunk, file, meta, dest, (refuse or {}) | reasons)
    partial.rename(out)
    (parts / f".{name}.parquet.partial").rename(parts / f"{name}.parquet")
    drop_made(root, relative)  # a view's delivered copy: the job's disk holds one at a time
    summary = counts | {
        "file": relative,
        "check_m": worst[0],
        "check_rad": worst[1],
        "replay_m": replayed[0],
        "replay_rad": replayed[1],
        "replay_excess": excess,
    }
    (parts / f"{name}.json").write_text(json.dumps(summary) + "\n")
    return summary


def replay_excess(
    computed: dict[str, np.ndarray], stored: dict[str, np.ndarray]
) -> tuple[float, float, float]:
    """The largest replay difference (m or unit, rad) of one episode and its largest ratio to
    the tolerance: max(`REPLAY_TOLERANCE`, `REPLAY_RELATIVE` × |stored|) per value (a pose's
    position by its norm per frame), `REPLAY_TOLERANCE` for rotations. Over 1: refused."""

    worst, excess = (0.0, 0.0), 0.0
    for name, value in computed.items():
        other = np.asarray(stored[name], np.float64).reshape(value.shape)
        if (np.isnan(value) != np.isnan(other)).any():
            return (math.inf, math.inf, math.inf)
        if name.endswith(".pose"):
            finite = np.isfinite(value).all(-1)
            a, b = value[finite], other[finite]
            dot = np.abs((a[:, 3:] * b[:, 3:]).sum(-1) / np.linalg.norm(b[:, 3:], axis=-1))
            angle = 2 * np.arccos(np.clip(dot, -1, 1))
            position = np.linalg.norm(a[:, :3] - b[:, :3], axis=-1)
            scale = np.maximum(
                REPLAY_TOLERANCE, REPLAY_RELATIVE * np.linalg.norm(b[:, :3], axis=-1)
            )
            d, r = float(position.max(initial=0)), float(angle.max(initial=0))
            excess = max(excess, float((position / scale).max(initial=0)), r / REPLAY_TOLERANCE)
        else:
            diff = np.abs(value - other)
            scale = np.maximum(REPLAY_TOLERANCE, REPLAY_RELATIVE * np.abs(other))
            d, r = float(np.nanmax(diff, initial=0)), 0.0
            excess = max(excess, float(np.nanmax(diff / scale, initial=0)))
        worst = (max(worst[0], d), max(worst[1], r))
    return (*worst, excess)


def _replay_back(
    state: State, data: Path, rows: Path
) -> tuple[tuple[float, float], dict[int, str], float]:
    """The written data file and `meta/episodes` rows replayed (`r4r.replay`, as
    `meta/robot/replay.py` reads them): the largest difference to the written values, and the
    episodes outside the tolerance (`replay_excess`) with their differences, and the largest
    ratio to the tolerance of the others (at most 1)."""

    table = pq.read_table(data)
    order = table["episode_index"].to_numpy()
    cuts = np.flatnonzero(np.diff(order)) + 1
    spans = {
        int(order[a]): (a, b)
        for a, b in zip([0, *cuts.tolist()], [*cuts.tolist(), len(order)], strict=True)
    }
    worst, bad, most = (0.0, 0.0), {}, 0.0
    for row in pq.read_table(rows).to_pylist():
        if row["r4r/route"] in ("failed", NOT_PRODUCED):  # NaN throughout
            continue
        robot = replay.description(state.robot_json, row.get("r4r/group"))
        urdf = state.urdf(robot["urdf"])
        number = int(row["episode_index"])
        a, b = spans[number]
        mine = table.slice(a, b - a)
        columns = {n: _array(mine[n], mine.num_rows) for n in replay.inputs(robot)}
        values = replay.episode_values(robot, row, columns, urdf)
        stored = {n: _array(mine[n], mine.num_rows) for n in values}
        d, r, excess = replay_excess(values, stored)
        if excess > 1.0:
            bad[number] = f"{d:.3g} m / {r:.3g} rad"
        else:
            worst, most = (max(worst[0], d), max(worst[1], r)), max(most, excess)
    return worst, bad, most


_STATE: tuple[State, _Meta] | None = None


def _init(root: str, reconstruction: str, files: list[tuple[int, int]] | None = None) -> None:
    """A worker's state: with `files`, only their episodes' checks, verdicts and shards."""

    global _STATE
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    meta = _Meta(Path(root))
    episodes = None
    if files is not None:
        episodes = set()
        for c, f in files:
            episodes |= {int(e) for e in meta.rows(c, f)["episode_index"].to_pylist()}
    _STATE = (State(Path(root), Path(reconstruction), episodes=episodes), meta)


def _work(item: tuple[int, int, str]) -> JsonObject:
    chunk, file, dest = item
    assert _STATE is not None
    state, meta = _STATE
    return export_file(state, chunk, file, meta.rows(chunk, file), Path(dest))


def _group(args: tuple[str, str, list[tuple[int, int]], str]) -> list[JsonObject]:
    """One worker's files, in order (its state holds only their episodes)."""

    root, reconstruction, files, dest = args
    _init(root, reconstruction, files)
    out = []
    for c, f in files:
        done = _work((c, f, dest))
        print(json.dumps(done), flush=True)
        out.append(done)
    return out


def export_files(
    root: Path,
    reconstruction: Path,
    dest: Path,
    part: str = "0/1",
    workers: int = 1,
    produced_only: bool = False,
) -> list[JsonObject]:
    """This part's data files (module doc), split over `workers` processes in contiguous
    groups (each loads only its episodes' checks and shards); done files skipped.
    `produced_only`: only the data files holding a produced episode (a pilot's export: its
    other episodes `not_produced`; no `assemble` over the root follows)."""

    i, n = (int(v) for v in part.split("/"))
    files = data_files(root, produced(reconstruction) if produced_only else None)[i::n]
    todo = [(c, f) for c, f in files if not (dest / PARTS / f"{part_name(c, f)}.json").exists()]
    print(f"part {part}: {len(files)} data files, {len(todo)} to export", flush=True)
    if not todo:
        return []
    workers = max(1, min(workers, len(todo)))
    size = math.ceil(len(todo) / workers)
    groups = [todo[k * size : (k + 1) * size] for k in range(workers)]
    jobs = [(str(root), str(reconstruction), g, str(dest)) for g in groups if g]
    if len(jobs) == 1:
        return _group(jobs[0])
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    out = []
    with ProcessPoolExecutor(len(jobs), mp_context=mp.get_context("spawn")) as pool:
        for found in pool.map(_group, jobs):
            out += found
    return out


# -- 3. assemble -------------------------------------------------------------------------


class _Stats:
    """LeRobot's statistics of a feature over many episodes from each episode's own (count-
    weighted mean and pooled variance; min, max; quantiles as the count-weighted mean of the
    episodes' quantiles, as LeRobot aggregates them)."""

    def __init__(self) -> None:
        self.count = 0.0
        self.sums: dict[str, np.ndarray] = {}
        self.low: np.ndarray | None = None
        self.high: np.ndarray | None = None

    def add(self, stats: dict[str, object]) -> None:
        count = float((stats.get("count") or [0])[0])
        if count <= 0:
            return
        mean = np.asarray(stats["mean"], np.float64)
        std = np.asarray(stats["std"], np.float64)
        if not (np.isfinite(mean).all() and np.isfinite(std).all()):
            return  # a feature NaN in part of its components: left out
        self.count += count
        add = {"mean": mean * count, "square": (std**2 + mean**2) * count}
        for q in QUANTILES:
            key = f"q{round(q * 100):02d}"
            add[key] = np.asarray(stats[key], np.float64) * count
        for k, v in add.items():
            self.sums[k] = self.sums.get(k, 0.0) + v
        low, high = np.asarray(stats["min"], np.float64), np.asarray(stats["max"], np.float64)
        self.low = low if self.low is None else np.fmin(self.low, low)
        self.high = high if self.high is None else np.fmax(self.high, high)

    def result(self) -> dict[str, list] | None:
        if not self.count:
            return None
        mean = self.sums["mean"] / self.count
        std = np.sqrt(np.maximum(self.sums["square"] / self.count - mean**2, 0.0))
        out = {"min": self.low, "max": self.high, "mean": mean, "std": std}
        for q in QUANTILES:
            key = f"q{round(q * 100):02d}"
            out[key] = self.sums[key] / self.count
        result = {k: _nulls(np.asarray(v)) for k, v in out.items()}
        result["count"] = [int(self.count)]
        return result


def assemble(root: Path, reconstruction: Path, dest: Path) -> JsonObject:
    """`meta/` of the export (module doc) from the parts `files` wrote."""

    parts_dir = dest / PARTS
    files = data_files(root)
    missing = [f for f in files if not (parts_dir / f"{part_name(*f)}.json").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(files)} data files not exported: {missing[:5]}")
    state = State(root, reconstruction, robot_dir=dest, episodes=set())
    summaries = [json.loads((parts_dir / f"{part_name(*f)}.json").read_text()) for f in files]
    fragments = [
        parts_dir / f"{part_name(*f)}.parquet"
        for f, s in zip(files, summaries, strict=True)
        if not s.get("empty")
    ]
    numbers = state.renumbering
    schema = pa.unify_schemas([pq.read_schema(p) for p in fragments], promote_options="permissive")
    schema = schema.remove_metadata()
    holder: dict[int, int] = {}
    for k, path in enumerate(fragments):
        for e in pq.read_table(path, columns=["episode_index"])["episode_index"].to_pylist():
            holder[int(e)] = k
    total = int(state.info["total_episodes"]) - len(numbers.excluded)
    if sorted(holder) != list(range(total)):
        raise SystemExit(f"{len(holder)} episodes exported of {total}")
    stats = {n: _Stats() for n in state.features}
    tally = _Tally(list(state.robot_json["cameras"]))
    excluded = {int(e) for e in numbers.excluded}
    # the cut video files' new timestamps (`export videos`), and the data files laid out
    moved = export_layout.video_timestamps(root, dest, excluded) if numbers else {}
    pieces = export_layout.relayout_data(dest, state.info, total)
    if export_layout.relayout_shard():  # its share of the pieces staged: the rest is the final job's
        print(f"relayout shard {export_layout.relayout_shard()}: done", flush=True)
        return {}
    cache: OrderedDict[int, pa.Table] = OrderedDict()
    for source in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        wanted = pq.read_table(source, columns=["episode_index"])["episode_index"].to_numpy()
        kept = [int(x) for x in wanted if not numbers.is_excluded(int(x))]
        if numbers:
            wanted = np.array([numbers.episode(x) for x in kept], np.int64)
            if not len(wanted):
                continue
        tables = []
        for k in sorted({holder[int(e)] for e in wanted}):
            if k not in cache:
                cache[k] = pq.read_table(fragments[k])
                while len(cache) > 8:
                    cache.popitem(last=False)
            t = cache[k]
            tables.append(t.filter(pa.array(np.isin(t["episode_index"].to_numpy(), wanted))))
        table = pa.concat_tables([_cast(t, schema) for t in tables]).sort_by(
            [("episode_index", "ascending")]
        )
        if table["episode_index"].to_pylist() != wanted.tolist():
            raise SystemExit(f"{source.name}: episodes differ from the delivered file")
        table = export_layout.with_data_files(table, pieces)
        if moved:
            table = export_layout.with_video_timestamps(table, moved, kept)
        relative = source.relative_to(root)
        (dest / relative).parent.mkdir(parents=True, exist_ok=True)
        episodes_parquet.write(table, dest / relative)
        for name, s in stats.items():
            columns = [c for c in table.column_names if c.startswith(f"stats/{name}/")]
            block = table.select(columns).to_pylist()
            for row in block:
                s.add({c.split("/")[-1]: v for c, v in row.items()})
        tally.add(table)
    features = _features(state.info, state.layout)
    failed = sum(s["failed"] for s in summaries)
    unproduced = sum(s.get("not_produced", 0) for s in summaries)
    refused = sorted(e for s in summaries for e in s.get("refused", []))
    checked = (max(s["check_m"] for s in summaries), max(s["check_rad"] for s in summaries))
    provenance = _provenance(root, total, failed, checked)
    provenance["commit"] = os.environ.get("R4R_COMMIT") or provenance["commit"]
    provenance["replay"] = {
        "m": max(s["replay_m"] for s in summaries),
        "rad": max(s["replay_rad"] for s in summaries),
        # largest ratio to the float32-aware tolerance (`replay_excess`): at most 1
        "excess": max(s.get("replay_excess", 0.0) for s in summaries),
    }
    directories = [reconstruction / p["directory"] for p in state.context["parts"]]
    if (sample := summary_of(directories)) is not None:
        provenance["gripper_view"] = sample
    info = {k: v for k, v in state.info.items() if k != "features"}
    if numbers:  # the delivered episodes the priors exclude are left out (module doc)
        from r4r.data.lerobot import _root

        rule = _root(root).priors.exclude or {}
        provenance["excluded"] = {
            "episodes": len(numbers.excluded),
            "frames": numbers.total_frames,
            "rule": _excluded_rule(rule, numbers.excluded),
        }
        provenance["removed"] = _removed(root, dest, numbers, str(rule.get("notes") or ""))
        info["total_episodes"] = total
        info["total_frames"] = int(info.get("total_frames", 0)) - numbers.total_frames
        info["splits"] = {"train": f"0:{total}"}
    cut_parts = [json.loads(p.read_text()) for p in sorted(
        (parts_dir / export_layout.VIDEO_PARTS).glob("*/*.json"))] if numbers else []  # fmt: skip
    provenance["layout"] = {
        "data_files": len(pieces),
        "data_files_cut": sum(not p.whole for p in pieces),
        "videos_cut": sum(not v["dropped"] for v in cut_parts),
        "videos_stream_copied": sum(v.get("method") == "copy" for v in cut_parts),
        "videos_reencoded": sum(v.get("method") == "reencode" for v in cut_parts),
        "videos_dropped": sum(bool(v["dropped"]) for v in cut_parts),
        # kept episodes whose delivered video decodes corrupt (a source fault to remove)
        "source_corrupt_episodes": sorted(
            {int(e) for v in cut_parts for e in v.get("source_corrupt", {})}
        ),
        # re-encodes accepted at the byte budget under the floor rule (video_cut module doc):
        # each file's worst and median sampled PSNR, for the audit (coordinator 2026-11-24)
        "videos_at_budget": [
            {"path": v.get("path"), "psnr_min": round(float(v["psnr_min"]), 2),
             "psnr_median": round(float(v["psnr_median"]), 2)}
            for v in cut_parts
            if (v.get("settings") or {}).get("at_budget") and "psnr_min" in v
        ],
    }
    from r4r.data.priors import load_priors

    from r4r.source_view import is_view

    from r4r.export_layout import rb_swap

    priors = load_priors(root)
    if is_view(root):  # read from the published root on main (`r4r.source_view`)
        provenance["source"] = "main"
        if priors.video_rb_swap:  # main's orientation as the cut found it
            provenance["video_rb_main"] = priors.video_rb_main
    if rb_swap(root, priors, cutting=any(not v["dropped"] for v in cut_parts)):  # colour fix doc
        provenance["video_rb_swap"] = True
    info |= {"features": features, "r4r": provenance}
    (dest / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    delivered = root / "meta" / "stats.json"
    out_stats = json.loads(delivered.read_text()) if delivered.exists() else {}
    out_stats = {k: v for k, v in out_stats.items() if k in features}
    for name, s in stats.items():
        found = s.result()
        if found is not None:
            out_stats[name] = found
    (dest / "meta" / "stats.json").write_text(json.dumps(out_stats) + "\n")
    # the delivered meta files this export changes, as delivered: a later run reads this
    # export as its source (`r4r.source_view`)
    source_files(root, dest)
    _sidecars(root, dest, numbers)
    cut_files = {v["path"] for v in cut_parts if not v["dropped"]}
    layout = export_layout.check_layout(dest, state.info, cut_files)
    stale = export_layout.stale_paths(root, dest, state.info)
    (parts_dir / "stale.json").write_text(json.dumps(stale) + "\n")
    _write_card(parts_dir, provenance, state.robot_json)
    if "removed" in provenance:
        card = parts_dir / "README.md"
        card.write_text(
            removed.upsert_section(card.read_text(), removed.card_section(provenance["removed"]))
        )
    summary = {
        "dataset": state.context["dataset"],
        "episodes": total,
        "failed": failed,
        # episodes no shard holds (a partial export): NaN, `r4r/route` `not_produced`, not
        # valid; left out of `failed` and of the valid shares
        "not_produced": unproduced,
        # reconstructed episodes the export wrote NaN (replay off the reconstruction, or an
        # error): the reason is in each one's `r4r/error`
        "refused": len(refused),
        "refused_episodes": refused[:200],
        "frames": int(state.info.get("total_frames", 0)) - numbers.total_frames,
        "excluded": len(numbers.excluded),
        "check": {"m": checked[0], "rad": checked[1]},
        "replay": provenance["replay"],
        "commit": provenance["commit"],
        "layout": layout | provenance["layout"] | {"stale_files": len(stale)},
    } | tally.result()
    (parts_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary), flush=True)
    return summary


def _sidecars(root: Path, dest: Path, numbers: Renumbering) -> None:
    """Other teams' sidecars on main (`r4r.sidecars`: SigLIP2 `embeddings/`) renumbered with
    the episodes, the removed ones' rows dropped, into `dest` and listed in
    `.parts/sidecars.json` for the push; only for an export read from main (a view), whose
    published numbers the sidecars use, and only when a number changes."""

    from r4r import sidecars
    from r4r.source_view import MARKER, is_view

    if not is_view(root):
        return
    main = Path(json.loads((root / MARKER).read_text())["main"])
    if not sidecars.sidecar_files(main):
        return
    table = pa.concat_tables(
        [
            pq.read_table(p, columns=["episode_index", "r4r/source_episode_index"])
            for p in sorted((main / "meta" / "episodes").glob("*/*.parquet"))
        ]  # fmt: skip
    )
    published = table["episode_index"].to_numpy().astype(np.int64)
    delivered = table["r4r/source_episode_index"].to_numpy().astype(np.int64)
    kept = np.array([not numbers.is_excluded(int(d)) for d in delivered], bool)
    new = np.array([numbers.episode(int(d)) for d in delivered[kept]], np.int64)
    old = published[kept]
    order = np.argsort(old)
    if len(old) == len(published) and np.array_equal(old[order], new[order]):
        return  # nothing renumbered: the sidecars on main stay valid as they are
    written = sidecars.remap_tree(main, dest, old[order], new[order])
    (dest / sidecars.LIST).write_text(json.dumps(written) + "\n")


def _excluded_rule(rule: dict, excluded: np.ndarray) -> dict:
    """The priors' exclusion rule expressed in the published dataset's columns: a rule on
    delivered `episode_index` (or an empty rule on a source view whose earlier export removed
    episodes) names `r4r/source_episode_index` with the actually excluded delivered indices,
    never published `episode_index` (which is renumbered and collides with kept episodes)."""

    column = rule.get("column")
    values = rule.get("values")
    if column == "episode_index" or (column is None and len(excluded)):
        column = "r4r/source_episode_index"
        values = [int(e) for e in excluded]
    return {"column": column, "values": values, "notes": rule.get("notes")}


def _removed(root: Path, dest: Path, numbers: Renumbering, notes: str) -> JsonObject:
    """`meta/r4r_removed_episodes.parquet` (`r4r.removed`): the excluded delivered episodes with
    their classes; returns its summary (`meta/info.json` `r4r.removed`)."""

    from r4r.data.lerobot import excluded_reasons

    reasons = excluded_reasons(root)
    sizes = np.diff(numbers.frames_before)
    lengths = {int(e): int(n) for e, n in zip(numbers.excluded, sizes, strict=True)}
    found = removed.table({e: reasons.get(e, "excluded") for e in lengths}, lengths, notes)
    (dest / removed.FILE).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(found, dest / removed.FILE)
    info = json.loads((root / "meta" / "info.json").read_text())
    return removed.summary(found, float(info["fps"]), int(info["total_episodes"]))


def _cast(table: pa.Table, schema: pa.Schema) -> pa.Table:
    """`table` with `schema`'s columns and types, column by column: a column already of its
    type is kept as is (pyarrow's table cast rebuilds a `list<null>` column with a child as long
    as the rows, not the elements, and its own validation then fails: Galbot lanes,
    2026-11-19); a `list<null>` column (no value in this fragment) cast to another list type is
    rebuilt from its values."""

    columns = []
    for field in schema:
        if field.name not in table.column_names:
            columns.append(pa.nulls(table.num_rows, field.type))
            continue
        column = table[field.name]
        if column.type == field.type:
            columns.append(column)
        elif _null_list(column.type):
            columns.append(pa.array(column.to_pylist(), field.type))
        else:
            columns.append(column.cast(field.type))
    return pa.Table.from_arrays(columns, schema=schema)


def _null_list(kind: pa.DataType) -> bool:
    return pa.types.is_list(kind) and pa.types.is_null(kind.value_type)


class _Tally:
    """Per-dataset quality shares (phase 4 of the production run): valid episodes, cameras
    `ok` / `flagged` / `unchecked` / `nan`, their reasons and the risk distribution."""

    BINS = (0.0, 0.05, 0.109, 0.2, 0.5, 1.0001)

    def __init__(self, cameras: list[str]) -> None:
        self.cameras = cameras
        self.n = 0
        self.valid = {"true": 0, "false": 0, "none": 0}
        self.routes: dict[str, int] = {}
        self.flagged_episodes = 0
        self.verdicts = {c: {} for c in cameras}
        self.reasons: dict[str, int] = {}
        self.risk = {c: [0] * (len(self.BINS) - 1) for c in cameras}
        self.uncalibrated = dict.fromkeys(cameras, 0)  # written NaN (`not calibrated`)
        self.faults: dict[str, int] = {}
        self.faulty_episodes = 0
        self.fault_checked = False

    def add(self, table: pa.Table) -> None:
        names = table.column_names
        valid = table["r4r/valid"].to_pylist()
        routes = table["r4r/route"].to_pylist()
        self.n += len(valid)
        for v, r in zip(valid, routes, strict=True):
            if r != NOT_PRODUCED:  # a partial export's shares are of the produced episodes
                self.valid["none" if v is None else str(bool(v)).lower()] += 1
        for r in routes:
            self.routes[str(r)] = self.routes.get(str(r), 0) + 1
        flagged = np.zeros(len(valid), bool)
        for cam in self.cameras:
            key = f"r4r/camera/{cam}/verdict"
            if key not in names:
                continue
            sources = table[f"r4r/camera/{cam}/source"].to_pylist()
            self.uncalibrated[cam] += sum(v == "not calibrated" for v in sources)
            verdicts = table[key].to_pylist()
            for v in verdicts:
                self.verdicts[cam][str(v)] = self.verdicts[cam].get(str(v), 0) + 1
            flagged |= np.array([v == "flagged" for v in verdicts])
            for reasons in table[f"r4r/camera/{cam}/reasons"].to_pylist():
                for r in reasons or []:
                    self.reasons[r] = self.reasons.get(r, 0) + 1
            risk = np.array(
                [math.nan if r is None else r for r in table[f"r4r/camera/{cam}/risk"].to_pylist()],
                np.float64,
            )
            hist, _ = np.histogram(risk[np.isfinite(risk)], bins=self.BINS)
            self.risk[cam] = [a + int(b) for a, b in zip(self.risk[cam], hist, strict=True)]
        self.flagged_episodes += int(flagged.sum())
        # recording faults of a hand's gripper channel (`r4r.checks.gripper`), when checked
        faulty = np.zeros(len(valid), bool)
        for name in [n for n in names if n.endswith("/gripper_fault")]:
            values = table[name].to_pylist()
            for v in values:
                if v:
                    key = f"{name.split('/')[2]}:{v}"
                    self.faults[key] = self.faults.get(key, 0) + 1
            faulty |= np.array([bool(v) for v in values])
            self.fault_checked = True
        self.faulty_episodes += int(faulty.sum())

    def result(self) -> JsonObject:
        n = max(self.n, 1)
        return {
            "valid": self.valid,
            "valid_share": round(self.valid["true"] / n, 4),
            "invalid_share": round(self.valid["false"] / n, 4),
            "routes": self.routes,
            "episodes_with_flagged_camera_share": round(self.flagged_episodes / n, 4),
            "verdicts": self.verdicts,
            "uncalibrated": self.uncalibrated,
            **(
                {
                    "gripper_faults": self.faults,
                    "gripper_fault_episode_share": round(self.faulty_episodes / n, 4),
                }
                if self.fault_checked
                else {}
            ),
            "reasons": self.reasons,
            "risk_bins": list(self.BINS),
            "risk": self.risk,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("context")
    p.add_argument("dataset")
    p.add_argument("reconstruction", type=Path)
    p = sub.add_parser("files")
    p.add_argument("dataset")
    p.add_argument("reconstruction", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--part", default="0/1")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--produced-only", action="store_true", help="only the data files of produced episodes"
    )
    p = sub.add_parser("videos")
    p.add_argument("dataset")
    p.add_argument("dest", type=Path)
    p.add_argument("--part", default="0/1")
    p.add_argument("--workers", type=int, default=1)
    p = sub.add_parser("assemble")
    p.add_argument("dataset")
    p.add_argument("reconstruction", type=Path)
    p.add_argument("dest", type=Path)
    args = parser.parse_args()
    from r4r.cli import dataset_root

    root = dataset_root(args.dataset)
    if args.command == "videos":
        from r4r.data.lerobot import excluded_episodes

        excluded = {int(e) for e in excluded_episodes(root)}
        export_layout.export_videos(root, args.dest, excluded, args.part, args.workers)
        return
    recon = _target_dir(args.reconstruction, root)
    if args.command == "context":
        print(json.dumps(context(root, recon))[:2000])
    elif args.command == "files":
        export_files(root, recon, args.dest, args.part, args.workers, args.produced_only)
    else:
        assemble(root, recon, args.dest)


def _target_dir(reconstruction: Path, root: Path) -> Path:
    """The reconstruction folder `_parts` reads (the `r4r produce` output root)."""

    return reconstruction


if __name__ == "__main__":
    main()
