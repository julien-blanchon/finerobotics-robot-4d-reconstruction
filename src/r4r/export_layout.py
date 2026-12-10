"""The files of an r4r/1 export in LeRobot v3's layout when episodes are removed or files grow
(`r4r.export`; docs/output-spec.md 'Removed episodes', 'File layout'):

- **videos** (`python -m r4r.export videos`): every delivered video file holding a removed
  episode is cut to its kept episodes (`r4r.video_cut`: stream copy on clean keyframes, else a
  re-encode with the source's settings, checked frame by frame) at its own path, its kept
  episodes' `from_timestamp` / `to_timestamp` restarting at 0; a file of removed episodes only
  is dropped. Files only shrink, so each stays under `video_files_size_in_mb` (checked), and
  their paths are kept, as LeRobot's own `delete_episodes` does.
- **data** (`relayout_data`, in `assemble`): the exported data files (one per delivered file,
  r4r's columns added, one row group per episode) cut at episode boundaries into files of at
  most `data_files_size_in_mb` (LeRobot's limit, MiB; an episode larger than it alone in its
  file), numbered in order from chunk 0 file 0 (`chunks_size` files per chunk), so a file's
  rows follow the global `index` and LeRobot's full load reads them in that order. A root whose
  files all fit and none is dropped keeps the delivered layout.
- **checks** (`check_layout`): every data file `meta/episodes` names is there and within the
  limit, no other data file; per video file, the episodes' ranges tile it from 0 with no gap
  (no footage outside an episode) and a cut file has exactly their frames.

What the Hub copy must lose (`stale_paths`): the delivered data, video and `meta/episodes`
files the export no longer names; `jupiter/hf/push.py` deletes them."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from r4r.video_cut import Segment, cut

if TYPE_CHECKING:
    from r4r.data.priors import JsonObject

PARTS = ".parts"
VIDEO_PARTS = "videos"
LAYOUT = "data-layout.json"
RELAID = "relaid"  # `.parts/relaid/data/`: an assemble job's new data files, staged in the
# bucket before they replace the exported ones (`jupiter/hf/job.py`), so a stopped copy loses
# no episode
EXPORTED = "exported"  # `.parts/exported/data/`: the files `export files` wrote, while relaid out
DATA_MARGIN = 0.95  # of the limit: a cut file's own footer and page index
TIMESTAMP_TOLERANCE = 1e-4  # s, between consecutive episodes of a video file


# -- videos ------------------------------------------------------------------------------


@dataclass(frozen=True)
class VideoFile:
    """A delivered video file holding a removed episode: the kept ones' segments, in file order."""

    key: str
    chunk: int
    file: int
    segments: tuple[Segment, ...]
    removed: tuple[int, ...]

    def relative(self, info: JsonObject) -> str:
        return str(info["video_path"]).format(
            video_key=self.key, chunk_index=self.chunk, file_index=self.file
        )

    def part(self) -> str:
        return f"{PARTS}/{VIDEO_PARTS}/{self.key}/chunk-{self.chunk:03d}-file-{self.file:03d}.json"


def video_keys(names: list[str]) -> list[str]:
    return sorted(
        {c.split("/")[1] for c in names if c.startswith("videos/") and c.endswith("/chunk_index")}
    )


def _removed_footage(
    columns: dict[str, list], gone: dict[int, tuple[int, str]], fps: float
) -> dict[tuple[str, int, int], set[int]]:
    """In a view of a published root, the video files that still hold footage of episodes an
    earlier push removed from `meta/episodes` without cutting the videos (pushes before the
    cut, abc-848x480): by key and file, the removed episodes placed there. A removed run
    between two kept episodes (delivered numbers) sits between them in one file (a gap), or
    at the end of the earlier one's file and the start of the later one's (its `from`); a run
    after the last kept episode at the end of its file; before the first, at its file's start."""

    out: dict[tuple[str, int, int], set[int]] = {}
    if not gone or not columns.get("episode_index"):
        return out
    missing = np.array(sorted(gone), np.int64)
    lengths = np.array([gone[int(e)][0] for e in missing], np.float64)
    episodes = np.asarray(columns["episode_index"], np.int64)
    order = np.argsort(episodes)
    tolerance = 0.5 / fps

    def between(a: int, b: float) -> tuple[list[int], float]:
        lo, hi = np.searchsorted(missing, a, "right"), np.searchsorted(missing, b, "left")
        return missing[lo:hi].tolist(), float(lengths[lo:hi].sum()) / fps

    for key in video_keys(list(columns)):
        chunk = np.asarray(columns[f"videos/{key}/chunk_index"], np.int64)
        file = np.asarray(columns[f"videos/{key}/file_index"], np.int64)
        start = np.asarray(columns[f"videos/{key}/from_timestamp"], np.float64)
        stop = np.asarray(columns[f"videos/{key}/to_timestamp"], np.float64)
        ends: dict[tuple[int, int], float] = {}  # each file's furthest kept end so far
        previous = None
        for i in order:
            here = (int(chunk[i]), int(file[i]))
            runs, seconds = between(-1 if previous is None else int(episodes[previous]),
                                    int(episodes[i]))  # fmt: skip
            if start[i] - ends.get(here, 0.0) > tolerance:  # a gap before it in its file
                out.setdefault((key, *here), set()).update(runs)
            if previous is not None and runs:
                there = (int(chunk[previous]), int(file[previous]))
                if there != here and seconds - start[i] > tolerance:  # the run's earlier part
                    out.setdefault((key, *there), set()).update(runs)
            ends[here] = max(ends.get(here, 0.0), float(stop[i]))
            previous = i
        tail, _ = between(int(episodes[previous]), np.inf)  # type: ignore[index]
        if tail:
            last = (int(chunk[previous]), int(file[previous]))  # type: ignore[index]
            out.setdefault((key, *last), set()).update(tail)
    return out


def touched_videos(root: Path, excluded: set[int]) -> list[VideoFile]:
    """Every delivered video file holding an `excluded` episode (module doc), by key and file;
    in a view, also those holding footage of episodes main's `meta/episodes` no longer lists
    (`_removed_footage`)."""

    from r4r.source_view import is_view, removed

    gone_before = removed(root) if is_view(root) else {}
    if not excluded and not gone_before:
        return []
    columns: dict[str, list] = {}
    for path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        names = pq.read_schema(path).names
        wanted = ["episode_index", "length"] + [
            f"videos/{k}/{x}"
            for k in video_keys(names)
            for x in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
        ]
        for name, values in pq.read_table(path, columns=wanted).to_pydict().items():
            columns.setdefault(name, []).extend(values)
    episodes = np.asarray(columns.get("episode_index", []), np.int64)
    gone = np.isin(episodes, np.fromiter(excluded, np.int64, len(excluded)))
    fps = float(json.loads((root / "meta" / "info.json").read_text())["fps"])
    earlier = _removed_footage(columns, gone_before, fps)
    out = []
    for key in video_keys(list(columns)):
        chunk = np.asarray(columns[f"videos/{key}/chunk_index"], np.int64)
        file = np.asarray(columns[f"videos/{key}/file_index"], np.int64)
        files = {(int(chunk[i]), int(file[i])) for i in np.flatnonzero(gone)}
        files |= {(c, f) for k, c, f in earlier if k == key}
        for c, f in sorted(files):
            rows = np.flatnonzero((chunk == c) & (file == f))
            kept = [
                Segment(
                    int(episodes[i]),
                    float(columns[f"videos/{key}/from_timestamp"][i]),
                    float(columns[f"videos/{key}/to_timestamp"][i]),
                    int(columns["length"][i]),
                )
                for i in rows
                if not gone[i]
            ]
            removed = tuple(sorted({int(episodes[i]) for i in rows if gone[i]}
                                   | earlier.get((key, c, f), set())))  # fmt: skip
            out.append(VideoFile(key, c, f, tuple(sorted(kept, key=lambda s: s.start)), removed))
    return out


def _cut_one(args: tuple[str, str, VideoFile, JsonObject, bool]) -> JsonObject:
    root, dest, video, info, swap = Path(args[0]), Path(args[1]), args[2], args[3], args[4]
    relative = video.relative(info)
    done: JsonObject = {"path": relative, "removed": list(video.removed)}
    if not video.segments:  # removed episodes only: the file is dropped
        done |= {"dropped": True, "episodes": {}}
    else:
        feature = info["features"].get(video.key, {})
        meta = feature.get("info") or {}
        depth = bool(meta.get("is_depth_map") or meta.get("video.is_depth_map"))
        limit = float(info.get("video_files_size_in_mb") or 200) * 2**20
        source_bytes = (root / relative).stat().st_size
        found = cut(
            root / relative,
            dest / relative,
            list(video.segments),
            float(info["fps"]),
            meta,
            swap=swap and not depth,  # RGB cameras only, as the colour fix
            budget=int(max(limit, source_bytes)),  # a re-encode's retries stay under it
        )
        if found["bytes"] > max(limit, found["source_bytes"]):
            raise ValueError(f"{relative}: {found['bytes']} bytes after the cut, over the limit")
        done |= {"dropped": False, "episodes": found.pop("timestamps")} | found
    part = dest / video.part()
    part.parent.mkdir(parents=True, exist_ok=True)
    partial = part.with_name(f".{part.name}.partial")
    partial.write_text(json.dumps(done) + "\n")
    partial.replace(part)
    return done


def rb_swap(root: Path, priors: object, cutting: bool = True) -> bool:
    """Whether the files an export cuts are swapped red/blue (docs/video-color-fix.md): from
    the delivery, when its priors say it stores BGR (`video_rb_swap`); from a view of main
    (`r4r.source_view`), when main's videos are still BGR (`video_rb_main` "bgr"; "rgb": the
    colour pass recoloured them). A view of a BGR-flagged root whose main state the priors do
    not give stops the export when it cuts a file."""

    from r4r.source_view import is_view

    if not priors.video_rb_swap:  # type: ignore[attr-defined]
        return False
    if not is_view(root):
        return True
    state = priors.video_rb_main  # type: ignore[attr-defined]
    if state not in ("rgb", "bgr") and cutting:
        raise SystemExit(
            f"{root}: video_rb_swap root read from main, but its priors do not say whether "
            "main's videos are recoloured: set `video_rb_main` to \"rgb\" or \"bgr\" "
            "(docs/video-color-fix.md)"
        )
    return state == "bgr"


def export_videos(
    root: Path, dest: Path, excluded: set[int], part: str = "0/1", workers: int = 1
) -> list[JsonObject]:
    """This part's touched video files (`touched_videos`[i::n]) cut into `dest` at their paths,
    each with `dest/.parts/videos/<key>/chunk-C-file-F.json` (its kept episodes' new timestamps,
    by delivered episode); done files skipped (resumable)."""

    i, n = (int(v) for v in part.split("/"))
    info = json.loads((root / "meta" / "info.json").read_text())
    mine = touched_videos(root, excluded)[i::n]
    todo = [v for v in mine if not (dest / v.part()).exists()]
    print(f"videos part {part}: {len(mine)} touched files, {len(todo)} to cut", flush=True)
    from r4r.data.priors import load_priors

    swap = rb_swap(root, load_priors(root), bool(todo))
    jobs = [(str(root), str(dest), v, info, swap) for v in todo]
    done, failed = [], []
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            try:
                done.append(_cut_one(job))
            except Exception as error:  # every file tried: one run names every fault
                failed.append((job[2], error))
    else:
        import multiprocessing as mp

        context = mp.get_context("spawn")
        with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=context) as pool:
            futures = [(job[2], pool.submit(_cut_one, job)) for job in jobs]
            for video, future in futures:
                try:
                    done.append(future.result())
                except Exception as error:
                    failed.append((video, error))
    if failed:
        lines = [f"{v.relative(info)}: {type(e).__name__}: {e}" for v, e in failed]
        episodes = sorted({x for _, e in failed for x in getattr(e, "episodes", [])})
        raise RuntimeError(
            f"{len(failed)} of {len(jobs)} video files not cut"
            + (f"; source faults in episodes {episodes}" if episodes else "")
            + ":\n" + "\n".join(lines)
        )
    return done


def video_timestamps(
    root: Path, dest: Path, excluded: set[int]
) -> dict[str, dict[int, tuple[float, float]]]:
    """Per video key, the new (from, to) of each kept delivered episode of a cut file; every
    touched file must have its part (`export_videos`)."""

    info = json.loads((root / "meta" / "info.json").read_text())
    out: dict[str, dict[int, tuple[float, float]]] = {}
    missing = []
    for video in touched_videos(root, excluded):
        part = dest / video.part()
        if not part.exists():
            missing.append(video.relative(info))
            continue
        done = json.loads(part.read_text())
        kept = {int(e): (float(a), float(b)) for e, (a, b) in done["episodes"].items()}
        if sorted(kept) != sorted(s.episode for s in video.segments):
            raise SystemExit(f"{video.relative(info)}: cut episodes differ from meta/episodes")
        out.setdefault(video.key, {}).update(kept)
    if missing:
        raise SystemExit(f"{len(missing)} video files not cut: {missing[:5]}")
    return out


def with_video_timestamps(
    table: pa.Table, timestamps: dict[str, dict[int, tuple[float, float]]], delivered: list[int]
) -> pa.Table:
    """`meta/episodes` rows (`delivered`: each row's delivered episode) with the cut files'
    episodes on their new timeline."""

    for key, moved in timestamps.items():
        for k, name in enumerate(("from_timestamp", "to_timestamp")):
            column = f"videos/{key}/{name}"
            if column not in table.column_names:
                continue
            values = table[column].to_pylist()
            values = [
                moved[e][k] if e in moved else v for e, v in zip(delivered, values, strict=True)
            ]
            at = table.column_names.index(column)
            table = table.set_column(at, column, pa.array(values, table.schema.field(column).type))
    return table


# -- data --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Piece:
    """A file of the final data layout: row groups [start, stop) of an exported data file."""

    source: str  # relative path the `files` stage wrote (`data_path` of the delivered file)
    start: int
    stop: int
    whole: bool  # every row group of the source
    chunk: int
    file: int
    first: int  # first and last exported episode
    last: int


_FOOTERS: dict[str, tuple[list[int], list[int]]] = {}  # a mount file's footer, read once


def _row_groups(path: Path) -> tuple[list[int], list[int]]:
    """Per row group of an exported data file (one per episode): compressed bytes, episode
    (read again when the bucket mount drops, `r4r.mountio`). A file on a mount is read once
    per process: the layout reads every footer at once (`_episode_units`) and the resume then
    checks each staged piece's (`_holds`), which read again one by one took hours
    (realomni-r2038-gf4-a1: 6,403 staged pieces, the job's 6 h ran out)."""

    from r4r.mountio import _target, remote, retry

    key = str(_target(path)) if remote(path) is not None else None
    if key is not None and key in _FOOTERS:
        return _FOOTERS[key]
    found = retry(_row_groups_once, path, what=f"footer {path.name}")
    if key is not None:
        _FOOTERS[key] = found
    return found


def _row_groups_once(path: Path) -> tuple[list[int], list[int]]:
    """A mount file's footer is read through the API (`r4r.mountio.open_read`), not FUSE."""

    from r4r.mountio import open_read

    with open_read(path) as handle:
        reader = pq.ParquetFile(handle)
        metadata = reader.metadata
        sizes = [
            sum(g.column(j).total_compressed_size for j in range(g.num_columns))
            for g in (metadata.row_group(i) for i in range(metadata.num_row_groups))
        ]
        column = reader.schema_arrow.get_field_index("episode_index")
        episodes = []
        for i in range(metadata.num_row_groups):
            stats = metadata.row_group(i).column(column).statistics
            if stats is None or not stats.has_min_max or stats.min != stats.max:
                table = reader.read_row_group(i, columns=["episode_index"])
                values = np.unique(table["episode_index"].to_numpy())
                if len(values) != 1:
                    raise ValueError(f"{path}: row group {i} holds {len(values)} episodes")
                episodes.append(int(values[0]))
            else:
                episodes.append(int(stats.min))
    return sizes, episodes


FOOTER_THREADS = 16  # footers read at once (through the API: ~1.4 s each, r1-pro's 4,840)


def _episode_units(base: Path) -> tuple[dict[int, tuple[str, int, int]], dict[str, int]]:
    """Every episode's row group in the data files under `base/data` (path, row group, bytes),
    the first file holding it in path order, and every file's row group count; a file whose
    footer does not read (a copy cut short) is left out."""

    units: dict[int, tuple[str, int, int]] = {}
    groups: dict[str, int] = {}
    found = sorted((base / "data").glob("*/*.parquet"))
    found += sorted((base / PARTS / RELAID / "data").glob("*/*.parquet"))
    from r4r.mountio import transient

    def footer(path: Path):  # noqa: ANN202
        try:
            sizes, episodes = _row_groups(path)  # retried on mount drops
        except Exception as error:
            if isinstance(error, OSError) and transient(error):
                raise  # the mount gone: never lay out without the file
            return None
        return sizes, episodes, path.stat().st_size

    with ThreadPoolExecutor(FOOTER_THREADS) as pool:
        read = list(pool.map(footer, found))
    for path, got in zip(found, read, strict=True):
        if got is None:
            continue
        sizes, episodes, size_on_disk = got
        scale = size_on_disk / max(sum(sizes), 1)
        name = str(path.relative_to(base))
        groups[name] = len(sizes)
        for k, (size, episode) in enumerate(zip(sizes, episodes, strict=True)):
            units.setdefault(episode, (name, k, round(size * max(scale, 1.0))))
    return units, groups


def data_layout(base: Path, info: JsonObject, episodes: int) -> list[Piece]:
    """The final data files (module doc) of episodes 0..`episodes`-1 from the data files under
    `base/data`, read for what they hold (the exported files, or an earlier layout's, or a mix
    of both left by a stopped run): runs of consecutive row groups of one file, each cut where
    its row groups pass the limit (sizes scaled to the file's bytes: the column chunks alone
    undercount a file by ~1 %, r1-lite file-040 105,551,333 bytes for 100 MiB), numbered in
    order."""

    limit = float(info.get("data_files_size_in_mb") or 100) * 2**20 * DATA_MARGIN
    per_chunk = int(info.get("chunks_size") or 1000)
    units, groups_of = _episode_units(base)
    missing = [e for e in range(episodes) if e not in units]
    if missing:  # lost to an earlier layout copied back in part: export the data files again
        raise SystemExit(
            f"data: {len(missing)} episodes in no data file (a stopped re-layout replaced their "
            f"exported files; run the post again): {missing[:5]}"
        )
    runs: list[list[int]] = []
    for e in range(episodes):
        name, k, _ = units[e]
        if runs and units[runs[-1][-1]][0] == name and units[runs[-1][-1]][1] == k - 1:
            runs[-1].append(e)
        else:
            runs.append([e])
    counts: dict[str, int] = {}
    for name, _, _ in units.values():
        counts[name] = counts.get(name, 0) + 1
    out, g = [], 0
    for run in runs:
        name = units[run[0]][0]
        groups, total = [[run[0]]], float(units[run[0]][2])
        for e in run[1:]:
            size = units[e][2]
            if total + size > limit:
                groups.append([])
                total = 0.0
            groups[-1].append(e)
            total += size
        for group in groups:
            a, b = units[group[0]][1], units[group[-1]][1] + 1
            whole = a == 0 and b == groups_of[name]
            out.append(Piece(name, a, b, whole, g // per_chunk, g % per_chunk, group[0], group[-1]))
            g += 1
    return out


def target(piece: Piece, info: JsonObject) -> str:
    return str(info["data_path"]).format(chunk_index=piece.chunk, file_index=piece.file)


def _link_target(path: Path) -> Path:
    """Where `path`'s links lead, read with `readlink` only (never a stat on the mount)."""

    from r4r.mountio import _target

    return _target(path)


def _write_piece(source: Path, out: Path, start: int, stop: int) -> None:
    """Row groups [start, stop) of `source` into `out` (via `.<name>.partial`), the source
    opened again on every attempt (`r4r.mountio.retry`)."""

    reader = pq.ParquetFile(source)
    partial = out.with_name(f".{out.name}.partial")
    with pq.ParquetWriter(partial, reader.schema_arrow) as writer:
        for k in range(start, stop):
            group = reader.read_row_group(k)
            writer.write_table(group, row_group_size=max(group.num_rows, 1))
    partial.replace(out)


def relayout_data(dest: Path, info: JsonObject, episodes: int) -> list[Piece]:
    """`dest/data/` in the final layout (`data_layout`), recorded in `.parts/data-layout.json`
    (a second call reads it back while its files are all there and within the limit, else lays
    out again from what is there); the files read are moved to `.parts/exported/` while the
    new ones are written, then removed. A root whose layout is the delivered one is left as it
    is."""

    from r4r.mountio import copy, read_copy, retry

    record = dest / PARTS / LAYOUT
    if record.exists():
        done = [Piece(**p) for p in json.loads(record.read_text())]
        limit = float(info.get("data_files_size_in_mb") or 100) * 2**20
        paths = [dest / target(p, info) for p in done]
        if all(p.exists() for p in paths) and not [
            p for p, path in zip(done, paths, strict=True)
            if (p.first != p.last and path.stat().st_size > limit)
            or _holds(path) != list(range(p.first, p.last + 1))
        ]:  # fmt: skip
            return done
        # an earlier layout left files over the limit (older sizing), missing (a run stopped
        # before copying them) or holding other episodes than it says (a bucket export whose
        # files at those names are of another layout: hifi-umi-2k rl6, pushed unloadable): laid
        # out again from what the files hold
        record.unlink()  # a link into the bucket export: replaced, not written through
    pieces = data_layout(dest, info, episodes)
    record.parent.mkdir(parents=True, exist_ok=True)
    if all(p.whole and target(p, info) == p.source for p in pieces):
        record.write_text(json.dumps([p.__dict__ for p in pieces]) + "\n")
        return pieces
    old = dest / PARTS / EXPORTED
    if not (old / "data").exists():
        old.mkdir(parents=True, exist_ok=True)
        (dest / "data").rename(old / "data")
    shutil.rmtree(dest / "data", ignore_errors=True)  # a relayout stopped half-way
    # each source read once through the API (`r4r.mountio.read_copy`), its pieces written,
    # then deleted: one source file at a time on the disk, not FUSE's copy of all of them
    held: list = [None, None, contextlib.ExitStack()]

    def local(source: Path) -> Path:
        if held[0] != source:
            held[2].close()
            held[2] = contextlib.ExitStack()
            held[0], held[1] = source, held[2].enter_context(read_copy(source))
        return held[1]

    try:
        _write_pieces(dest, info, pieces, old, local, copy, retry)
    finally:
        held[2].close()
    if relayout_shard():  # one of several jobs staging the pieces: the final assemble lays out
        return pieces
    record.write_text(json.dumps([p.__dict__ for p in pieces]) + "\n")
    shutil.rmtree(old)
    return pieces


def relayout_shard() -> tuple[int, int] | None:
    """`$R4R_RELAYOUT_SHARD` "k/n": this job writes and stages only pieces k, k+n, ... of the
    re-layout (`jupiter/hf/r4r_hf.py assemble --relayout-shards`), the final assemble then
    takes them all staged (realomni's 7,105 pieces: 6-10 h in one job)."""

    spec = os.environ.get("R4R_RELAYOUT_SHARD", "")
    if not spec:
        return None
    k, n = (int(v) for v in spec.split("/"))
    return k, n


def _write_pieces(dest, info, pieces, old, local, copy, retry) -> None:  # noqa: ANN001
    import time

    began, written, reused = time.time(), 0, 0
    shard = relayout_shard()
    for n, p in enumerate(pieces):
        if shard and n % shard[1] != shard[0]:
            continue
        if n and n % 200 == 0:
            print(f"layout: {n}/{len(pieces)} pieces ({written} written, {reused} staged reused), "
                  f"{time.time() - began:.0f} s", flush=True)  # fmt: skip
        out = dest / target(p, info)
        source = old / p.source if p.source.startswith("data/") else dest / p.source
        out.parent.mkdir(parents=True, exist_ok=True)
        if p.whole and target(p, info) == p.source and source.is_symlink():
            out.symlink_to(source.resolve())  # the same file at the same path (a linked export)
            continue
        # resumed: a file an earlier attempt wrote and staged (`RELAID`, streamed to the bucket
        # by `jupiter/hf/job.py`) holding this piece's episodes is taken as it is
        staged = dest / PARTS / RELAID / target(p, info)
        try:
            ready = staged.exists() and _holds(staged) == list(range(p.first, p.last + 1))
        except OSError:  # the bucket mount gone: written again
            ready = False
        if ready:
            out.symlink_to(_link_target(staged))
            reused += 1
            continue
        written += 1
        if p.whole:  # a finished file has its name only (`r4r.mountio.copy`, no sendfile)
            copy(local(source), out)
            continue
        retry(_write_piece, local(source), out, p.start, p.stop, what=f"piece {out.name}")


def with_data_files(table: pa.Table, pieces: list[Piece]) -> pa.Table:
    """`meta/episodes` rows (exported numbering) with each episode's final data file."""

    firsts = np.array([p.first for p in pieces], np.int64)
    if (np.diff(firsts) <= 0).any():
        raise ValueError("data files not in episode order")
    episodes = table["episode_index"].to_numpy().astype(np.int64)
    k = np.searchsorted(firsts, episodes, side="right") - 1
    if (k < 0).any() or any(episodes[i] > pieces[k[i]].last for i in range(len(k))):
        raise ValueError("an episode outside every data file")
    for name, values in (
        ("data/chunk_index", [pieces[j].chunk for j in k]),
        ("data/file_index", [pieces[j].file for j in k]),
    ):
        at = table.column_names.index(name)
        table = table.set_column(at, name, pa.array(values, table.schema.field(name).type))
    return table


# -- checks and stale files ---------------------------------------------------------------


def referenced(info: JsonObject, episodes: pa.Table) -> tuple[set[str], set[str]]:
    """The data and video files `meta/episodes` rows name (relative paths)."""

    data = {
        str(info["data_path"]).format(chunk_index=int(c), file_index=int(f))
        for c, f in zip(
            episodes["data/chunk_index"].to_pylist(),
            episodes["data/file_index"].to_pylist(),
            strict=True,
        )
    }
    videos = set()
    for key in video_keys(episodes.column_names):
        for c, f in zip(
            episodes[f"videos/{key}/chunk_index"].to_pylist(),
            episodes[f"videos/{key}/file_index"].to_pylist(),
            strict=True,
        ):
            videos.add(
                str(info["video_path"]).format(video_key=key, chunk_index=int(c), file_index=int(f))
            )
    return data, videos


def episodes_table(root: Path) -> pa.Table:
    """The `meta/episodes` columns the layout needs, every file of `root`."""

    tables = []
    for path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        names = pq.read_schema(path).names
        wanted = [
            c
            for c in names
            if c in ("episode_index", "length", "data/chunk_index", "data/file_index")
            or (c.startswith("videos/") and c.count("/") == 2)
        ]
        tables.append(pq.read_table(path, columns=wanted))
    return pa.concat_tables(tables, promote_options="permissive")


def tiling_gaps(info: JsonObject, episodes: pa.Table) -> dict[str, str]:
    """Video files (relative paths) whose episodes do not tile them from 0 (a gap is footage of
    no episode, an overlap two episodes sharing frames), with the first offence."""

    fps = float(info["fps"])
    lengths = episodes["length"].to_numpy()
    bad: dict[str, str] = {}
    for key in video_keys(episodes.column_names):
        c = episodes[f"videos/{key}/chunk_index"].to_numpy()
        f = episodes[f"videos/{key}/file_index"].to_numpy()
        a = episodes[f"videos/{key}/from_timestamp"].to_numpy().astype(np.float64)
        b = episodes[f"videos/{key}/to_timestamp"].to_numpy().astype(np.float64)
        order = np.lexsort((a, f, c))
        at, current = 0.0, None
        for i in order:
            if (c[i], f[i]) != current:
                current, at = (c[i], f[i]), 0.0
            name = str(info["video_path"]).format(
                video_key=key, chunk_index=int(c[i]), file_index=int(f[i])
            )
            if abs(a[i] - at) > max(TIMESTAMP_TOLERANCE, 0.5 / fps):
                bad.setdefault(name, f"episode at {a[i]:.4f} s, the previous ends {at:.4f} s")
            elif abs((b[i] - a[i]) * fps - lengths[i]) > 0.5:
                bad.setdefault(name, f"{b[i] - a[i]:.4f} s for {lengths[i]} frames")
            at = b[i]
    return bad


def _holds(path: Path) -> list[int]:
    """The episodes a data file holds, in order (its row groups' footers; [] if unreadable)."""

    from r4r.mountio import retry, transient

    try:
        return list(dict.fromkeys(_row_groups(path)[1]))  # retried on mount drops
    except ValueError:  # row groups mixing episodes (a delivered or LeRobot-written file)
        def column(source: Path) -> list[int]:
            values = pq.read_table(source, columns=["episode_index"])["episode_index"]
            return values.to_numpy().tolist()

        return list(dict.fromkeys(retry(column, Path(path), what=f"episodes {path.name}")))
    except Exception as error:  # truncated or not a parquet file
        if isinstance(error, OSError) and transient(error):
            raise  # the mount gone for good: not a verdict on the file
        return []


def data_mismatches(dest: Path, info: JsonObject) -> list[str]:
    """The data files `meta/episodes` names that do not hold exactly the episodes it puts in
    them (or are missing): what must never be pushed."""

    table = episodes_table(dest)
    named: dict[str, list[int]] = {}
    for e, c, f in zip(table["episode_index"].to_pylist(), table["data/chunk_index"].to_pylist(),
                       table["data/file_index"].to_pylist(), strict=True):  # fmt: skip
        name = str(info["data_path"]).format(chunk_index=int(c), file_index=int(f))
        named.setdefault(name, []).append(int(e))
    return [n for n, eps in sorted(named.items()) if _holds(dest / n) != sorted(eps)]


def check_layout(dest: Path, info: JsonObject, cut_files: set[str]) -> JsonObject:
    """The export's file layout (module doc), from its `meta/episodes` and files: raises when a
    data file is missing, unnamed or over the limit, or a video file the export cut
    (`cut_files`) is not tiled by its episodes; returns the counts (delivered files not tiled
    are counted, they are published as delivered)."""

    table = episodes_table(dest)
    data, videos = referenced(info, table)
    on_disk = {str(p.relative_to(dest)) for p in (dest / "data").glob("*/*.parquet")}
    # files no row names (a linked export's earlier layout) are not pushed (`push.py`): counted
    problems = [f"missing {p}" for p in sorted(data - on_disk)]
    limit = float(info.get("data_files_size_in_mb") or 100) * 2**20
    rows = table.select(["data/chunk_index", "data/file_index"]).to_pylist()
    per_file: dict[tuple[int, int], int] = {}
    for r in rows:
        key = (int(r["data/chunk_index"]), int(r["data/file_index"]))
        per_file[key] = per_file.get(key, 0) + 1
    named: dict[tuple[int, int], list[int]] = {}
    for e, r in zip(table["episode_index"].to_pylist(), rows, strict=True):
        named.setdefault((int(r["data/chunk_index"]), int(r["data/file_index"])), []).append(int(e))
    for (c, f), count in per_file.items():
        path = dest / str(info["data_path"]).format(chunk_index=c, file_index=f)
        if path.exists() and path.stat().st_size > limit and count > 1:
            problems.append(f"{path.relative_to(dest)}: {path.stat().st_size} bytes over the limit")
        # the file holds exactly the episodes `meta/episodes` puts in it (a name is not enough:
        # hifi-umi-2k rl6 pushed a re-laid meta over files of another layout)
        if path.exists() and _holds(path) != sorted(named[(c, f)]):
            problems.append(
                f"{path.relative_to(dest)}: holds other episodes than meta/episodes says"
            )
    gaps = tiling_gaps(info, table)
    problems += [f"{p}: {why}" for p, why in sorted(gaps.items()) if p in cut_files]
    if problems:
        raise SystemExit(f"layout: {len(problems)} problems: {problems[:5]}")
    return {
        "data_files": len(data),
        "data_files_unnamed": len(on_disk - data),
        "video_files": len(videos),
        "video_files_cut": len(cut_files),
        "delivered_video_files_not_tiled": len(gaps),
    }


# The root files r4r writes (`owned`) and those of them a push may delete (`deletable`):
# everything else under a root (other teams' sidecars such as `embeddings/`, the card, the
# delivered `provenance.json`) is never written or deleted by r4r
_DELETABLE = (
    re.compile(r"^data/chunk-\d+/file-\d+\.parquet$"),
    re.compile(r"^videos/[^/]+/chunk-\d+/file-\d+\.mp4$"),
    re.compile(r"^meta/episodes/chunk-\d+/file-\d+\.parquet$"),
)
_OWNED = (
    *_DELETABLE,
    re.compile(r"^meta/(info|stats|robot)\.json$"),
    re.compile(r"^meta/r4r_removed_episodes\.parquet$"),
    re.compile(r"^meta/robot/.+"),
    re.compile(r"^meta/r4r_source/.+"),
)


def owned(relative: str) -> bool:
    """Whether a push may write the root file `relative` (module doc)."""

    return any(p.match(relative) for p in _OWNED)


def deletable(relative: str) -> bool:
    """Whether a push may delete the root file `relative`: a data, video or `meta/episodes`
    file of the LeRobot layout, never another team's file (`embeddings/`...)."""

    return any(p.match(relative) for p in _DELETABLE)


def push_layout(
    info: JsonObject, episodes: pa.Table, final: dict[str, int]
) -> tuple[list[str], list[str]]:
    """The layout a push would leave on the Hub, checked before it commits (`jupiter/hf/push.py`;
    the post-check's `layout` block, from `meta/episodes` and file sizes only): `final` maps the
    root's data, video and `meta/episodes` files after the push to their bytes. Returns the
    files no row names (orphans: the push deletes those it may, `deletable`) and the problems
    that must stop it: a named file missing, a file of several episodes over LeRobot's limit,
    a video file whose episodes leave a gap (footage of no episode: hiw-500, droid,
    robointer-droid and robomind2 5b28 were pushed so on 2026-11-25)."""

    data, videos = referenced(info, episodes)
    meta = {p for p in final if p.startswith("meta/episodes/")}
    keep = data | videos | meta
    orphans = sorted(p for p in final if p not in keep)
    problems = [f"missing {p}" for p in sorted((data | videos) - set(final))]
    count: dict[str, int] = {}
    for c, f in zip(episodes["data/chunk_index"].to_pylist(),
                    episodes["data/file_index"].to_pylist(), strict=True):  # fmt: skip
        name = str(info["data_path"]).format(chunk_index=int(c), file_index=int(f))
        count[name] = count.get(name, 0) + 1
    for key in video_keys(episodes.column_names):
        for c, f in zip(episodes[f"videos/{key}/chunk_index"].to_pylist(),
                        episodes[f"videos/{key}/file_index"].to_pylist(), strict=True):  # fmt: skip
            name = str(info["video_path"]).format(video_key=key, chunk_index=int(c),
                                                  file_index=int(f))  # fmt: skip
            count[name] = count.get(name, 0) + 1
    limits = {"data": float(info.get("data_files_size_in_mb") or 100) * 2**20,
              "videos": float(info.get("video_files_size_in_mb") or 200) * 2**20}  # fmt: skip
    for name in sorted(data | videos):
        limit = limits[name.split("/")[0]]
        if final.get(name, 0) > limit and count.get(name, 0) > 1:  # one episode: the delivery's
            problems.append(f"{name}: {final[name]} bytes over the limit")
    gaps = tiling_gaps(info, episodes)
    problems += [f"{p}: {why}" for p, why in sorted(gaps.items()) if why.startswith("episode at")]
    return orphans, problems


def stale_paths(delivered: Path, dest: Path, info: JsonObject) -> list[str]:
    """The delivered root's data, video and `meta/episodes` files the export no longer names
    (relative paths): what the Hub copy must delete."""

    from r4r.source_view import is_view

    data, videos = referenced(info, episodes_table(dest))
    old_data, old_videos = referenced(
        json.loads((delivered / "meta" / "info.json").read_text()), episodes_table(delivered)
    )
    if is_view(delivered) and (delivered / "videos").exists():  # main's files no row names
        # (episodes an earlier push removed from `meta/episodes`, their files left)
        old_videos |= {str(p.relative_to(delivered)) for p in (delivered / "videos").rglob("*.mp4")}
    meta = {str(p.relative_to(dest)) for p in (dest / "meta" / "episodes").glob("*/*.parquet")}
    old_meta = {
        str(p.relative_to(delivered)) for p in (delivered / "meta" / "episodes").glob("*/*.parquet")
    }
    return sorted(p for p in (old_data - data) | (old_videos - videos) | (old_meta - meta)
                  if deletable(p))  # fmt: skip
