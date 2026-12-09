"""Remove a list of episodes from a published LeRobot v3 root on the Hub (with or without r4r's
columns), in place on `main`, without a produce or an export: the kept episodes' rows, frames
and values are unchanged, only renumbered.

    python -m r4r.remove_episodes REPO PATH LIST --work DIR [--numbering published|source]
        [--reason TEXT] [--workers N] [--commit] [--keep]

`LIST` is a parquet or CSV file with an episode column (`episode_index` in the root's current
numbering, or `source_episode_index` with `--numbering source`: the delivered number,
`r4r/source_episode_index`) and `fault_class` (optional: `evidence`). At main's revision R:

1. **numbers**: the kept episodes renumbered 0..K-1 in order, each frame's global `index` moved
   down by the removed frames before it (LeRobot finds an episode by its position);
2. **data**: every data file holding a removed episode or a renumbered one, rewritten at its
   own path (one row group per episode, the schema and its metadata kept); a file left empty
   is deleted. Files only shrink, so each stays within `data_files_size_in_mb`;
3. **videos**: every video file holding a removed episode cut to its kept episodes at its own
   path (`r4r.video_cut` through `r4r.export_layout`: stream copy on clean keyframes, else a
   re-encode with the source's settings, checked frame by frame), its kept episodes'
   timestamps restarting at 0; a file of removed episodes only is deleted;
4. **meta/episodes** at their paths, the removed rows dropped, `episode_index`,
   `dataset_from_index` / `dataset_to_index`, the per-episode `stats/episode_index/*` and
   `stats/index/*` renumbered, the cut files' timestamps moved; `r4r/source_episode_index`
   added (the number before this removal) when the root has none, kept when it has;
   `meta/info.json` totals and splits (`removed_episodes` summary; `r4r.removed` on an r4r
   export); `meta/stats.json` aggregated again from the kept episodes' statistics (features
   without per-episode statistics as they were);
5. **`meta/r4r_removed_episodes.parquet`** (`r4r.removed` columns, by delivered number,
   appended to the root's earlier removals, plus `published_episode_index`, `evidence`,
   `removed_at`, `revision_before`), the layout `r4r.source_view` reads;
6. **sidecars** (`embeddings/`, `r4r.sidecars`): rows of removed episodes dropped, the others
   renumbered, each model's `info.json` counts updated; only when the sidecars describe R's
   numbering (else it stops: `jupiter/hf/sidecar_remap.py` first);
7. **cards**: the root's README section "Removed episodes (r4r)" (when it has a card), the
   repo card's row and totals for the root and its "Removed episodes" table; the repo's
   `manifest.json` variant totals;
8. **gate** (`r4r.export_layout.push_layout` on the layout main will have) and one commit on
   `main` with `parent_commit=R` (fails, changing nothing, if main moved), a second one that
   sets the sidecars' `source_revision` to it; `v3.0` moved.

Bounded disk and Hub-job friendly: the Python Hub API only (no `hf` CLI, no mount), one source
file at a time per worker (downloaded, rewritten, pre-uploaded with `--commit`, deleted), reads
paced (`--pace`). Without `--commit` the outputs stay in `--work` (`--keep` implied) and the
gate runs: a dry run. Prints one JSON summary; `WORK/summary.json`."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from r4r import episodes_parquet, removed
from r4r.export_layout import VideoFile, _cut_one, push_layout, touched_videos

if TYPE_CHECKING:
    from collections.abc import Callable

KIND = "dataset"
SOURCE_COLUMN = "r4r/source_episode_index"
EXTRA = "removed_episodes"  # meta/info.json summary on a root that is not an r4r export
UPLOAD_FILES = 40
UPLOAD_BYTES = 4 * 2**30
CARD_HEADING = "## Removed episodes"
QUANTILES = ("q01", "q10", "q50", "q90", "q99")


# -- numbering ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Numbers:
    """Old (current) -> new numbers: an episode moves down by the removed episodes before it,
    a frame's `index` by their frames."""

    removed: np.ndarray  # sorted old episode indices removed
    frames_before: np.ndarray  # [len(removed) + 1]: frames of removed[:k]

    @classmethod
    def of(cls, removed_: list[int], lengths: dict[int, int]) -> Numbers:
        gone = np.array(sorted({int(e) for e in removed_}), np.int64)
        sizes = np.array([int(lengths[int(e)]) for e in gone], np.int64)
        return cls(gone, np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64))

    @property
    def frames(self) -> int:
        return int(self.frames_before[-1])

    def gone(self, episodes: np.ndarray) -> np.ndarray:
        if not len(self.removed):
            return np.zeros(len(episodes), bool)
        at = np.searchsorted(self.removed, episodes)
        return (at < len(self.removed)) & (
            self.removed[np.minimum(at, max(len(self.removed) - 1, 0))] == episodes
        )

    def episode(self, episodes: np.ndarray) -> np.ndarray:
        return episodes - np.searchsorted(self.removed, episodes)

    def shift(self, episodes: np.ndarray) -> np.ndarray:
        return self.frames_before[np.searchsorted(self.removed, episodes)]

    def first(self) -> int:
        return int(self.removed[0]) if len(self.removed) else 1 << 62


def _set(table: pa.Table, name: str, values: np.ndarray | list) -> pa.Table:
    if name not in table.column_names:
        return table
    k = table.column_names.index(name)
    return table.set_column(k, name, pa.array(values).cast(table.schema.field(k).type))


# -- data --------------------------------------------------------------------------------


def rewrite_data(source: Path, dest: Path, numbers: Numbers) -> list[int]:
    """`source` without the removed episodes' rows, renumbered, one row group per episode,
    schema and metadata kept, into `dest` (nothing written when no row is kept); returns the
    new episode numbers it holds."""

    reader = pq.ParquetFile(source)
    schema = reader.schema_arrow
    table = reader.read()
    old = table["episode_index"].to_numpy().astype(np.int64)
    table = table.filter(pa.array(~numbers.gone(old)))
    old = table["episode_index"].to_numpy().astype(np.int64)
    if not table.num_rows:
        return []
    table = _set(table, "episode_index", numbers.episode(old))
    table = _set(table, "index", table["index"].to_numpy().astype(np.int64) - numbers.shift(old))
    new = table["episode_index"].to_numpy()
    edges = np.flatnonzero(np.diff(new)) + 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(f".{dest.name}.partial")
    with pq.ParquetWriter(partial, schema) as writer:
        for a, b in zip(np.r_[0, edges], np.r_[edges, len(new)], strict=True):
            writer.write_table(
                table.slice(int(a), int(b - a)).cast(schema), row_group_size=int(b - a)
            )
    back = pq.read_table(partial, columns=["episode_index", "index"])
    if back["index"].to_pylist() != table["index"].to_pylist():
        raise SystemExit(f"{dest.name}: rows differ after the rewrite")
    partial.replace(dest)
    return list(dict.fromkeys(new.tolist()))


# -- meta/episodes -----------------------------------------------------------------------


def rewrite_episodes(
    table: pa.Table, numbers: Numbers, moved: dict[str, dict[int, tuple[float, float]]]
) -> pa.Table:
    """`meta/episodes` rows (old numbering) without the removed ones, renumbered (module doc
    step 4); `moved`: per video key, old episode -> its new (from, to) in a cut file."""

    old = table["episode_index"].to_numpy().astype(np.int64)
    table = table.filter(pa.array(~numbers.gone(old)))
    old = table["episode_index"].to_numpy().astype(np.int64)
    if SOURCE_COLUMN not in table.column_names:
        table = table.append_column(SOURCE_COLUMN, pa.array(old, pa.int64()))
    delta, shift = old - numbers.episode(old), numbers.shift(old)
    table = _set(table, "episode_index", old - delta)
    for name in ("dataset_from_index", "dataset_to_index"):
        if name in table.column_names:
            table = _set(table, name, table[name].to_numpy().astype(np.int64) - shift)
    for feature, by in (("episode_index", delta), ("index", shift)):
        for stat in ("min", "max", "mean", *QUANTILES):
            name = f"stats/{feature}/{stat}"
            if name in table.column_names:
                table = _set(table, name, _shifted(table[name], by))
    for key, kept in moved.items():
        for k, name in enumerate(("from_timestamp", "to_timestamp")):
            column = f"videos/{key}/{name}"
            if column in table.column_names:
                values = table[column].to_pylist()
                table = _set(
                    table,
                    column,
                    [
                        kept[e][k] if e in kept else v
                        for e, v in zip(old.tolist(), values, strict=True)
                    ],
                )
    return table


def _shifted(column: pa.ChunkedArray, by: np.ndarray) -> list:
    """A per-episode statistic (a list of one value, or a value) less `by` per row."""

    out = []
    for value, d in zip(column.to_pylist(), by.tolist(), strict=True):
        if value is None:
            out.append(None)
        elif isinstance(value, list):
            out.append([None if v is None else type(v)(v - d) for v in value])
        else:
            out.append(type(value)(value - d))
    return out


def aggregate_stats(tables: list[pa.Table], before: dict) -> dict:
    """`meta/stats.json` from the kept episodes' statistics (`stats/<feature>/<stat>`: count-
    weighted mean, pooled variance, min, max, quantiles as their count-weighted mean, as
    LeRobot's `aggregate_stats`); a feature without per-episode statistics keeps its entry."""

    from r4r.export import _Stats

    names = sorted(
        {
            c.split("/")[1]
            for t in tables
            for c in t.column_names
            if c.startswith("stats/") and c.count("/") == 2
        }
    )
    out = dict(before)
    for name in names:
        s = _Stats()
        for t in tables:
            columns = [c for c in t.column_names if c.startswith(f"stats/{name}/")]
            for row in t.select(columns).to_pylist():
                values = {c.split("/")[-1]: v for c, v in row.items()}
                if all(
                    values.get(k) is not None
                    for k in ("count", "mean", "std", "min", "max", *QUANTILES)
                ):
                    s.add(values)
        found = s.result()
        if found is None:
            continue
        old = before.get(name) or {}
        out[name] = {k: v for k, v in found.items() if not old or k in old or k == "count"}
    return out


# -- removed list, info, cards ----------------------------------------------------------


def removed_rows(
    previous: pa.Table | None, rows: list[dict], notes: str, revision: str
) -> pa.Table:
    """`meta/r4r_removed_episodes.parquet`: the earlier removals and these (`rows`: delivered
    and published number, length, class, evidence), one row per delivered episode."""

    now = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    new = removed.table(
        {r["source"]: r["fault_class"] for r in rows},
        {r["source"]: r["length"] for r in rows},
        notes,
    )
    by = {r["source"]: r for r in rows}
    sources = new["source_episode_index"].to_pylist()
    new = new.append_column(
        "published_episode_index", pa.array([by[s]["published"] for s in sources], pa.int64())
    )
    new = new.append_column(
        "evidence", pa.array([by[s].get("evidence") or "" for s in sources], pa.string())
    )
    new = new.append_column("removed_at", pa.array([now] * new.num_rows, pa.string()))
    new = new.append_column("revision_before", pa.array([revision] * new.num_rows, pa.string()))
    if previous is None or not previous.num_rows:
        return new
    again = set(previous["source_episode_index"].to_pylist()) & set(sources)
    if again:
        raise SystemExit(f"episodes removed before: {sorted(again)[:5]}")
    merged = pa.concat_tables([previous, new], promote_options="permissive")
    return merged.sort_by([("source_episode_index", "ascending")])


def info_after(info: dict, numbers: Numbers, found: pa.Table, delivered_total: int) -> dict:
    out = dict(info)
    total = int(info["total_episodes"]) - len(numbers.removed)
    out["total_episodes"] = total
    out["total_frames"] = int(info["total_frames"]) - numbers.frames
    out["splits"] = {"train": f"0:{total}"}
    summary = removed.summary(found, float(info["fps"]), delivered_total)
    if "r4r" in out:
        r4r = dict(out["r4r"]) | {"removed": summary}
        if isinstance(r4r.get("episodes"), dict):
            r4r["episodes"] = dict(r4r["episodes"]) | {"exported": total}
        if isinstance(r4r.get("excluded"), dict):
            exc = dict(r4r["excluded"])
            rule = exc.get("rule")
            if isinstance(rule, dict) and rule.get("column") in (
                "episode_index",
                SOURCE_COLUMN,
                None,
            ):
                exc["episodes"] = found.num_rows
                exc["frames"] = sum(int(x) for x in found["length"].to_pylist())
                exc["rule"] = dict(rule) | {
                    "column": SOURCE_COLUMN,
                    "values": [int(x) for x in found["source_episode_index"].to_pylist()],
                }
            r4r["excluded"] = exc
        out["r4r"] = r4r
    else:
        out[EXTRA] = summary
    return out


def _fmt(n: float, decimals: int) -> str:
    n = max(n, 0.0) + 0.0  # a rounded card value less the exact hours: never "-0.0"
    return f"{n:,.{decimals}f}" if decimals else f"{round(n):,}"


def card_after(
    card: str, name: str, episodes: int, frames: int, fps: float, by_class: dict, date: str
) -> str:
    """The repo card with the root's row (`| \\`name\\` | ... | episodes | hours | ...`) and
    the totals lowered by the removed episodes, and a row in its "Removed episodes" table."""

    hours = frames / fps / 3600

    def number(text: str) -> float | None:
        try:
            return float(text.replace(",", "").strip())
        except ValueError:
            return None

    lines = card.split("\n")
    for k, line in enumerate(lines):
        cells = line.split("|")
        if len(cells) > 5 and cells[1].strip() == f"`{name}`":
            values = [number(c) for c in cells]
            at = next(
                (i for i, v in enumerate(values) if v is not None and float(v).is_integer()), None
            )
            if at is not None and values[at + 1] is not None:
                decimals = len(cells[at + 1].strip().split(".")[1]) if "." in cells[at + 1] else 0
                cells[at] = f" {_fmt(values[at] - episodes, 0)} "
                cells[at + 1] = f" {_fmt(values[at + 1] - hours, decimals)} "
                lines[k] = "|".join(cells)
        for label, minus in (
            ("Total episodes", episodes),
            ("Total frames", frames),
            ("Total hours", hours),
        ):
            found = re.match(rf"^\| \*\*{label}\*\* \| ([\d,\.]+)( hours)? \|$", line)
            if found:
                decimals = len(found.group(1).split(".")[1]) if "." in found.group(1) else 0
                value = number(found.group(1)) - minus  # type: ignore[operator]
                lines[k] = f"| **{label}** | {_fmt(value, decimals)}{found.group(2) or ''} |"
    card = "\n".join(lines)
    classes = ", ".join(f"`{c}` {v['episodes']:,}" for c, v in by_class.items())
    row = f"| `{name}` | {episodes:,} | {hours:.2f} | {classes} | {date} |"
    if CARD_HEADING + "\n" not in card + "\n":
        card = card.rstrip("\n") + (
            f"\n\n{CARD_HEADING}\n\nEpisodes removed from a published dataset after an audit "
            "(their rows, frames and sidecar rows); the others are renumbered so that indices "
            "stay contiguous. Each root lists them, with their earlier numbers and reasons, in "
            "`meta/r4r_removed_episodes.parquet`.\n\n"
            "| dataset | episodes | hours | classes | date |\n|---|--:|--:|---|---|\n"
        )
    head, _, rest = card.partition(CARD_HEADING + "\n")
    rest_lines = rest.split("\n")
    end = len(rest_lines)
    for i, line in enumerate(rest_lines):
        if line.startswith(("## ", "# ")):
            end = i
            break
    section, after = rest_lines[:end], rest_lines[end:]
    table_end = max(
        (i for i, line in enumerate(section) if line.startswith("|")), default=len(section) - 1
    )
    section.insert(table_end + 1, row)
    return head + CARD_HEADING + "\n" + "\n".join(section + after).rstrip("\n") + "\n"


def manifest_after(manifest: dict, path: str, episodes: int, frames: int) -> dict:
    out = json.loads(json.dumps(manifest))
    for v in out.get("variants", []):
        if v.get("delivery_path") == path:
            v["total_episodes"] = int(v["total_episodes"]) - episodes
            v["total_frames"] = int(v["total_frames"]) - frames
    return out


# -- videos (one process per file) -------------------------------------------------------


def _cut(args: tuple) -> dict:
    """Download one video file, cut it, return its record (the source deleted)."""

    repo, revision, prefix, src_root, out_root, video, info = args
    from huggingface_hub import hf_hub_download

    def full(relative: str) -> str:
        return f"{prefix}/{relative}" if prefix else relative

    relative = video.relative(info)
    local = src_root / relative
    if video.segments:
        for attempt in range(5):
            try:
                got = Path(
                    hf_hub_download(
                        repo,
                        full(relative),
                        repo_type=KIND,
                        revision=revision,
                        local_dir=src_root.parent / "dl",
                        token=os.environ.get("HF_TOKEN"),
                    )
                )
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(20 * (attempt + 1))
        local.parent.mkdir(parents=True, exist_ok=True)
        got.replace(local)
    try:
        return _cut_one((str(src_root), str(out_root), video, info, False))
    finally:
        local.unlink(missing_ok=True)


# -- the Hub driver ----------------------------------------------------------------------


@dataclass
class Uploads:
    """Files pre-uploaded in batches with `--commit` (then deleted locally), or kept."""

    api: object | None
    repo: str
    full: Callable[[str], str]
    pending: list = field(default_factory=list)
    operations: list = field(default_factory=list)

    def add(self, relative: str, path: Path) -> None:
        from huggingface_hub import CommitOperationAdd

        self.pending.append(
            (CommitOperationAdd(path_in_repo=self.full(relative), path_or_fileobj=str(path)), path)
        )
        if (
            len(self.pending) >= UPLOAD_FILES
            or sum(p.stat().st_size for _, p in self.pending) >= UPLOAD_BYTES
        ):
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        if self.api is not None:
            for attempt in range(6):
                try:
                    self.api.preupload_lfs_files(
                        self.repo,
                        [o for o, _ in self.pending],
                        repo_type=KIND,  # type: ignore[attr-defined]
                        revision="main",
                    )
                    break
                except Exception:
                    if attempt == 5:
                        raise
                    time.sleep(30 * (attempt + 1))
            for op, p in self.pending:  # a small file goes in the commit itself: kept
                if getattr(op, "_upload_mode", None) == "lfs" and getattr(
                    op, "_is_uploaded", False
                ):
                    p.unlink(missing_ok=True)
        self.operations.extend(o for o, _ in self.pending)
        self.pending = []


def read_list(path: Path, numbering: str) -> list[dict]:
    """The episodes to remove (module doc): [{episode, fault_class, evidence}]."""

    table = (
        pq.read_table(path)
        if path.suffix == ".parquet"
        else __import__("pyarrow.csv").csv.read_csv(path)
    )
    column = "episode_index" if numbering == "published" else "source_episode_index"
    if column not in table.column_names:
        raise SystemExit(f"{path}: no column {column}")
    rows = table.to_pylist()
    out: dict[int, dict] = {}
    for r in rows:
        e = int(r[column])
        cls = str(r.get("fault_class") or "excluded")
        if e in out and cls not in out[e]["fault_class"].split("+"):
            out[e]["fault_class"] += f"+{cls}"
        out.setdefault(
            e, {"episode": e, "fault_class": cls, "evidence": str(r.get("evidence") or "")[:300]}
        )
    return [out[e] for e in sorted(out)]


def run(  # noqa: C901 - one pass over the root, the module doc's steps
    repo: str,
    path: str,
    wanted: list[dict],
    work: Path,
    numbering: str = "published",
    reason: str = "",
    workers: int = 1,
    commit: bool = False,
    keep: bool = False,
    pace: float = 0.2,
) -> dict:
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    began = time.time()
    prefix = path.strip("/")
    revision = api.dataset_info(repo).sha

    def full(relative: str) -> str:
        return f"{prefix}/{relative}" if prefix else relative

    def local(name: str) -> str:
        return name[len(prefix) + 1 :] if prefix else name

    def fetch(relative: str, into: Path) -> Path:
        for attempt in range(5):
            try:
                got = Path(
                    hf_hub_download(
                        repo,
                        full(relative),
                        repo_type=KIND,
                        revision=revision,
                        local_dir=into,
                        token=token,
                    )
                )
                time.sleep(pace)
                return got
            except Exception as error:
                if "404" in str(error) or attempt == 4:
                    raise
                time.sleep(20 * (attempt + 1))
        raise AssertionError

    work = work / repo.replace("/", "__") / (prefix.replace("/", "__") or "_")
    if work.exists():
        shutil.rmtree(work)
    src, out = work / "src", work / "out"
    there: dict[str, int] = {}
    for item in api.list_repo_tree(
        repo, prefix or None, repo_type=KIND, revision=revision, recursive=True
    ):
        if hasattr(item, "size"):
            there[local(item.path)] = int(item.size)
    # meta and sidecars (small) first
    for relative in sorted(there):
        if relative.startswith(("meta/episodes/", "embeddings/")) or relative in (
            "meta/info.json",
            "meta/stats.json",
            "README.md",
            removed.FILE,
        ):
            fetch(relative, work / "dl").replace(_mk(src / relative))
    info = json.loads((src / "meta/info.json").read_text())
    meta_files = sorted(
        p for p in there if p.startswith("meta/episodes/") and p.endswith(".parquet")
    )
    tables = {name: pq.read_table(src / name) for name in meta_files}
    allrows = pa.concat_tables(
        [
            t.select(
                ["episode_index", "length"]
                + ([SOURCE_COLUMN] if SOURCE_COLUMN in t.column_names else [])
            )
            for t in tables.values()
        ],
        promote_options="permissive",
    )
    published = allrows["episode_index"].to_numpy().astype(np.int64)
    lengths = dict(zip(published.tolist(), allrows["length"].to_pylist(), strict=True))
    source_of = (
        dict(zip(published.tolist(), allrows[SOURCE_COLUMN].to_pylist(), strict=True))
        if SOURCE_COLUMN in allrows.column_names
        else {int(e): int(e) for e in published}
    )
    if numbering == "source":
        back = {s: p for p, s in source_of.items()}
        missing = [w["episode"] for w in wanted if w["episode"] not in back]
        if missing:
            raise SystemExit(f"{len(missing)} source episodes not on main: {missing[:5]}")
        for w in wanted:
            w["published"], w["source"] = back[w["episode"]], w["episode"]
    else:
        missing = [w["episode"] for w in wanted if w["episode"] not in lengths]
        if missing:
            raise SystemExit(f"{len(missing)} episodes not on main: {missing[:5]}")
        for w in wanted:
            w["published"], w["source"] = w["episode"], int(source_of[w["episode"]])
    for w in wanted:
        w["length"] = int(lengths[w["published"]])
    if sorted(published.tolist()) != list(range(len(published))):
        raise SystemExit("meta/episodes numbers are not 0..N-1")
    numbers = Numbers.of([w["published"] for w in wanted], lengths)
    sidecar = _sidecars_aligned(api, repo, full, src, info, revision, lengths)
    # data: files at or after the first removed episode
    data_names = sorted(p for p in there if p.startswith("data/") and p.endswith(".parquet"))
    holders = {}
    for name in meta_files:
        t = tables[name]
        for e, c, f in zip(
            *(t[k].to_pylist() for k in ("episode_index", "data/chunk_index", "data/file_index")),
            strict=True,
        ):
            holders.setdefault(
                str(info["data_path"]).format(chunk_index=c, file_index=f), []
            ).append(int(e))
    uploads = Uploads(api if commit else None, repo, full)
    final = dict(there.items())
    deletes: list[str] = []
    rewritten = 0
    for name in data_names:
        if max(holders.get(name, [-1])) < numbers.first():
            continue
        source = fetch(name, work / "dl")
        kept = rewrite_data(source, out / name, numbers)
        source.unlink()
        rewritten += 1
        if kept:
            final[name] = (out / name).stat().st_size
            uploads.add(name, out / name)
        else:
            final.pop(name)
            deletes.append(name)
    # videos
    meta_root = work / "metaroot"  # meta/ for `touched_videos`
    for name in [*meta_files, "meta/info.json"]:
        _mk(meta_root / name).write_bytes((src / name).read_bytes())
    videos: list[VideoFile] = touched_videos(meta_root, {int(e) for e in numbers.removed})
    jobs = [(repo, revision, prefix, meta_root, out, v, info) for v in videos]
    records = []
    if workers <= 1:
        results = map(_cut, jobs)
    else:
        import multiprocessing as mp

        pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))
        results = pool.map(_cut, jobs)
    for video, record in zip(videos, results, strict=True):
        records.append(record)
        relative = video.relative(info)
        if record["dropped"]:
            final.pop(relative)
            deletes.append(relative)
        else:
            final[relative] = int(record["bytes"])
            uploads.add(relative, out / relative)
    if workers > 1:
        pool.shutdown()
    moved: dict[str, dict[int, tuple[float, float]]] = {}
    for video, record in zip(videos, records, strict=True):
        moved.setdefault(video.key, {}).update(
            {int(e): (float(a), float(b)) for e, (a, b) in record["episodes"].items()}
        )
    # meta/episodes, stats, info, removed list
    new_tables = {}
    for name in meta_files:
        t = rewrite_episodes(tables[name], numbers, moved)
        if t.num_rows:
            episodes_parquet.write(t, _mk(out / name))
            new_tables[name] = t
            final[name] = (out / name).stat().st_size
            uploads.add(name, out / name)
        else:
            final.pop(name)
            deletes.append(name)
    previous = pq.read_table(src / removed.FILE) if (src / removed.FILE).exists() else None
    found = removed_rows(previous, wanted, reason, revision)
    pq.write_table(found, _mk(out / removed.FILE))
    delivered_total = int(info["total_episodes"]) + (
        previous.num_rows if previous is not None else 0
    )
    if there.get("meta/r4r_source/info.json"):
        delivered_total = int(
            json.loads(fetch("meta/r4r_source/info.json", work / "dl").read_text())[
                "total_episodes"
            ]
        )
    new_info = info_after(info, numbers, found, delivered_total)
    _mk(out / "meta/info.json").write_text(
        json.dumps(new_info, indent=2) + "\n"
        if _indented(src / "meta/info.json")
        else json.dumps(new_info) + "\n"
    )
    stats = (
        json.loads((src / "meta/stats.json").read_text())
        if (src / "meta/stats.json").exists()
        else {}
    )
    if stats:
        _mk(out / "meta/stats.json").write_text(
            json.dumps(aggregate_stats(list(new_tables.values()), stats)) + "\n"
        )
    for name in (removed.FILE, "meta/info.json", "meta/stats.json"):
        if (out / name).exists():
            uploads.add(name, out / name)
    # sidecars
    sidecar_files: list[str] = []
    sidecar_infos: dict[str, dict] = {}
    if sidecar:
        from r4r import sidecars

        everyone = np.arange(len(published), dtype=np.int64)
        kept_old = everyone[~numbers.gone(everyone)]
        written = sidecars.remap_tree(src, out, kept_old, numbers.episode(kept_old))
        for relative in written:  # counts first: the tables are uploaded and deleted below
            if relative.endswith("info.json"):
                meta = json.loads((out / relative).read_text())
                camera = meta.get("camera")
                tables_ = (
                    sorted((out / relative).parent.joinpath(camera).glob("*.parquet"))
                    if camera
                    else []
                )
                rows = [
                    pq.read_table(t, columns=["episode_index"])["episode_index"].to_numpy()
                    for t in tables_
                ]
                allr = np.concatenate(rows) if rows else np.array([], np.int64)
                meta |= {
                    "episodes": len(np.unique(allr)),
                    "keyframes": len(allr),
                    "remapped_by": "r4r remove_episodes",
                    "remapped_from_revision": meta.get("source_revision"),
                }
                (out / relative).write_text(json.dumps(meta, indent=2) + "\n")
                sidecar_infos[relative] = meta
        for relative in written:
            sidecar_files.append(relative)
            final[relative] = (out / relative).stat().st_size
            uploads.add(relative, out / relative)
    # cards and manifest
    date = datetime.date.today().isoformat()
    summary_found = removed.summary(
        found.filter(
            pc.is_in(
                found["source_episode_index"], pa.array([w["source"] for w in wanted], pa.int64())
            )
        ),
        float(info["fps"]),
        int(info["total_episodes"]),
    )
    if (src / "README.md").exists():
        section = removed.card_section(removed.summary(found, float(info["fps"]), delivered_total))
        _mk(out / "README.md").write_text(
            removed.upsert_section((src / "README.md").read_text(), section)
        )
        uploads.add("README.md", out / "README.md")
    top_ops = []
    if prefix:
        name = prefix.split("/")[-1]
        for top in ("README.md", "manifest.json"):
            try:
                text = Path(
                    hf_hub_download(
                        repo,
                        top,
                        repo_type=KIND,
                        revision=revision,
                        local_dir=work / "top",
                        token=token,
                    )
                ).read_text()
            except Exception:
                continue
            if top == "README.md":
                new = card_after(
                    text,
                    name,
                    len(numbers.removed),
                    numbers.frames,
                    float(info["fps"]),
                    summary_found["by_class"],
                    date,
                )
            else:
                indent = 2 if text.startswith('{\n  "') else None
                new = json.dumps(
                    manifest_after(json.loads(text), prefix, len(numbers.removed), numbers.frames),
                    indent=indent,
                ) + ("\n" if text.endswith("\n") else "")
            target = _mk(work / "topout" / top)
            target.write_text(new)
            top_ops.append(CommitOperationAdd(path_in_repo=top, path_or_fileobj=str(target)))
    # gate: the layout main will have
    from r4r.export_layout import episodes_table

    gate_root = work / "gate"
    for name in new_tables:
        _mk(gate_root / name).write_bytes((out / name).read_bytes()) if not commit else None
    if commit:  # the meta/episodes files may be uploaded and deleted already: the tables
        gate_table = pa.concat_tables(
            [
                t.select(
                    [
                        c
                        for c in t.column_names
                        if c in ("episode_index", "length", "data/chunk_index", "data/file_index")
                        or (c.startswith("videos/") and c.count("/") == 2)
                    ]
                )
                for t in new_tables.values()
            ],
            promote_options="permissive",
        )
    else:
        gate_table = episodes_table(gate_root)
    orphans, problems = push_layout(
        info,
        gate_table,
        {p: s for p, s in final.items() if p.startswith(("data/", "videos/", "meta/episodes/"))},
    )
    summary: dict[str, object] = {
        "repo": repo,
        "path": prefix,
        "before": revision,
        "removed": len(numbers.removed),
        "removed_frames": numbers.frames,
        "episodes_after": int(new_info["total_episodes"]),
        "frames_after": int(new_info["total_frames"]),
        "by_class": summary_found["by_class"],
        "data_rewritten": rewritten,
        "videos_cut": sum(not r["dropped"] for r in records),
        "videos_dropped": sum(bool(r["dropped"]) for r in records),
        "videos_reencoded": sum(r.get("method") == "reencode" for r in records),
        "videos_stream_copied": sum(r.get("method") == "copy" for r in records),
        "source_corrupt_episodes": sorted(
            {int(e) for r in records for e in r.get("source_corrupt", {})}
        ),
        "sidecar_files": len(sidecar_files),
        "deleted": len(deletes),
        "orphans": orphans[:10],
        "problems": problems[:10],
    }
    (work / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if problems:
        raise SystemExit(
            json.dumps(summary | {"error": f"layout: {len(problems)} problems, not pushed"})
        )
    if not commit:
        return summary | {
            "dry_run": True,
            "work": str(work),
            "seconds": round(time.time() - began, 1),
        }
    uploads.flush()
    operations = (
        uploads.operations
        + top_ops
        + [CommitOperationDelete(path_in_repo=full(p)) for p in sorted(set(deletes))]
    )
    done = api.create_commit(
        repo,
        repo_type=KIND,
        operations=operations,
        revision="main",
        parent_commit=revision,
        commit_message=f"Remove {len(numbers.removed):,} episodes from {prefix or repo} "
        f"({', '.join(f'{c} {v["episodes"]}' for c, v in summary_found['by_class'].items())})",
        commit_description=(
            f"{reason}\n\nThe kept episodes are renumbered (contiguous episode_index and index); "
            "data rewritten, video files cut to the kept episodes, meta/episodes, info.json and "
            "stats.json rebuilt, SigLIP2 sidecars remapped; the removed episodes with their "
            f"earlier numbers and reasons: {removed.FILE} (r4r.remove_episodes)."
        ),
    )
    summary["after"] = done.oid
    if sidecar_files:
        from huggingface_hub import CommitOperationAdd as Add

        ops = []
        for relative, meta in sidecar_infos.items():
            meta = dict(meta) | {"source_revision": done.oid}
            target = _mk(work / "sidecar-info" / relative)
            target.write_text(json.dumps(meta, indent=2) + "\n")
            ops.append(Add(path_in_repo=full(relative), path_or_fileobj=str(target)))
        second = api.create_commit(
            repo,
            repo_type=KIND,
            operations=ops,
            revision="main",
            parent_commit=done.oid,
            commit_message=f"{prefix or repo}: sidecars' source_revision",
        )
        summary["after"] = second.oid
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "jupiter" / "hf"))
    try:
        from push import move_tag
    except ImportError:  # the wheel on a job: the same few lines
        move_tag = _move_tag
    move_tag(api, repo, KIND, str(summary["after"]))
    summary["v3.0"] = str(summary["after"])
    (work / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return summary | {"seconds": round(time.time() - began, 1)}


def _move_tag(api, repo: str, kind: str, revision: str) -> None:  # noqa: ANN001
    tags = {t.name: t.target_commit for t in api.list_repo_refs(repo, repo_type=kind).tags}
    if tags.get("v3.0") == revision:
        return
    if "v3.0" in tags:
        api.delete_tag(repo, tag="v3.0", repo_type=kind)
    api.create_tag(repo, tag="v3.0", revision=revision, repo_type=kind)


def _indented(path: Path) -> bool:
    return path.read_text().startswith("{\n")


def _mk(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _blobs(api, repo: str, folder: str, revision: str) -> dict[str, str]:  # noqa: ANN001
    items = api.list_repo_tree(repo, folder, repo_type=KIND, revision=revision, recursive=True)
    return {
        i.path: getattr(i, "blob_id", None) or str(getattr(i, "size", ""))
        for i in items
        if hasattr(i, "size")
    }


def _sidecars_aligned(
    api: object,
    repo: str,
    full: Callable[[str], str],
    src: Path,
    info: dict,
    revision: str,
    lengths: dict[int, int],
) -> bool:
    """Whether the root has sidecars, after checking they describe main's numbering: made at
    R, or at a revision whose `meta/episodes` files are R's (the same numbering), or, when
    that revision is no longer readable (squashed history), with as many episodes as R and
    either no renumbering by r4r since (not an r4r export, no removed list) or every keyframe
    inside its episode on main (`frame_index` < its length: agibot g2-cohort-02, whose
    sidecars came after its export's removal); else it stops."""

    infos = (
        sorted((src / "embeddings").glob("*/info.json")) if (src / "embeddings").is_dir() else []
    )
    if not infos:
        return False
    for path in infos:
        meta = json.loads(path.read_text())
        made = meta.get("source_revision")
        if made == revision:
            continue
        try:
            if _blobs(api, repo, full("meta/episodes"), made) == _blobs(
                api, repo, full("meta/episodes"), revision
            ):
                continue
        except Exception:
            pass
        same_count = int(meta.get("episodes") or -1) == int(info["total_episodes"])
        renumbered = (src / removed.FILE).exists() or "r4r" in info
        if same_count and renumbered and _keyframes_inside(path, meta, lengths):
            continue
        if not same_count or renumbered:
            raise SystemExit(
                f"{path.relative_to(src)}: made at {made}, whose numbering may differ from main's "
                f"({meta.get('episodes')} episodes, main {info['total_episodes']}): run "
                "jupiter/hf/sidecar_remap.py first"
            )
    return True


def _keyframes_inside(info_path: Path, meta: dict, lengths: dict[int, int]) -> bool:
    """Every sidecar row of the model's camera at a frame inside its episode on main."""

    camera = meta.get("camera")
    tables = sorted((info_path.parent / camera).glob("*.parquet")) if camera else []
    if not tables:
        return False
    for path in tables:
        rows = pq.read_table(path, columns=["episode_index", "frame_index"])
        episodes = rows["episode_index"].to_numpy().astype(np.int64)
        frames = rows["frame_index"].to_numpy().astype(np.int64)
        limit = np.array([lengths.get(int(e), -1) for e in episodes], np.int64)
        if not (frames < limit).all():
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("repo")
    parser.add_argument("path", help="the root's folder in the repo ('.' for the repo root)")
    parser.add_argument("list", type=Path)
    parser.add_argument(
        "--work", type=Path, default=Path(os.environ.get("TMPDIR", "/tmp")) / "remove-episodes"
    )
    parser.add_argument("--numbering", choices=("published", "source"), default="published")
    parser.add_argument("--reason", default="")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--commit", action="store_true")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--pace", type=float, default=0.2)
    args = parser.parse_args()
    path = "" if args.path in (".", "/") else args.path
    wanted = read_list(args.list, args.numbering)
    print(
        json.dumps(
            run(
                args.repo,
                path,
                wanted,
                args.work,
                args.numbering,
                args.reason,
                args.workers,
                args.commit,
                args.keep or not args.commit,
                args.pace,
            ),
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
