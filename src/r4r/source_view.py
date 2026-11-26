"""The delivered dataset as r4r reads it, from a published root on the Hub's `main`
(docs/production.md 'Source from main'): repos keep `main` only, so a later produce or export
reads the r4r/1 export itself and sees the delivery it was made from, less the episodes it
removed.

A **view** is a local folder at the root's own path (`<family>/datasets/<name>`, so its
priors apply) holding:

- `meta/`: `main`'s files with the delivered versions of those the export changed laid over
  them (`meta/r4r_source/`, which every export publishes: `info.json`, `stats.json`,
  `robot.json`, a delivered `robot/` file it replaced), so the features, their `info`, the
  totals and the robot description are the delivery's; a root delivered without
  `robot.json` (openneodata/umi-single) gets none: the export's `robot.json` and `robot/`
  (format `r4r/...`, `added_robot`) are left out;
- `meta/episodes/`: `main`'s rows without r4r's columns (`r4r/*`, the `stats/*` of r4r's
  features), each episode back at its delivered number (`r4r/source_episode_index`) and its
  frames at their delivered global `index` (`dataset_from_index` / `dataset_to_index` moved
  past the removed episodes' frames, `meta/r4r_removed_episodes.parquet`); the data and video
  file references stay `main`'s;
- `data/`: `main`'s data files, made on first read (`data_file`) without r4r's columns and
  with the delivered `episode_index` / `index`;
- `videos/`: `main`'s video files, linked: already cut to the kept episodes; on a BGR-flagged
  root (`video_rb_swap`) the export swaps a cut file only while main is still BGR (priors
  `video_rb_main`, `r4r.export_layout.rb_swap`);
- `meta/r4r_view.json`: the `main` root it reads.

The removed episodes are absent: `r4r.data.lerobot.excluded_episodes` keeps them excluded (the
export renumbers past them as before), and new exclusions remove further episodes. An export
of a view gives the published export back (`tests/test_source_view.py`)."""

from __future__ import annotations

import functools
import json
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:
    pass

SOURCE = "meta/r4r_source"  # the delivered meta files the export changed
REMOVED = "meta/r4r_removed_episodes.parquet"
MARKER = "meta/r4r_view.json"
R4R_PREFIXES = ("r4r/",)


def is_published(root: Path) -> bool:
    """Whether `root` is an r4r export (its `meta/info.json` has an `r4r` block)."""

    info = root / "meta" / "info.json"
    return info.exists() and "r4r" in json.loads(info.read_text())


def is_view(root: Path) -> bool:
    return (root / MARKER).exists()


def removed(root: Path) -> dict[int, tuple[int, str]]:
    """The delivered episodes an export removed: delivered index -> (length, class)."""

    path = root / REMOVED
    if not path.exists():
        return {}
    table = pq.read_table(path, columns=["source_episode_index", "length", "fault_class"])
    return {
        int(e): (int(n), str(c))
        for e, n, c in zip(*(table[k].to_pylist() for k in table.column_names), strict=True)
    }


class _Numbers:
    """Published -> delivered numbers: an episode's own source index, its frames past the
    removed episodes' frames before it."""

    def __init__(self, gone: dict[int, tuple[int, str]]) -> None:
        self.gone = np.array(sorted(gone), np.int64)
        lengths = np.array([gone[int(e)][0] for e in self.gone], np.int64)
        self.before = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)

    def shift(self, delivered: np.ndarray) -> np.ndarray:
        return self.before[np.searchsorted(self.gone, delivered)]


def source_files(delivered: Path, dest: Path) -> list[str]:
    """`dest/meta/r4r_source/`: the delivered `meta/` files (`delivered`, not `episodes/`) the
    export in `dest` writes with other content, as delivered; returns their paths."""

    out = []
    if is_view(delivered):  # the delivery is the one its published root records
        main = Path(json.loads((delivered / MARKER).read_text())["main"])
        if (main / SOURCE).exists():
            shutil.copytree(main / SOURCE, dest / SOURCE, dirs_exist_ok=True)
        return sorted(str(p.relative_to(dest / SOURCE)) for p in (dest / SOURCE).rglob("*")
                      if p.is_file())  # fmt: skip
    meta = delivered / "meta"
    for path in sorted(p for p in meta.rglob("*") if p.is_file()):
        relative = path.relative_to(meta)
        if relative.parts[0] in ("episodes", "r4r_source") or str(relative) == "r4r_view.json":
            continue
        written = dest / "meta" / relative
        if written.exists() and written.read_bytes() != path.read_bytes():
            target = dest / SOURCE / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            out.append(str(relative))
    return out


def _episode_rows(table: pa.Table, features: set[str], numbers: _Numbers) -> pa.Table:
    """`main`'s `meta/episodes` rows in the delivered form (module doc)."""

    def r4r(name: str) -> bool:
        if name.startswith(R4R_PREFIXES):
            return True
        return name.startswith("stats/") and name.split("/")[1] not in features

    if "r4r/source_episode_index" not in table.column_names:
        raise SystemExit("meta/episodes without r4r/source_episode_index: not an r4r export")
    delivered = table["r4r/source_episode_index"].to_numpy().astype(np.int64)
    shift = numbers.shift(delivered)
    keep = [c for c in table.column_names if not r4r(c)]
    out = table.select(keep)
    for name, values in (
        ("episode_index", delivered),
        ("dataset_from_index", table["dataset_from_index"].to_numpy().astype(np.int64) + shift),
        ("dataset_to_index", table["dataset_to_index"].to_numpy().astype(np.int64) + shift),
    ):
        if name in out.column_names:
            at = out.column_names.index(name)
            out = out.set_column(at, name, pa.array(values).cast(out.schema.field(name).type))
    return out


def added_robot(main: Path) -> bool:
    """Whether `main`'s `meta/robot.json` and `meta/robot/` are the export's only: the file is
    r4r's (format `r4r/...`, a delivered one has its own form) and no delivered version of it
    is under `meta/r4r_source/` (every export keeps the delivered file it replaced there)."""

    path = main / "meta" / "robot.json"
    if not path.exists() or (main / SOURCE / "robot.json").exists():
        return False
    return str(json.loads(path.read_text()).get("format", "")).startswith("r4r/")


def build(main: Path, view: Path) -> Path:
    """The view (module doc) of the published root `main` at `view` (its `meta/` written, its
    data files made on first read); returns `view`."""

    source = main / SOURCE
    if not (source / "info.json").exists():
        raise SystemExit(
            f"{main}: no {SOURCE}/info.json (the delivered meta files the export changed): "
            "backfill it (jupiter/hf/source_backfill.py) before reading this root from main"
        )
    info = json.loads((source / "info.json").read_text())
    published = json.loads((main / "meta" / "info.json").read_text())
    gone = removed(main)
    if (published.get("r4r") or {}).get("excluded") and not gone:
        raise SystemExit(f"{main}: removed episodes without {REMOVED}: re-assemble it first")
    numbers = _Numbers(gone)
    features = set(info["features"])
    added = added_robot(main)
    for path in sorted(p for p in (main / "meta").rglob("*") if p.is_file()):
        relative = path.relative_to(main / "meta")
        if relative.parts[0] in ("episodes", "r4r_source"):
            continue
        if added and relative.parts[0] in ("robot.json", "robot"):
            continue  # not delivered (module doc)
        out = view / "meta" / relative
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists():
            out.symlink_to(path.resolve())
    for path in sorted(p for p in source.rglob("*") if p.is_file()):  # the delivered versions
        out = view / "meta" / path.relative_to(source)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.is_symlink() or out.exists():
            out.unlink()
        shutil.copyfile(path, out)
    for path in sorted((main / "meta" / "episodes").glob("*/*.parquet")):
        out = view / path.relative_to(main)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(_episode_rows(pq.read_table(path), features, numbers), out)
    if (main / "videos").exists() and not (view / "videos").exists():
        (view / "videos").symlink_to((main / "videos").resolve())
    marker = {"main": str(main.resolve()), "source_episodes": int(info["total_episodes"]),
              "published_episodes": int(published["total_episodes"])}  # fmt: skip
    (view / MARKER).write_text(json.dumps(marker) + "\n")
    return view


def drop_made(root: Path, relative: str) -> None:
    """In a view, the data file `data_file` made deleted (an export done with it: a `post`
    job's disk then holds the files in progress, not every file of its part); made again if
    read again. Elsewhere nothing (the delivery and `main` are never touched)."""

    path = root / relative
    if is_view(root) and path.is_file() and not path.is_symlink():
        path.unlink(missing_ok=True)


@functools.lru_cache(maxsize=4)
def _numbering(main: str) -> tuple[np.ndarray, np.ndarray]:
    """Published -> delivered episode numbers of the published root `main` (its
    `meta/episodes`), sorted by the published number; read once per process (it was read for
    every data file: 2,720 times over realomni's 652,444 episodes)."""

    published, delivered = [], []
    for rows in sorted((Path(main) / "meta" / "episodes").glob("*/*.parquet")):
        t = pq.read_table(rows, columns=["episode_index", "r4r/source_episode_index"])
        published += t["episode_index"].to_pylist()
        delivered += t["r4r/source_episode_index"].to_pylist()
    order = np.argsort(np.asarray(published, np.int64))
    return np.asarray(published, np.int64)[order], np.asarray(delivered, np.int64)[order]


def data_file(root: Path, relative: str) -> Path:
    """`root / relative`; in a view, `main`'s data file made in the delivered form on first
    read (r4r's columns dropped, `episode_index` / `index` delivered), safe under concurrent
    readers (each writes its own temporary file, the last rename wins with the same bytes)."""

    path = root / relative
    if path.exists() or not is_view(root):
        return path
    from r4r.mountio import read_copy

    main = Path(json.loads((root / MARKER).read_text())["main"])
    features = set(json.loads((root / "meta" / "info.json").read_text())["features"])
    numbers = _Numbers(removed(root))
    # through the API on a mount (`r4r.mountio.read_copy`: one file at a time on the disk)
    with read_copy(main / relative) as local:
        table = pq.read_table(local)
    if "episode_index" not in table.column_names:
        raise ValueError(f"{main / relative}: no episode_index")
    keys, values = _numbering(str(main))
    episodes = table["episode_index"].to_numpy().astype(np.int64)
    source = values[np.searchsorted(keys, episodes)]
    out = table.select([c for c in table.column_names if c in features])
    at = out.column_names.index("episode_index")
    out = out.set_column(at, "episode_index", pa.array(source).cast(out.schema.field(at).type))
    if "index" in out.column_names:
        at = out.column_names.index("index")
        moved = out["index"].to_numpy().astype(np.int64) + numbers.shift(source)
        out = out.set_column(at, "index", pa.array(moved).cast(out.schema.field(at).type))
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    cuts = np.flatnonzero(np.diff(source)) + 1
    with pq.ParquetWriter(partial, out.schema) as writer:  # one row group per episode
        for a, b in zip([0, *cuts.tolist()], [*cuts.tolist(), len(source)], strict=True):
            writer.write_table(out.slice(a, b - a), row_group_size=max(b - a, 1))
    partial.replace(path)
    return path
