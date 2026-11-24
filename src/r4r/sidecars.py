"""Other teams' per-frame sidecars kept valid when r4r renumbers a root (user decision
2026-11-24, option (a)): the SigLIP2 embeddings
`embeddings/<model>/<video_key>/chunk-XXX.parquet` (rows `episode_index`, `frame_index` within
the episode, `timestamp`, `embedding`) and `embeddings/<model>/info.json`.

A re-export that removes episodes, or a merge of roots, renumbers episodes; the frames of a
kept episode are unchanged (same `frame_index`, same `timestamp`), so a sidecar row stays valid
under its episode's new number, and the removed episodes' rows go. One helper for both
(`remap_table`, `remap_tree`), the export (`r4r.export.assemble` on a view of a published
root, `r4r.source_view`) and the merge tool (`merge_roots`).

Rows are matched by episode only: a row whose episode the map does not name is dropped. A
chunk file left without rows is written empty (its schema kept): r4r never deletes another
team's file (`r4r.export_layout.deletable`). Each model's `info.json` keeps every key, its
`source_revision` set to the revision the remapped sidecars describe (`set_revision`, by the
push, once the data it matches is committed)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FOLDER = "embeddings"
LIST = ".parts/sidecars.json"  # the sidecar files an export wrote (pushed with it)


def remap_table(table: pa.Table, old: np.ndarray, new: np.ndarray, drop: bool = True) -> pa.Table:
    """`table`'s rows whose `episode_index` is in `old`, renumbered to the matching `new`
    (`old` sorted ascending, unique), in their order; every other column as it was.
    `drop=False` (a merge removes no episode): a row whose episode `old` lacks is an error.
    Several roots into one (a merge): one call per root, its own `old` -> merged `new`."""

    old = np.asarray(old, np.int64)
    new = np.asarray(new, np.int64)
    if len(old) and (np.diff(old) <= 0).any():
        raise ValueError("old episode numbers must be sorted and unique")
    episodes = table["episode_index"].to_numpy().astype(np.int64)
    at = np.searchsorted(old, episodes)
    keep = (at < len(old)) & (old[np.minimum(at, max(len(old) - 1, 0))] == episodes)
    if not drop and not keep.all():
        missing = sorted(set(episodes[~keep].tolist()))[:5]
        raise ValueError(f"sidecar rows of episodes the map lacks: {missing}")
    out = table.filter(pa.array(keep))
    renumbered = new[at[keep]]
    k = out.column_names.index("episode_index")
    return out.set_column(k, "episode_index", pa.array(renumbered).cast(out.schema.field(k).type))


def sidecar_files(root: Path) -> list[Path]:
    """Every sidecar table under `root/embeddings/` (parquet, any depth)."""

    base = root / FOLDER
    return sorted(base.rglob("*.parquet")) if base.is_dir() else []


def remap_tree(source: Path, dest: Path, old: np.ndarray, new: np.ndarray) -> list[str]:
    """Every sidecar table of the root `source` remapped (`remap_table`) to the same path under
    `dest`, each model's `info.json` copied; returns the paths written (root-relative)."""

    written = []
    for path in sidecar_files(source):
        relative = path.relative_to(source)
        handle = pq.ParquetFile(path)
        out = dest / relative
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_name(f".{out.name}.partial")
        with pq.ParquetWriter(partial, handle.schema_arrow) as writer:
            for k in range(handle.num_row_groups):  # a row group at a time: tables are large
                part = remap_table(handle.read_row_group(k), old, new)
                if part.num_rows:
                    writer.write_table(part)
        partial.replace(out)
        written.append(str(relative))
    for info in sorted((source / FOLDER).glob("*/info.json")) if (source / FOLDER).is_dir() else []:
        relative = info.relative_to(source)
        (dest / relative).parent.mkdir(parents=True, exist_ok=True)
        (dest / relative).write_text(info.read_text())
        written.append(str(relative))
    return written


def set_revision(dest: Path, revision: str) -> list[Path]:
    """Each model's `info.json` under `dest` with `source_revision` = `revision`."""

    changed = []
    for info in sorted((dest / FOLDER).glob("*/info.json")) if (dest / FOLDER).is_dir() else []:
        content = json.loads(info.read_text())
        content["source_revision"] = revision
        info.write_text(json.dumps(content, indent=2) + "\n")
        changed.append(info)
    return changed
