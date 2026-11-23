"""How `meta/episodes/chunk-*/file-*.parquet` is laid out, so a reader can fetch one episode
without decoding the whole file.

The episodes table is LeRobot's (v3: one row per episode, sorted by `episode_index`); the
layout changes nothing in its rows or schema, only how the file stores them:

- **row groups of about `GROUP_BYTES`** of the non-`stats/*` columns (their in-memory size), at
  least `GROUP_ROWS_MIN` and at most `GROUP_ROWS_MAX` rows. A range read of one row (the
  finerobotics viewer: hyparquet `parquetRead` with `rowStart`/`rowEnd`) decodes the row
  groups that hold it; with the whole file in one row group (pyarrow's default under 1 Mi
  rows) a 71,591-episode root fetched 85 MB and decoded ~350 MB to show one episode. More groups
  grow the footer (~110 bytes per column per group), which every reader fetches first: at
  8 MB that root's footer is 2.8 MB (61 groups) and one episode fetches ~1.6 MB.
- **a page index** (offset index on every column) **with small data pages**
  (`PAGE_BYTES`, dictionary pages capped at `DICTIONARY_BYTES`): a reader that uses the offset
  index (hyparquet `useOffsetIndex: true`) fetches one page per column instead of the group.
- **min/max statistics on the numeric columns outside `stats/*` only** (`episode_index`
  prunes row groups; the strings' and the per-episode statistics' own min/max would add
  megabytes to the footer and the column index for nothing).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:
    from pathlib import Path

GROUP_BYTES = 8 * 2**20
GROUP_ROWS_MIN = 128
GROUP_ROWS_MAX = 16_384
PAGE_BYTES = 16 * 2**10
DICTIONARY_BYTES = 32 * 2**10
WRITE_BATCH_ROWS = 32  # pages are cut between batches: small batches keep big rows' pages small


def group_rows(table: pa.Table) -> int:
    """Rows per row group: about `GROUP_BYTES` of the non-`stats/*` columns."""

    if table.num_rows == 0:
        return GROUP_ROWS_MIN
    shown = [c for c in table.column_names if not c.startswith("stats/")]
    per_row = max(table.select(shown).nbytes / table.num_rows, 1.0)
    return int(min(max(GROUP_BYTES / per_row, GROUP_ROWS_MIN), GROUP_ROWS_MAX))


def _numeric(t: pa.DataType) -> bool:
    return pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_boolean(t)


def write_options(table: pa.Table) -> dict[str, object]:
    """`pq.write_table` keywords of the layout for this table."""

    stats = [f.name for f in table.schema if not f.name.startswith("stats/") and _numeric(f.type)]
    return {
        "row_group_size": group_rows(table),
        "write_page_index": True,
        "data_page_size": PAGE_BYTES,
        "dictionary_pagesize_limit": DICTIONARY_BYTES,
        "write_batch_size": WRITE_BATCH_ROWS,
        "write_statistics": stats or False,
    }


def write(table: pa.Table, path: Path | str) -> None:
    """Write an episodes table (one file of `meta/episodes`) in the layout above."""

    pq.write_table(table, path, **write_options(table))  # type: ignore[arg-type]


def is_laid_out(path: Path | str) -> bool:
    """True when a file was written in this layout (it has an offset index: the earlier
    writers never wrote one), so a repair can skip it."""

    meta = pq.ParquetFile(path).metadata
    if meta.num_row_groups == 0 or meta.num_columns == 0:
        return True
    return meta.row_group(0).column(0).has_offset_index
