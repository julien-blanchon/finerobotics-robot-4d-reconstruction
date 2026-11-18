"""`r4r produce` setup stage `legged_odometry`: the per-episode record of the legged odometry.

Every episode of the `stations` (default `walking`) whose priors give `base_odometry` kind
`legged` and that has no `odometry_fit` in the episodes table yet: the odometry is run from
the recorded state alone (no video, ~0.1 CPU-s; `r4r.odometry.legged`) and its outcome written
to the table, on every row of the episode:

- `odometry_fit`: `ok`, or `flagged: <reasons>` (the reconstruction then fails the episode with
  the same reasons: its base is not calibrated), or `failed: <error>`;
- `odometry_path_m` (distance walked, 1 s moving average), `odometry_displacement_m` (start to
  end) and `odometry_duration_s`, on the usable frames.

The reconstruction does not read these columns: it computes the same odometry when it loads the
episode (deterministic, cheap) and writes `observation.base.pose` from it. The columns give the
dataset's walking hours and flagged share without reconstructing, and mark what was tried.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from r4r.produce import SetupContext

STATUS = "odometry_fit"
COLUMNS = ("odometry_path_m", "odometry_displacement_m", "odometry_duration_s")


def todo(table_path: Path, episodes: tuple[int, ...], stations: tuple[str, ...]) -> list[int]:
    """The episodes of `episodes` in one of `stations` with no recorded attempt."""

    import pyarrow.parquet as pq

    table = pq.read_table(table_path)
    names = table.column_names
    status = table[STATUS].to_pylist() if STATUS in names else [None] * table.num_rows
    numbers = [int(e) for e in table["episode"].to_pylist()]
    tried = {e for e, s in zip(numbers, status, strict=True) if s}
    keep = {
        e for e, s in zip(numbers, table["station"].to_pylist(), strict=True) if s in stations
    }
    return [e for e in episodes if e in keep and e not in tried]


def run_episode(root: Path, number: int) -> dict[str, Any]:
    """One episode's odometry outcome (module doc) as a record."""

    from r4r.data.lerobot import episode_legged_odometry

    try:
        odometry = episode_legged_odometry(root, number)
    except Exception as error:  # one bad episode must not stop the others
        return {"episode": number, "status": f"failed: {type(error).__name__}: {error}"}
    status = f"flagged: {'; '.join(odometry.flags)}" if odometry.flags else "ok"
    stats = {k: round(v, 4) for k, v in odometry.stats.items()}
    return {"episode": number, "status": status, **stats}


def write(table_path: Path, results: list[dict[str, Any]]) -> None:
    """Results into the episodes table (every row of each episode); other episodes keep
    their values."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(table_path)
    by = {int(r["episode"]): r for r in results}
    episodes = [int(e) for e in table["episode"].to_pylist()]
    values: dict[str, tuple[pa.DataType, dict[int, object]]] = {
        STATUS: (pa.string(), {e: r["status"] for e, r in by.items()})
    }
    for name in COLUMNS:
        key = name.removeprefix("odometry_")
        values[name] = (pa.float64(), {e: r.get(key) for e, r in by.items()})
    for name, (kind, new) in values.items():
        old = table[name].to_pylist() if name in table.column_names else [None] * len(episodes)
        array = pa.array([new.get(e, v) for e, v in zip(episodes, old, strict=True)], kind)
        if name in table.column_names:
            table = table.set_column(table.column_names.index(name), name, array)
        else:
            table = table.append_column(name, array)
    tmp = table_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    tmp.replace(table_path)


def produce_stage(context: SetupContext, options: dict[str, Any]) -> None:
    """`r4r produce` setup stage `legged_odometry` (module doc): this worker's untried
    episodes. Options: `stations` (default `["walking"]`)."""

    from r4r.data.priors import episode_table_path
    from r4r.produce import _locked

    unknown = set(options) - {"stations"}
    if unknown:
        raise ValueError(f"legged_odometry: unknown options {sorted(unknown)}")
    stations = tuple(options.get("stations", ("walking",)))
    path = episode_table_path(context.root)
    pending = todo(path, context.episodes, stations)
    print(f"legged_odometry: {len(pending)} episodes")
    results, log = [], context.target / "legged-odometry.jsonl"
    for number in pending:
        results.append(run_episode(context.root, number))
        if len(results) % 200 == 0 or number == pending[-1]:
            with _locked(context.target / ".legged-odometry.lock"):
                write(path, results)
                with log.open("a") as handle:
                    handle.writelines(json.dumps(x) + "\n" for x in results)
            flagged = sum(r["status"] != "ok" for r in results)
            print(f"legged_odometry: {len(results)} written, {flagged} flagged or failed")
            results = []
