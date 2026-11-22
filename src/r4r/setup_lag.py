"""Setup stage `lag` of `r4r produce`: a video/state time offset per setup, for the setups
whose episodes have none yet (lane02: the video lags the state by 0.3 s in most setups,
`priors/onboarding/agilex__cobot_magic.md`, "lane02 per-setup cam_high").

A setup is a run of the episodes table's `station.<camera>` key (else `station`). Per setup
with at least `min_episodes` episodes and no recorded attempt (`lag_episodes` null on its
episodes):

1. `samples` episodes spread over the setup are reconstructed (`r4r reconstruct
   --uncalibrated nan`, into a work folder under the output);
2. the windowed wrist-camera sync (`r4r.checks.windows.check`, never the first or last frame)
   classes each episode and gives its common offset (s);
3. with at least `min_measured` episodes classed `offset` or `in sync`, the setup's offset is
   their median, in frames at the dataset's rate, written as `time_offset` on every episode of
   the setup (the episode loader adds it to `kinematics.time_offset`, so the later stages and
   the reconstruction use it); `lag_episodes` records how many episodes measured it (0: none
   written, the setup keeps its current timing) so later runs do not try again.

Every attempt is appended to `<out>/setup-lag.jsonl`. Stages after this one in the config
(`silhouette`) read the written offsets.
"""

from __future__ import annotations

import json
import shutil
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from r4r.produce import SetupContext

COUNT = "lag_episodes"
OFFSET = "time_offset"
MEASURED = ("offset", "in sync")


@dataclass(frozen=True, slots=True)
class Options:
    """The stage's options in `priors/production.json` (`{"stage": "lag", ...}`)."""

    camera: str
    min_episodes: int = 10
    samples: int = 12
    min_measured: int = 3
    # Setups measured per run at most (0: all)
    limit: int = 0
    note: str = ""


def produce_stage(context: SetupContext, options: dict[str, object]) -> None:
    """`r4r produce`'s entry (`SETUP_STAGES["lag"]`): the setups of this worker's selection."""

    from r4r.produce import _locked

    o = Options(**options)  # type: ignore[arg-type]
    names, runs = todo(context.root, o, set(context.selection))
    print(f"setup lag {o.camera}: {len(names)} setups to measure")
    for name in names:
        record = measure(context, o, name, runs[name])
        from r4r.produce import stage_log

        with _locked(context.target / ".setup-lag.lock"):
            write(context.root, runs[name], record)
            with stage_log(context.target, "setup-lag").open("a") as log:
                log.write(json.dumps(record) + "\n")
        print(f"{name}: {json.dumps(record)}")


def todo(root: Path, o: Options, episodes: set[int]) -> tuple[list[str], dict[str, list[int]]]:
    """The setups of `episodes` with enough episodes and no recorded attempt, and every
    setup's episodes."""

    import pyarrow.parquet as pq

    from r4r.data.priors import episode_table_path
    from r4r.setup_silhouette import setup_runs

    runs, _ = setup_runs(root, o.camera)
    table = pq.read_table(episode_table_path(root))
    tried = set()
    if COUNT in table.column_names:
        tried = {
            int(e)
            for e, c in zip(table["episode"].to_pylist(), table[COUNT].to_pylist(), strict=True)
            if c is not None
        }
    names = [
        n
        for n, eps in runs.items()
        if len(eps) >= o.min_episodes and not episodes.isdisjoint(eps) and tried.isdisjoint(eps)
    ]
    return sorted(names, key=lambda n: runs[n][0])[: o.limit or None], runs


def measure(context: SetupContext, o: Options, name: str, episodes: list[int]) -> dict:
    """One setup's offset (module doc, steps 1-3) as its log record."""

    from r4r.checks import windows
    from r4r.checks.scene import scenes_from_shard
    from r4r.cli import Reconstruct, _setup_sample
    from r4r.data.lerobot import frame_rate
    from r4r.reconstruction import shard_path

    began = time.process_time()
    chosen = _setup_sample(episodes, o.samples, False)
    work = context.target / f".setup-lag-{name}"
    Reconstruct(
        context.dataset, work, episodes=tuple(chosen), shard_size=len(chosen), uncalibrated="nan"
    ).run()
    fps = frame_rate(context.root)
    shard = shard_path(work / context.root.parent.parent.name / context.root.name, 0)
    rows = []
    for scene in scenes_from_shard(shard, None, context.dataset) if shard.exists() else ():
        try:
            row = windows.check(scene, context.root, fps)
        except Exception as error:  # one bad episode must not stop the setup
            print(f"episode {scene.episode}: lag failed: {type(error).__name__}: {error}")
            continue
        rows.append({"episode": scene.episode, "class": row["detail"], "s": row["score"]})
    shutil.rmtree(work, ignore_errors=True)
    found = [r["s"] for r in rows if r["class"] in MEASURED]
    measured = len(found) >= o.min_measured
    return {
        "setup": name,
        "camera": o.camera,
        "episodes": rows,
        "lag_episodes": len(found) if measured else 0,
        "time_offset": round(statistics.median(found) * fps, 3) if measured else None,
        "cpu_s": round(time.process_time() - began, 1),
    }


def write(root: Path, episodes: list[int], record: dict) -> None:
    """A setup's record into the episodes table (every row of its episodes): `time_offset`
    (frames, only when measured) and `lag_episodes`."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    table = pq.read_table(path)
    mine = set(episodes)
    numbers = [int(e) for e in table["episode"].to_pylist()]
    values = {COUNT: (pa.int64(), record["lag_episodes"])}
    if record["time_offset"] is not None:
        values[OFFSET] = (pa.float64(), record["time_offset"])
    for column, (kind, value) in values.items():
        old = table[column].to_pylist() if column in table.column_names else [None] * len(numbers)
        array = pa.array([value if e in mine else v for e, v in zip(numbers, old, strict=True)])
        array = array.cast(kind)
        if column in table.column_names:
            table = table.set_column(table.column_names.index(column), column, array)
        else:
            table = table.append_column(column, array)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)
