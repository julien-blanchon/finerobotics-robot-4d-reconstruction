"""The wrist-view gripper check (`r4r.checks.gripper_view`) over many episodes, as production runs
it: the CPU `crops` on worker processes, SAM 3 in its own environment on each chunk of crops as
soon as it is written (one model load, batches across episodes), `decide` on every chunk whose
masks are there; disk use bounded (chunks deleted once decided).

    python -m r4r.checks.gripper_run run ROOT FOLDER --episodes-from FILE \\
        [--sizes 672] [--workers 4] [--chunk 16] [--python $R4R_SAM3_PYTHON]
    python -m r4r.checks.gripper_run stream FOLDER --sizes 672     # the SAM 3 side (run starts it)

`run` writes `FOLDER/gripper_view.<size>.parquet` per SAM 3 input size (one row per episode and
checked arm, `decide`'s columns) and `FOLDER/run.json` (seconds per stage, episodes, failures);
the first size is the published one. The HF runner (`jupiter/hf/r4r_hf.py gripper`) copies it
next to a produce run's shards as `gripper_view-<job>.parquet`, which the export reads.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from r4r.checks.gripper_view import PROMPTS, ViewConfig, crops, decide, masks_of

if TYPE_CHECKING:
    from concurrent.futures import Future

log = logging.getLogger(__name__)

SIZE = 672  # SAM 3 input for the 192 px crops: at 336 jaws are lost (`docs/production.md`)
COLUMNS = {
    "episode": "int64", "arm": "string", "verdict": "string", "frames": "int64",
    "readable": "int64", "disagree": "int64", "median_error_m": "double",
}  # fmt: skip


def _quiet() -> None:
    """A crops worker: one thread (the job runs one worker per core)."""

    import cv2
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    logging.disable(logging.WARNING)


def crop_chunk(
    root: Path, numbers: list[int], path: Path, frames: int
) -> tuple[int, list[int], float]:
    """`crops` of `numbers` into `path` (written whole or not at all): (rows, episodes that
    failed, CPU seconds). A failing chunk is redone per episode, so one bad episode costs only
    itself."""

    from r4r.data.lerobot import keep_open

    keep_open(8)  # contiguous episodes share their video files
    began = time.process_time()
    config = ViewConfig(frames=frames)
    failed: list[int] = []
    try:
        found = crops(root, numbers, config)
    except Exception:  # any episode-level failure: retried one by one
        parts = []
        for number in numbers:
            try:
                parts.append(crops(root, [number], config))
            except Exception:
                log.exception("episode %d", number)
                failed.append(number)
        parts = [p for p in parts if p]
        found = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}
    if found:
        temporary = path.with_name(f"tmp-{path.name}")  # out of the `crops-*` glob until whole
        np.savez(temporary, **found)
        temporary.replace(path)
    return len(found.get("episode", [])), failed, time.process_time() - began


def masks_path(folder: Path, size: int, chunk: Path) -> Path:
    return folder / f"masks-{size}-{chunk.stem.split('-')[-1]}.npz"


def batch_at(batch: int, size: int) -> int:
    """Crops per forward at `size` for `batch` at 336 px: the same activation memory (a T4 holds
    128 at 336, not at 672)."""

    return max(1, round(batch * (336 / size) ** 2))


def stream(folder: Path, sizes: list[int], batch: int = 128) -> None:
    """SAM 3 side (SAM 3 environment): every `crops-*.npz` written into `folder`, masked at each
    size into `masks-<size>-*.npz`, until `crops.done` exists and no chunk is left; seconds in
    `segment.json`. `batch`: crops per forward at 336 px (`batch_at`)."""

    from r4r.sam3_engine import Sam3Engine, defaults

    began = time.time()
    options = defaults() | {"compile": os.environ.get("R4R_SAM3_COMPILE", "0") not in ("0", "")}
    engines = {
        s: Sam3Engine(list(PROMPTS), size=s, want="masks", batch=batch_at(batch, s), **options)
        for s in sizes
    }
    record: dict = {"load_s": round(time.time() - began, 1), "chunks": 0, "crops": 0, "idle_s": 0.0}
    seconds = dict.fromkeys(sizes, 0.0)
    seen: set[str] = set()
    while True:
        last = (folder / "crops.done").exists()
        ready = sorted(p for p in folder.glob("crops-*.npz") if p.name not in seen)
        if not ready:
            if last:
                break
            time.sleep(0.2)
            record["idle_s"] += 0.2
            continue
        for path in ready:
            images = np.load(path)["image"]
            for size, engine in engines.items():
                t = time.time()
                masks = masks_of(engine, images)
                seconds[size] += time.time() - t
                target = masks_path(folder, size, path)
                np.savez(target.with_name(f"tmp-{target.name}"), **masks)
                target.with_name(f"tmp-{target.name}").replace(target)
            seen.add(path.name)
            record["chunks"] += 1
            record["crops"] += len(images)
    record |= {
        "segment_s": {str(s): round(v, 1) for s, v in seconds.items()},
        "clock": {str(s): {k: round(v, 1) for k, v in e.clock.items()} for s, e in engines.items()},
        "device": str(options["device"]),
        "compile": bool(options["compile"]),
        "idle_s": round(record["idle_s"], 1),
        "total_s": round(time.time() - began, 1),
    }
    (folder / "segment.json").write_text(json.dumps(record))


def decide_chunk(path: Path, masks: list[Path]) -> tuple[list[list[dict]], float]:
    """`decide` of a chunk's crops for each size's masks, its files then deleted: (rows per
    size, CPU seconds)."""

    began = time.process_time()
    found = [decide(path, m) for m in masks]
    for m in [*masks, path]:
        m.unlink()
    return found, time.process_time() - began


def _finished(futures: dict[int, Future]) -> list[tuple[int, Any]]:
    """The finished futures' (key, result), taken out of `futures`."""

    return [(k, futures.pop(k).result()) for k in [k for k, f in futures.items() if f.done()]]


def run(
    root: Path,
    numbers: list[int],
    folder: Path,
    sizes: list[int],
    *,
    workers: int = 1,
    chunk: int = 16,
    frames: int = 8,
    python: str = "",
    batch: int = 128,
) -> dict[int, list[dict]]:
    """The check over `numbers` (module doc): per size, `decide`'s rows."""

    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "crops.done").unlink(missing_ok=True)
    began = time.time()
    command = [python or sys.executable, "-m", "r4r.checks.gripper_run", "stream", str(folder)]
    engine = subprocess.Popen([*command, "--sizes", *map(str, sizes), "--batch", str(batch)])
    chunks = [numbers[i : i + chunk] for i in range(0, len(numbers), chunk)]
    rows: dict[int, list[dict]] = {s: [] for s in sizes}
    record: dict = {
        "episodes": len(numbers),
        "chunks": len(chunks),
        "failed": [],
        "crops": 0,
        "cpu_s": 0.0,
    }
    decide_s, queued, written, finished = 0.0, 0, set(), 0
    cropping: dict = {}
    deciding: dict = {}
    # at most `2 · workers` chunks between crops and decided: the disk holds only those
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_quiet) as pool:
        while finished < len(chunks):
            while (
                queued < len(chunks) and len(cropping) + len(written) + len(deciding) < 2 * workers
            ):
                path = folder / f"crops-{queued:05d}.npz"
                cropping[queued] = pool.submit(crop_chunk, root, chunks[queued], path, frames)
                queued += 1
            for k, (count, failed, cpu) in _finished(cropping):
                record["failed"] += failed
                record["crops"] += count
                record["cpu_s"] += cpu
                if count:
                    written.add(k)
                else:
                    finished += 1
            for k in sorted(written):
                path = folder / f"crops-{k:05d}.npz"
                masks = [masks_path(folder, s, path) for s in sizes]
                if all(m.exists() for m in masks):
                    deciding[k] = pool.submit(decide_chunk, path, masks)
                    written.discard(k)
            for _, (found, seconds) in _finished(deciding):
                for size, part in zip(sizes, found, strict=True):
                    rows[size] += part
                decide_s += seconds
                finished += 1
                log.info(
                    "%d / %d chunks decided, %.0f s", finished, len(chunks), time.time() - began
                )
            if queued == len(chunks) and not cropping:
                (folder / "crops.done").touch()
            if engine.poll():
                raise SystemExit(f"SAM 3 stream failed ({engine.returncode})")
            time.sleep(0.1)
    (folder / "crops.done").touch()
    record |= {"cpu_s": round(record["cpu_s"], 1), "decide_s": round(decide_s, 1)}
    _close(engine, folder, record, began)
    return rows


def _close(engine: subprocess.Popen, folder: Path, record: dict, began: float) -> None:
    """Wait for the SAM 3 side, then `run.json` with its seconds."""

    if engine.wait():
        raise SystemExit(f"SAM 3 stream failed ({engine.returncode})")
    record["wall_s"] = round(time.time() - began, 1)
    record["segment"] = json.loads((folder / "segment.json").read_text())
    (folder / "run.json").write_text(json.dumps(record))


def write_rows(rows: list[dict], path: Path) -> None:
    """`decide`'s rows as parquet, with its columns even when empty (no checked arm)."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([(k, pa.type_for_alias(v)) for k, v in COLUMNS.items()])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("run")
    p.add_argument("root")
    p.add_argument("folder")
    p.add_argument("--episodes-from", required=True, help="a file of episode numbers")
    p.add_argument("--sizes", type=int, nargs="+", default=[SIZE])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--frames", type=int, default=ViewConfig().frames)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--python", default=os.environ.get("R4R_SAM3_PYTHON", ""))
    p = sub.add_parser("stream")
    p.add_argument("folder")
    p.add_argument("--sizes", type=int, nargs="+", default=[SIZE])
    p.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.stage == "stream":
        stream(Path(args.folder), args.sizes, args.batch)
        return
    numbers = [int(x) for x in Path(args.episodes_from).read_text().split()]
    folder = Path(args.folder)
    found = run(
        Path(args.root), numbers, folder, args.sizes, workers=args.workers, chunk=args.chunk,
        frames=args.frames, python=args.python, batch=args.batch,
    )  # fmt: skip
    for size, rows in found.items():
        write_rows(rows, folder / f"gripper_view.{size}.parquet")
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
        print(f"{size}: {json.dumps(counts)}", file=sys.stderr)


if __name__ == "__main__":
    main()
