"""Batched SAM 3 instance centroids for the setup stage `hand_rotation` (`r4r.setup_hands`).

Runs in the SAM 3 environment (`$R4R_SAM3_PYTHON`; `transformers` is not an r4r dependency), on a
GPU, else on the CPU (fp32): `r4r.sam3_engine` (one model load for the whole selection; frames
seek-decoded by `workers` processes ahead of the GPU and batched across episodes; the prompt
embedded once; resize, normalise and the reduction to each instance's centroid, area and mask
box on the GPU; `torch.compile` and fp8 as `r4r.sam3_engine.defaults` reads them from the
environment). Centroids and areas are those of the masks upsampled to the frame, as the
processor's `post_process_instance_segmentation` gives them.

`size` must be a multiple of 336 (the backbone's windows are 24 patches of 14 px; other sizes
pad to the next multiple and cost as much). On hy-embodied (424 × 240 frames) 336 keeps the
stage's accuracy (2026-11-18: fresh clicks 10.0 px against 9.8 at SAM 3's native 1008, pass rate
within one episode) at a sixth of the forward cost.

    python -m r4r.rago.hands DATASET CAMERA SELECTION.json OUT.parquet [--prompt hand]
        [--size 336] [--batch 128] [--workers 32]

SELECTION.json: episode → frame indices (or setup → episode → frames, flattened). OUT.parquet
(read by `r4r.setup_hands.read_instances`):
one row per instance (`episode, frame, u, v, area, score, x0, y0, x1, y1`, frame pixels) and
one row with `u` null per frame without one; `OUT.json`: per-stage seconds, images and the
mean GPU utilisation.

"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

SIZE, BATCH, WORKERS = 336, 128, 32  # WORKERS: decode threads
COLUMNS = ("episode", "frame", "u", "v", "area", "score", "x0", "y0", "x1", "y1")


def flatten(selection: dict) -> dict[int, list[int]]:
    """episode → frames from either selection shape."""

    out: dict[int, list[int]] = {}
    for key, value in selection.items():
        if isinstance(value, dict):
            out.update({int(e): list(f) for e, f in value.items()})
        else:
            out[int(key)] = list(value)
    return out


def guarded[K](
    decode: Callable[[K], torch.Tensor],
    blank: Callable[[K], torch.Tensor],
    failed: dict[K, str],
    tries: int = 3,
    wait: float = 1.0,
) -> Callable[[K], torch.Tensor]:
    """`decode` tried `tries` times; a key that still fails gets `blank(key)` (black frames,
    so the stream's batches keep their shape) and its error in `failed`. One unreadable
    episode (or a mount read error) then costs that episode, not the job's whole slice."""

    def run(key: K) -> torch.Tensor:
        for attempt in range(tries):
            try:
                return decode(key)
            except Exception as error:  # any decoder or read error
                if attempt == tries - 1:
                    failed[key] = f"{type(error).__name__}: {error}"[:300]
                else:
                    time.sleep(wait * (1 + attempt))
        return blank(key)

    return run


class _Gpu(threading.Thread):
    """Mean GPU utilisation from `nvidia-smi`, sampled every second."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.samples: list[float] = []
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.wait(1.0):
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5, check=True,
                ).stdout  # fmt: skip
                self.samples.append(float(out.split()[0]))
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                pass


def run(
    root: Path,
    camera: str,
    selection: dict[int, list[int]],
    out: Path,
    prompt: str = "hand",
    size: int = SIZE,
    batch: int = BATCH,
    workers: int = WORKERS,
) -> dict[str, object]:
    """Instances of every selected frame into `out` (module doc); returns the timings."""

    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from r4r.data.lerobot import _root, keep_open, keyframes
    from r4r.sam3_engine import Sam3Engine, defaults, stream

    began = time.perf_counter()
    options = defaults()
    engine = Sam3Engine([prompt], size=size, want="instances", batch=batch, **options)  # type: ignore[arg-type]
    episodes = sorted(selection)

    def decode(e: int) -> torch.Tensor:
        keep_open(8)  # in each decode process: episodes of one file share its open container
        return keyframes(root, e, selection[e], [camera])[camera].permute(0, 2, 3, 1).contiguous()

    feature = _root(root).tables.features[f"observation.images.{camera}"]
    shape, names = feature.get("shape") or [0, 0, 0], feature.get("names") or []
    height, width = (shape[0], shape[1]) if names[:1] != ["channels"] else (shape[1], shape[2])

    def blank(e: int) -> torch.Tensor:
        return torch.zeros((len(selection[e]), height, width, 3), dtype=torch.uint8)

    # Episodes that could not be decoded: left out of `out` (no row, so a later run tries them)
    failed: dict[int, str] = {}
    load = time.perf_counter() - began
    warm = engine.warmup() if options["compile"] else 0.0
    rows: dict[str, list] = {c: [] for c in COLUMNS}
    gpu = _Gpu()
    gpu.start()
    work = time.perf_counter()
    for e, found in stream(engine, episodes, guarded(decode, blank, failed), workers=workers):
        if e in failed:
            continue
        for f, instances in zip(selection[e], found[prompt].instances, strict=True):
            for i in instances:
                values = (e, f, *i["c"], i["area"], i["score"], *i["bbox"])
                for c, value in zip(COLUMNS, values, strict=True):
                    rows[c].append(value)
            if not instances:
                for c in COLUMNS:
                    rows[c].append(e if c == "episode" else f if c == "frame" else None)
    gpu.stop.set()
    table = pa.table(
        {
            "episode": pa.array(rows["episode"], pa.int64()),
            "frame": pa.array(rows["frame"], pa.int64()),
            **{c: pa.array(rows[c], pa.float32()) for c in COLUMNS[2:]},
        }
    )
    tmp = out.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    tmp.replace(out)
    busy = sum(engine.clock.values())
    took = time.perf_counter() - work
    timings: dict[str, object] = {
        "episodes": len(episodes),
        "failed": len(failed),
        "failed_first": dict(list(failed.items())[:20]),
        "images": engine.frames,
        "work_s": round(took, 2),
        "load_s": round(load, 2),
        "warmup_s": round(warm, 2),
        "wait_s": round(took - busy, 2),
        **{f"{k}_s": round(v, 2) for k, v in engine.clock.items()},
        "gpu_util": round(float(np.mean(gpu.samples)), 1) if gpu.samples else None,
        "gpu": torch.cuda.get_device_name() if engine.device.startswith("cuda") else None,
        "dtype": str(engine.dtype).removeprefix("torch."),
        "size": size,
        "batch": batch,
        "compile": options["compile"],
        "fp8": options["fp8"],
    }
    out.with_suffix(".json").write_text(json.dumps(timings))
    return timings


def main() -> None:
    from r4r.cli import dataset_root

    args = sys.argv[1:]

    def option(name: str, default: str) -> str:
        return args[args.index(name) + 1] if name in args else default

    dataset, camera, selection, out = args[:4]
    timings = run(
        dataset_root(dataset), camera, flatten(json.loads(Path(selection).read_text())),
        Path(out), option("--prompt", "hand"), int(option("--size", str(SIZE))),
        int(option("--batch", str(BATCH))), int(option("--workers", str(WORKERS))),
    )  # fmt: skip
    print(json.dumps(timings), flush=True)


if __name__ == "__main__":
    main()
