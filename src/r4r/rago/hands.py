"""Batched SAM 3 instance centroids for the setup stage `hand_rotation` (`r4r.setup_hands`).

Runs in the SAM 3 environment (`$R4R_SAM3_PYTHON`; `transformers` is not an r4r dependency), on a
GPU (bf16 where the GPU has it, else fp32), else on the CPU (fp32). One process loads the model
once and works through a whole selection:

- frames are decoded by `workers` DataLoader processes (each seeks to the frames it needs,
  `r4r.data.lerobot.keyframes`), prefetched and pinned, so decoding overlaps the GPU;
- resizing to `size` × `size` and normalising run on the GPU; the text prompt is embedded once;
- images of many episodes go through the model `batch` at a time (bf16);
- masks are thresholded at the mask decoder's own resolution and reduced on the GPU to each
  instance's centroid, area and box: nothing full-size leaves the GPU.

`size` must be a multiple of 336 (the backbone's windows are 24 patches of 14 px; other sizes
pad to the next multiple and cost as much). On hy-embodied (424 × 240 frames) 336 keeps the
stage's accuracy (2026-11-18: fresh clicks 10.0 px against 9.8 at SAM 3's native 1008, pass rate
within one episode) at a sixth of the forward cost.

    python -m r4r.rago.hands DATASET CAMERA SELECTION.json OUT.parquet [--prompt hand]
        [--size 336] [--batch 64] [--workers 4]

SELECTION.json: episode → frame indices (or setup → episode → frames, flattened). OUT.parquet
(read by `r4r.setup_hands.read_instances`):
one row per instance (`episode, frame, u, v, area, score, x0, y0, x1, y1`, frame pixels) and
one row with `u` null per frame without one; `OUT.json`: per-stage seconds, images and the
mean GPU utilisation.

This module is the stage's interface to SAM 3; a shared, faster engine can replace its body.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

SCORE, PIXEL = 0.4, 0.5  # as `r4r.rago.segment`
MIN_AREA = 15  # px; smaller instances are not reported
SIZE, BATCH, WORKERS = 336, 64, 4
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


def run(  # noqa: C901 (one pipeline: load, decode, infer, reduce, write)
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
    import torch.nn.functional as fn
    from torch.utils.data import DataLoader, Dataset
    from transformers import (  # type: ignore[pyrefly:missing-import]
        Sam3Config,
        Sam3Model,
        Sam3Processor,
    )

    from r4r.data.lerobot import keyframes

    from .segment import MODEL

    began = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    half = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if half else torch.float32  # T4 and CPU: fp32
    config = Sam3Config.from_pretrained(MODEL)
    config.image_size = size
    model = Sam3Model.from_pretrained(MODEL, config=config, torch_dtype=dtype)
    model = model.to(device).eval()
    processor = Sam3Processor.from_pretrained(MODEL)
    tokens = processor(text=[prompt], return_tensors="pt")
    mask = tokens["attention_mask"].to(device)
    with torch.inference_mode():
        text = model.get_text_features(
            input_ids=tokens["input_ids"].to(device), attention_mask=mask, return_dict=True
        ).pooler_output
    mean = torch.tensor(processor.image_processor.image_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_processor.image_std, device=device).view(1, 3, 1, 1)

    class Prompt:  # `text_embeds` as the model reads it, one row per image
        def __init__(self, n: int) -> None:
            self.pooler_output = text.expand(n, -1, -1)

    episodes = sorted(selection)

    class Frames(Dataset):
        def __len__(self) -> int:
            return len(episodes)

        def __getitem__(self, index: int) -> tuple[int, list[int], torch.Tensor, float]:
            t = time.perf_counter()
            e = episodes[index]
            images = keyframes(root, e, selection[e], [camera])[camera]
            return e, selection[e], images, time.perf_counter() - t

    def sync() -> None:
        if device == "cuda":
            torch.cuda.synchronize()

    clock = dict.fromkeys(("load", "wait", "decode", "pre", "forward", "post"), 0.0)
    clock["load"] = time.perf_counter() - began
    rows: dict[str, list] = {c: [] for c in COLUMNS}
    images_done = 0

    def infer(items: list[tuple[int, list[int], torch.Tensor, float]]) -> None:
        nonlocal images_done
        x = torch.cat([i[2] for i in items])
        h_img, w_img = x.shape[-2:]
        t = time.perf_counter()
        x = x.to(device, non_blocking=True).float()
        x = fn.interpolate(x, (size, size), mode="bilinear", align_corners=False, antialias=True)
        x = ((x / 255.0 - mean) / std).to(dtype)
        sync()
        clock["pre"] += time.perf_counter() - t
        t = time.perf_counter()
        with torch.inference_mode():
            found = model(
                pixel_values=x, text_embeds=Prompt(len(x)), attention_mask=mask.expand(len(x), -1)
            )
        sync()
        clock["forward"] += time.perf_counter() - t
        t = time.perf_counter()
        score = found.pred_logits.float().sigmoid()
        if found.presence_logits is not None:
            score = score * found.presence_logits.float().sigmoid()
        masks = (found.pred_masks.float().sigmoid() > PIXEL).float()  # [B, Q, h, w]
        h, w = masks.shape[-2:]
        ys = (torch.arange(h, device=device) + 0.5) * (h_img / h) - 0.5
        xs = (torch.arange(w, device=device) + 0.5) * (w_img / w) - 0.5
        cells = masks.sum((-1, -2)).clamp(min=1)
        u = (masks.sum(-2) * xs).sum(-1) / cells
        v = (masks.sum(-1) * ys).sum(-1) / cells
        area = cells * (h_img / h) * (w_img / w)
        keep = (score > SCORE) & (area >= MIN_AREA)
        box = found.pred_boxes.float() * torch.tensor([w_img, h_img, w_img, h_img], device=device)
        values = [a.cpu().numpy() for a in (keep, u, v, area, score, box)]
        clock["post"] += time.perf_counter() - t
        keep_, u_, v_, area_, score_, box_ = values
        image = 0
        for e, frames, _, _ in items:
            for f in frames:
                kept = np.flatnonzero(keep_[image])
                for q in kept:
                    for c, value in zip(
                        COLUMNS,
                        (e, f, u_[image, q], v_[image, q], area_[image, q], score_[image, q],
                         *box_[image, q]),
                        strict=True,
                    ):  # fmt: skip
                        rows[c].append(value)
                if not len(kept):
                    for c in COLUMNS:
                        rows[c].append(e if c == "episode" else f if c == "frame" else None)
                image += 1
        images_done += len(x)

    gpu = _Gpu()
    gpu.start()
    loader = DataLoader(
        Frames(), batch_size=None, num_workers=workers, pin_memory=True,
        prefetch_factor=4 if workers else None,
    )  # fmt: skip
    work = time.perf_counter()
    pending: list = []
    count = 0
    stream = iter(loader)
    for _ in range(len(episodes)):
        t = time.perf_counter()
        item = next(stream)
        clock["wait"] += time.perf_counter() - t
        clock["decode"] += item[3]
        pending.append(item)
        count += len(item[1])
        if count >= batch:
            infer(pending)
            pending, count = [], 0
    if pending:
        infer(pending)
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
    timings: dict[str, object] = {
        "episodes": len(episodes),
        "images": images_done,
        "work_s": round(time.perf_counter() - work, 2),
        **{f"{k}_s": round(v, 2) for k, v in clock.items()},
        "gpu_util": round(float(np.mean(gpu.samples)), 1) if gpu.samples else None,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "threads": torch.get_num_threads(),
        "dtype": str(dtype).removeprefix("torch."),
        "size": size,
        "batch": batch,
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
