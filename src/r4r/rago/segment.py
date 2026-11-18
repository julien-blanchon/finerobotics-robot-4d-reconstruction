"""Robot masks from a text-prompted segmentation model (SAM 3), for `r4r silhouette --masks`.

Background subtraction fails where moved objects fill the change mask (a bag lifted by both
arms) or where lighting and writing change more than the robot does. SAM 3 segments "robot
arm" in each frame without a camera prior. The model and `transformers` (≥ 5 for `Sam3Model`)
are not r4r dependencies: this module runs in a separate environment on a GPU.

    python -m r4r.rago.segment DATASET CAMERA SELECTION.json OUTDIR [--prompt "robot arm"] [--soft]
        [--instances]

`SELECTION.json` (`r4r silhouette … --select`): setup → episode → frame indices. Writes
`OUTDIR/<setup>.npz`: per episode `e<episode>` the masks bit-packed along the width
`[F, H, ⌈W/8⌉]`, `e<episode>_frames` and `e<episode>_width`; with `--soft` also
`e<episode>_p`, the robot probability [F, H, W] uint8 (×255, the share of `SOFT` pixel
thresholds the pixel passes). One file per setup (scratch
inodes). `--instances` writes `OUTDIR/<setup>.json` instead: per episode and frame, each instance's
centroid `c` (u, v), `area` (px), `score` and `bbox` (setup stage `hand_rotation`).

Ref: SAM 3 (Meta, 2025), `facebook/sam3` on the Hugging Face hub
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

MODEL = "facebook/sam3"
# Instances above this score are the robot; pixels above this probability belong to them
SCORE, PIXEL = 0.4, 0.5
MIN_AREA = 15  # instances smaller than this (px) are not reported by `--instances`
# Frames per forward pass (`R4R_SAM3_BATCH`: larger on a GPU with the memory for it)
BATCH = int(os.environ.get("R4R_SAM3_BATCH", "8"))
AHEAD = 4


# Pixel thresholds whose passing share is a soft mask's probability (`--soft`)
SOFT = (0.1, 0.3, 0.5, 0.7, 0.9)


def read(path: Path, soft: bool = False) -> dict[int, dict[int, np.ndarray]]:
    """A setup's masks: episode → frame index → [H, W] uint8 (255 on the robot); `soft`: the
    stored robot probability (×255) instead, where the file has it."""

    stored = np.load(path)
    out: dict[int, dict[int, np.ndarray]] = {}
    for key in stored.files:
        if not key[1:].isdigit():
            continue
        frames = stored[f"{key}_frames"].tolist()
        if soft and f"{key}_p" in stored.files:
            out[int(key[1:])] = dict(zip(frames, stored[f"{key}_p"], strict=True))
            continue
        width = int(stored[f"{key}_width"])
        bits = np.unpackbits(stored[key], axis=-1)[..., :width]
        out[int(key[1:])] = {f: b * 255 for f, b in zip(frames, bits, strict=True)}
    return out


def instance_stats(found: list[dict]) -> list[list[dict]]:
    """Per image, each SAM 3 instance's centroid, area, score and box (frame px); instances
    under `MIN_AREA` pixels are left out."""

    out = []
    for instances in found:
        stats = []
        masks = instances["masks"].bool().cpu().numpy()
        scores = instances["scores"].float().cpu().numpy()
        for mask, score in zip(masks, scores, strict=True):
            v, u = np.nonzero(mask)
            if u.size < MIN_AREA:
                continue
            stats.append(
                {
                    "c": [round(float(u.mean()), 2), round(float(v.mean()), 2)],
                    "area": u.size,
                    "score": round(float(score), 3),
                    "bbox": [int(u.min()), int(v.min()), int(u.max()), int(v.max())],
                }
            )
        out.append(stats)
    return out


def segmenter(
    prompt: str, device: str = "", soft: bool = False, per_instance: bool = False
) -> Callable[[np.ndarray], np.ndarray]:
    """A function from RGB frames [N, H, W, 3] uint8 to robot masks [N, H, W] bool: the union
    of SAM 3's instances for `prompt` (bf16 on a GPU that has it, else fp32; `device` default:
    `cuda` when there is one, else `cpu`); `soft`: [N, H, W] float, the share of the `SOFT`
    pixel thresholds the union passes."""

    import torch

    # Not an r4r dependency: the module runs in the SAM 3 environment
    from transformers import Sam3Model, Sam3Processor  # type: ignore[pyrefly:missing-import]

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    half = device.startswith("cuda") and torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if half else torch.float32
    print(f"SAM 3 on {device} ({dtype}), batch {BATCH}", flush=True)
    model = Sam3Model.from_pretrained(MODEL, torch_dtype=dtype).to(device).eval()
    processor = Sam3Processor.from_pretrained(MODEL)

    def masks(images: np.ndarray) -> np.ndarray:
        if per_instance:  # per image, the instances' statistics (`instance_stats`)
            stats: list = []
            for start in range(0, len(images), BATCH):
                chunk = list(images[start : start + BATCH])
                inputs = processor(images=chunk, text=[prompt] * len(chunk), return_tensors="pt")
                inputs = {
                    k: v.to(device, dtype) if torch.is_floating_point(v) else v.to(device)
                    for k, v in inputs.items()
                }
                with torch.no_grad():
                    outputs = model(**inputs)
                found = processor.post_process_instance_segmentation(
                    outputs,
                    threshold=SCORE,
                    mask_threshold=PIXEL,
                    target_sizes=inputs["original_sizes"].tolist(),
                )
                stats += instance_stats(found)
            return stats  # type: ignore[return-value]
        levels = SOFT if soft else (PIXEL,)
        out = np.zeros(images.shape[:3], np.float32)
        for start in range(0, len(images), BATCH):
            chunk = list(images[start : start + BATCH])
            inputs = processor(images=chunk, text=[prompt] * len(chunk), return_tensors="pt")
            inputs = {
                k: v.to(device, dtype) if torch.is_floating_point(v) else v.to(device)
                for k, v in inputs.items()
            }
            with torch.no_grad():
                outputs = model(**inputs)
            for level in levels:
                found = processor.post_process_instance_segmentation(
                    outputs,
                    threshold=SCORE,
                    mask_threshold=level,
                    target_sizes=inputs["original_sizes"].tolist(),
                )
                for i, instances in enumerate(found):
                    if len(instances["masks"]):
                        out[start + i] += instances["masks"].bool().any(0).cpu().numpy()
        out /= len(levels)
        return out if soft else out > 0.5

    return masks


def main() -> None:
    from r4r.cli import dataset_root
    from r4r.data.lerobot import keyframes

    args = sys.argv[1:]
    prompt = args[args.index("--prompt") + 1] if "--prompt" in args else "robot arm"
    dataset, camera, selection, outdir = args[:4]
    root, folder = dataset_root(dataset), Path(outdir)
    folder.mkdir(parents=True, exist_ok=True)
    soft = "--soft" in args
    instances = "--instances" in args
    suffix = ".json" if instances else ".npz"
    todo = [
        (setup, episodes)
        for setup, episodes in json.loads(Path(selection).read_text()).items()
        if not (folder / f"{setup}{suffix}").exists()
    ]
    if not todo:
        return
    segment = segmenter(prompt, soft=soft, per_instance=instances)
    work = [(setup, int(e), frames) for setup, episodes in todo for e, frames in episodes.items()]

    def decode(item: tuple[str, int, list[int]]) -> np.ndarray:
        _, episode, frames = item
        return keyframes(root, episode, frames, [camera])[camera].permute(0, 2, 3, 1).numpy()

    # The next episodes' frames are decoded while the model masks this one's (at most
    # `AHEAD` episodes ahead)
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    pool, queue, pending = ThreadPoolExecutor(2), deque(), iter(work)
    for item in itertools.islice(pending, AHEAD):
        queue.append(pool.submit(decode, item))
    for setup, episodes in todo:
        path = folder / f"{setup}{suffix}"
        start, arrays = time.perf_counter(), {}
        found: dict[str, dict[str, list]] = {}
        for episode, frames in episodes.items():
            images = queue.popleft().result()
            for item in itertools.islice(pending, 1):
                queue.append(pool.submit(decode, item))
            masks = segment(images)
            if instances:
                found[str(episode)] = {str(f): m for f, m in zip(frames, masks, strict=True)}
                continue
            if soft:
                arrays[f"e{episode}_p"] = np.round(masks * 255).astype(np.uint8)
                masks = masks > 0.5
            arrays[f"e{episode}"] = np.packbits(masks, axis=-1)
            arrays[f"e{episode}_frames"] = np.array(frames)
            arrays[f"e{episode}_width"] = np.array(masks.shape[-1])
        if instances:
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(found))
            tmp.replace(path)
        else:
            np.savez_compressed(path, **arrays)
        print(f"{setup}: {len(episodes)} episodes in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
