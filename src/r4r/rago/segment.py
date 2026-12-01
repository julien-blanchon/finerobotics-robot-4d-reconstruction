"""Robot masks from a text-prompted segmentation model (SAM 3), for `r4r silhouette --masks`.

Background subtraction fails where moved objects fill the change mask (a bag lifted by both
arms) or where lighting and writing change more than the robot does. SAM 3 segments "robot
arm" in each frame without a camera prior. The model and `transformers` (≥ 5 for `Sam3Model`)
are not r4r dependencies: this module runs in a separate environment on a GPU.

    python -m r4r.rago.segment DATASET CAMERA SELECTION.json OUTDIR [--prompt "robot arm"] [--soft]

`SELECTION.json` (`r4r silhouette … --select`): setup → episode → frame indices. Writes
`OUTDIR/<setup>.npz`: per episode `e<episode>` the masks bit-packed along the width
`[F, H, ⌈W/8⌉]`, `e<episode>_frames` and `e<episode>_width`; with `--soft` also
`e<episode>_p`, the robot probability [F, H, W] uint8 (×255, the share of `SOFT` pixel
thresholds the pixel passes). One file per setup (scratch
inodes).

Ref: SAM 3 (Meta, 2025), `facebook/sam3` on the Hugging Face hub
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from r4r.sam3_engine import Sam3Engine

MODEL = "facebook/sam3"
# Instances above this score are the robot; pixels above this probability belong to them
SCORE, PIXEL = 0.4, 0.5
# Frames per forward pass (`R4R_SAM3_BATCH`: larger on a GPU with the memory for it)
BATCH = int(os.environ.get("R4R_SAM3_BATCH", "32"))
# Backbone input side (`R4R_SAM3_SIZE`): robot-arm masks lose a sixth of their IoU at 672 and
# a quarter at 336 against SAM 3's native 1008 (docs/production.md, 'SAM 3 engine')
SIZE = int(os.environ.get("R4R_SAM3_SIZE", "1008"))
WORKERS = int(os.environ.get("R4R_SAM3_WORKERS", "32"))  # decode threads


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


def segmenter(
    prompt: str, device: str = "", soft: bool = False
) -> Callable[[np.ndarray], np.ndarray]:
    """A function from RGB frames [N, H, W, 3] uint8 to robot masks [N, H, W] bool: the union
    of SAM 3's instances for `prompt` (`r4r.sam3_engine` at `SIZE`; `device` default: `cuda`
    when there is one, else `cpu`); `soft`: [N, H, W] float, the share of the `SOFT` pixel
    thresholds the union passes."""

    return _masks(_engine(prompt, device, soft), prompt, soft)


def _engine(prompt: str, device: str = "", soft: bool = False) -> Sam3Engine:
    from r4r.sam3_engine import Sam3Engine, defaults

    options = defaults(device)
    want = "soft" if soft else "masks"
    engine = Sam3Engine([prompt], size=SIZE, want=want, batch=BATCH, **options)  # type: ignore[arg-type]
    print(f"SAM 3 on {engine.device} ({engine.dtype}), size {SIZE}, batch {BATCH}, {options}")
    return engine


def _masks(engine: Sam3Engine, prompt: str, soft: bool) -> Callable[[np.ndarray], np.ndarray]:
    def masks(images: np.ndarray) -> np.ndarray:
        found = engine(list(images))[prompt]
        return np.stack(found.soft if soft else found.masks)

    return masks


def main() -> None:
    from r4r.cli import dataset_root
    from r4r.data.lerobot import keep_open, keyframes
    from r4r.sam3_engine import stream

    args = sys.argv[1:]
    prompt = args[args.index("--prompt") + 1] if "--prompt" in args else "robot arm"
    dataset, camera, selection, outdir = args[:4]
    root, folder = dataset_root(dataset), Path(outdir)
    folder.mkdir(parents=True, exist_ok=True)
    soft = "--soft" in args
    todo = {
        setup: episodes
        for setup, episodes in json.loads(Path(selection).read_text()).items()
        if not (folder / f"{setup}.npz").exists()
    }
    if not todo:
        return
    engine = _engine(prompt, soft=soft)
    keys = [(setup, int(e)) for setup, episodes in todo.items() for e in episodes]
    left = {setup: len(episodes) for setup, episodes in todo.items()}

    def decode(key: tuple[str, int]) -> np.ndarray:
        setup, episode = key
        frames = todo[setup][str(episode)]
        keep_open(8)  # in each decode process: episodes of one file share its open container
        return keyframes(root, episode, frames, [camera])[camera].permute(0, 2, 3, 1).numpy()

    # Episodes are decoded by worker processes ahead of the GPU and batched across episodes
    # and setups; a setup's file is written when its last episode is masked
    arrays: dict[str, dict[str, np.ndarray]] = {setup: {} for setup in todo}
    start = time.perf_counter()
    for (setup, episode), found in stream(engine, keys, decode, workers=WORKERS):
        frames = todo[setup][str(episode)]
        out = arrays[setup]
        masks = np.stack(found[prompt].soft if soft else found[prompt].masks)
        if soft:
            out[f"e{episode}_p"] = np.round(masks * 255).astype(np.uint8)
            masks = masks > 0.5
        out[f"e{episode}"] = np.packbits(masks, axis=-1)
        out[f"e{episode}_frames"] = np.array(frames)
        out[f"e{episode}_width"] = np.array(masks.shape[-1])
        left[setup] -= 1
        if not left[setup]:
            # a setup name may hold a folder (merged roots: "<task root>/<setup>")
            (folder / f"{setup}.npz").parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / f"{setup}.npz", **arrays.pop(setup))
            print(f"{setup}: {len(todo[setup])} episodes, {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
