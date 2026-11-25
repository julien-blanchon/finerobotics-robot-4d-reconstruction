"""Train the part classifier of `r4r.arm_offsets` on a well-calibrated dataset of the same robot.

`r4r.arm_offsets` fits per-episode arm joint zeros from a camera that sees the arms (a head
camera): a linear softmax over DINOv2 patch features says which robot body each image cell
shows, and each body's drawn silhouette is shifted against its probability map. The classifier
is robot-specific. Here it is trained on a dataset where the drawn robot already lies on the real
one (recorded camera extrinsics, or a validated calibration), so the drawn bodies are the labels:

1. **Crops** (`arm_offsets.gather`): on `frames` frames per arm in view, a `crop` px square around
   the drawn hand, resized to `size` px (JPEG round trip, as at fit time).
2. **Features**: DINOv2 ViT-S/14 patches (`r4r.checks.features`), as `arm_offsets.score_maps`
   reads them: the PCA (`pca` components, fitted on a sample of the training cells) and a ×2
   bilinear upsampling, then L2-normalised.
3. **Labels** (`arm_offsets._coverage`, `r4r.checks.parts.cell_labels`): per cell the drawn body
   covering it most: background (0), another robot body (1), or one of the measured bodies
   (`bodies` × `body_numbers` × `sides`, 2...); cells near a drawn edge are ignored.
4. **Softmax** (`r4r.checks.parts.train_softmax`): class-balanced, L-BFGS. Saved in the format
   `arm_offsets._model` loads (`names` must be the fit-time description's bodies, so train with
   the same `description` the fits use).

The training dataset and the fit dataset may differ (AgiBot G2: trained on agibot-world
g2-cohort-01's top_head, fitted on rw-rl G2's camera_top; Galaxea R1 Lite: galaxea-open-world
r1-lite, then rw-rl-hil), as long as the camera sees the arms from a similar place.

    python -m r4r.train_parts OUT.pt DATASET EPISODE... [--option name=json] [--pca 128]
        # options as `r4r.arm_offsets` (the training dataset's `arm_offsets` stage by default);
        # `classifier` is ignored
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from pathlib import Path

    from r4r.arm_offsets import OffsetConfig

GRID = 64  # fine grid side (cells) of a crop: arm_offsets' `parts["grid"]`
CELLS = 400_000  # training cells kept (random)
PCA_SAMPLE = 200_000


def measured_bodies(config: OffsetConfig) -> list[str]:
    """The bodies the fit measures, in class order (class 2 onwards)."""

    return [config.bodies.format(side=s, n=n) for s in config.sides for n in config.body_numbers]


def episode_cells(
    root: Path, number: int, config: OffsetConfig, device: str
) -> tuple[list[torch.Tensor], list[np.ndarray], Any]:
    """One episode's crops: raw DINO patches [32, 32, 384] and per-cell labels [64, 64] (step 3
    needs `classes`, so the coverages are returned and labelled by the caller)."""

    from r4r.arm_offsets import _coverage, gather
    from r4r.checks.features import extract

    items, model, _ = gather(root, number, config)
    feats, covers = [], []
    for item in items:
        images = torch.from_numpy(np.stack(item["images"])).permute(0, 3, 1, 2)
        with torch.inference_mode():
            f = extract(images, config.size, device).patches.float().cpu()
        for i in range(len(item["images"])):
            cover, _ = _coverage(model, item, i, GRID, GRID)
            if cover:
                feats.append(f[i])
                covers.append(cover)
    return feats, covers, model


def project(features: torch.Tensor, mean: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
    """Patches [N, h, w, D] → the fine grid [N, 2h, 2w, pca], as `arm_offsets.score_maps`."""

    f = (F.normalize(features, dim=-1) - mean) @ components
    f = F.interpolate(f.permute(0, 3, 1, 2), scale_factor=2, mode="bilinear", align_corners=False)
    return F.normalize(f.permute(0, 2, 3, 1), dim=-1)


def fit_classifier(
    feats: list[torch.Tensor],
    labels: list[np.ndarray],
    classes: int,
    pca: int = 128,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Steps 2 and 4: PCA mean and components, softmax weights and bias, training accuracy."""

    from r4r.checks.parts import train_softmax

    g = torch.Generator().manual_seed(seed)
    stack = F.normalize(torch.stack(feats), dim=-1)
    flat = stack.reshape(-1, stack.shape[-1])
    sample = flat[torch.randperm(len(flat), generator=g)[:PCA_SAMPLE]]
    mean = sample.mean(0)
    _, _, v = torch.linalg.svd(sample - mean, full_matrices=False)
    components = v[:pca].T.contiguous()
    x, y = [], []
    for i in range(0, len(stack), 64):
        fine = project(stack[i : i + 64], mean, components)
        lab = torch.from_numpy(np.stack(labels[i : i + 64]))
        ok = lab >= 0
        x.append(fine[ok])
        y.append(lab[ok])
    xs, ys = torch.cat(x), torch.cat(y)
    keep = torch.randperm(len(xs), generator=g)[:CELLS]
    xs, ys = xs[keep], ys[keep]
    weight, bias = train_softmax(xs, ys, classes, steps=200)
    pred = (xs @ weight + bias).argmax(1)
    per_class = [float((pred[ys == c] == c).float().mean()) for c in range(classes) if (ys == c).any()]
    return mean, components, weight, bias, float(np.mean(per_class))


def train(
    examples: list[tuple[Path, int]], config: OffsetConfig, pca: int = 128, device: str = "cpu"
) -> dict[str, Any]:
    """The classifier dict `arm_offsets._model` loads, from `examples` (root, episode)."""

    from r4r.checks.parts import cell_labels

    config = dataclasses.replace(config, classifier="")
    feats: list[torch.Tensor] = []
    labels: list[np.ndarray] = []
    names = classes = None
    surface: set[int] = set()
    start = time.time()
    for root, number in examples:
        try:
            f, covers, model = episode_cells(root, number, config, device)
        except Exception as error:  # noqa: BLE001 - a broken episode is skipped, reported
            print(f"skip {root.name}:{number}: {type(error).__name__}: {str(error)[:160]}")
            continue
        if names is None:
            names = model.parts["names"]
            wanted = measured_bodies(config)
            missing = [b for b in wanted if b not in names]
            if missing:
                raise ValueError(f"train_parts: bodies {missing} not in the description")
            classes = {names.index(b): i + 2 for i, b in enumerate(wanted)}
            surface = {int(b) for b, _, _ in model.surfaces}
        feats += f
        labels += [cell_labels(c, classes) for c in covers]
        print(f"{root.name}:{number} crops {len(feats)} ({time.time() - start:.0f} s)", flush=True)
    if not feats or classes is None or names is None:
        raise ValueError("train_parts: no crop with the measured bodies in view")
    count = 2 + len(classes)
    mean, components, weight, bias, accuracy = fit_classifier(feats, labels, count, pca)
    return {
        "folds": {0: (weight, bias)},
        "nfold": 0,
        "fold_of": {},
        "classes": classes,
        "names": names,
        "vbias": {},
        "mean": mean,
        "components": components,
        "grid": (GRID, GRID),
        "surface_bodies": sorted(surface),
        "accuracy": accuracy,
        "crops": len(feats),
        "provenance": (
            f"r4r.train_parts: {len(examples)} episodes of "
            f"{sorted({f'{r.parent.parent.name}/{r.name}' for r, _ in examples})}, camera "
            f"{config.camera}, description {config.description}, bodies "
            f"{measured_bodies(config)}; DINOv2 PCA {pca}, balanced softmax over {count} "
            f"classes, balanced training accuracy {accuracy:.3f}"
        ),
    }


def main(argv: list[str] | None = None) -> None:
    from pathlib import Path

    from r4r.arm_offsets import OffsetConfig, dataset_options
    from r4r.cli import dataset_root

    args = list(sys.argv[1:] if argv is None else argv)
    options: dict[str, Any] = {}
    while "--option" in args:
        i = args.index("--option")
        key, raw = args[i + 1].split("=", 1)
        options[key] = json.loads(raw)
        del args[i : i + 2]
    pca = 128
    if "--pca" in args:
        i = args.index("--pca")
        pca = int(args[i + 1])
        del args[i : i + 2]
    out, root = Path(args[0]), dataset_root(args[1])
    config = OffsetConfig.from_options(dataset_options(root) | options | {"classifier": ""})
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    device = "cuda" if torch.cuda.is_available() and config.device != "cpu" else "cpu"
    clf = train([(root, int(a)) for a in args[2:]], config, pca, device)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(clf, out)
    print(f"saved {out}: {clf['provenance']}")


if __name__ == "__main__":
    main()
