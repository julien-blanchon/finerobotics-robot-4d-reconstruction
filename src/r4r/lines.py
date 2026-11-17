"""`r4r lines DATASET CAMERA`: a camera's lens distortion from straight scene edges, no clicks.

Frames are taken from episodes spread over the dataset (`count`, seeded) or the `episodes`
given, `frames` per episode, at the camera's priors resolution. The intrinsics are the priors'
(`focal`, `aspect`, `principal`); the lens starts from the priors' `distortion` (zero when
none). `rago.plumb.fit_lens` fits the first `coefficients` coefficients on all frames, then on
the even and the odd episodes alone: the halves' difference is the spread reported next to the
Gauss-Newton standard deviation. `--write` stores the coefficients as the camera's
`distortion` in the priors (top-level camera block) with `distortion_range` the larger of the
two spreads (the bundle may still refine them within it). `--views DIR` saves each sampled
frame next to its undistorted pinhole view (before and after) for reading by eye.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro


@dataclass(frozen=True, slots=True)
class Lines:
    """A camera's lens distortion from straight edges in its frames (module doc)."""

    dataset: tyro.conf.Positional[str]
    camera: tyro.conf.Positional[str]
    episodes: tuple[int, ...] = ()
    # Episodes drawn evenly over the dataset when `episodes` is empty
    count: int = 24
    seed: int = 0
    frames: int = 3
    coefficients: int = 2
    free_focal: bool = False
    # Start from the ideal lens (zero coefficients) instead of the priors' (a check of a
    # recorded lens: does the fit find it on its own?)
    from_zero: bool = False
    write: bool = False
    views: Path | None = None

    def run(self) -> None:
        import cv2
        import torch

        from r4r.cli import dataset_root
        from r4r.data.lerobot import _root, episode_count, keyframes
        from r4r.data.priors import priors_path
        from r4r.rago.plumb import PlumbConfig, edge_chains, fit_lens, undistorted_view

        root = dataset_root(self.dataset)
        prior = _root(root).priors.cameras[self.camera]
        assert prior.focal is not None, f"{self.camera}: no focal in the priors"
        fisheye = prior.lens == "fisheye"
        episodes = list(self.episodes)
        if not episodes:
            total = episode_count(root)
            rng = np.random.default_rng(self.seed)
            episodes = sorted(rng.choice(total, min(self.count, total), replace=False).tolist())
        config = PlumbConfig(coefficients=self.coefficients, free_focal=self.free_focal)
        chains: dict[int, list[np.ndarray]] = {}
        images = []
        size = None
        for e in episodes:
            n = len(_root(root).tables.rows(e, ["timestamp"])["timestamp"])
            picks = [int(n * (i + 1) / (self.frames + 1)) for i in range(self.frames)]
            frames = keyframes(root, e, picks, [self.camera])[self.camera]
            chains[e] = []
            for image in frames.permute(0, 2, 3, 1).numpy():
                size = image.shape[:2]
                chains[e] += edge_chains(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), config)
                images.append((e, image))
        assert size is not None
        height, width = size
        principal = prior.principal or ((width - 1) / 2, (height - 1) / 2)
        intrinsics = torch.tensor(
            [
                [prior.focal, 0.0, principal[0]],
                [0.0, prior.focal * prior.aspect, principal[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float64,
        )
        start = torch.zeros(4, dtype=torch.float64)
        given = () if self.from_zero else tuple(prior.distortion or ())
        start[: len(given)] = torch.tensor(given, dtype=torch.float64)

        def fit(subset: list[int]):  # noqa: ANN202  # PlumbFit
            return fit_lens(
                [c for e in subset for c in chains[e]], intrinsics, start, fisheye, config
            )

        whole = fit(episodes)
        halves = [fit(episodes[0::2]), fit(episodes[1::2])]
        spread = (halves[0].distortion - halves[1].distortion).abs()
        free = slice(0, self.coefficients)
        print(
            f"{self.camera} ({prior.lens}, focal {prior.focal}): {len(episodes)} episodes, "
            f"{whole.chains} straight chains; median chain residual {whole.before_px:.3f} -> "
            f"{whole.after_px:.3f} px"
        )
        print(
            f"  k = {np.round(whole.distortion.numpy(), 4).tolist()} (priors: {prior.distortion})"
        )
        print(f"  std (Gauss-Newton) {np.round(whole.distortion_std[free].numpy(), 4).tolist()}")
        for name, h in zip(("even", "odd"), halves, strict=True):
            print(
                f"  {name} episodes: k {np.round(h.distortion[free].numpy(), 4).tolist()}"
                f" ({h.chains} chains)"
            )
        if self.free_focal:
            print(
                f"  focal {whole.focal:.2f} ± {whole.focal_std:.2f} px; halves "
                f"{halves[0].focal:.2f} / {halves[1].focal:.2f}"
            )
        if self.views is not None:
            self.views.mkdir(parents=True, exist_ok=True)
            for i, (e, image) in enumerate(images[:: max(len(images) // 8, 1)]):
                before = undistorted_view(image, intrinsics, start, fisheye)
                after = undistorted_view(image, intrinsics, whole.distortion, fisheye)
                row = np.concatenate([image, before, after], 1)
                cv2.imwrite(str(self.views / f"lines_{i}_{e}.jpg"), row[..., ::-1])
            print(f"  views (frame | undistorted before | after) in {self.views}")
        if self.write:
            path = priors_path(root)
            raw = json.loads(path.read_text())
            block = raw["cameras"][self.camera]
            block["distortion"] = [round(float(v), 5) for v in whole.distortion]
            block["distortion_range"] = round(
                max(float(spread[free].max()), float(whole.distortion_std[free].max()), 1e-3), 4
            )
            if self.free_focal and math.isfinite(whole.focal):
                block["focal"] = round(whole.focal, 2)
            path.write_text(json.dumps(raw, indent=2) + "\n")
            print(f"wrote {path}")
