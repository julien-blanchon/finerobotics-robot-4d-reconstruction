"""Distortion from straight lines (`r4r.rago.plumb`) pooled over a camera's sampled clips.

The focal is held at `f0` (lines barely fix it once a coefficient is free), so the result pins the
bending in pixels (`k1 / f0²`, …): `rescale` carries it to another focal exactly for the pinhole radial
model (`k_i · (f/f0)^(2i)`). Two disjoint halves of the clips give the agreement check.

    python -m r4r.ego.scal.plumb DIR --model pinhole|kb4 --f0 F [--frames-per-clip 10]"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def chains_of(folder: Path, per_clip: int, mask_fn=None) -> list[list]:  # noqa: ANN001
    import cv2

    from r4r.rago.plumb import PlumbConfig, edge_chains

    config = PlumbConfig()
    out = []
    for clip in sorted(folder.glob("clip-*")):
        names = sorted((clip / "images").glob("*.jpg"))
        pick = [names[i] for i in np.linspace(0, len(names) - 1, min(per_clip, len(names))).astype(int)]
        chains = []
        for p in pick:
            gray = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)
            chains += edge_chains(gray, config)
        out.append(chains)
    return out


def fit(chains: list, width: int, height: int, f0: float, fisheye: bool, coefficients: int = 2,
        start: list[float] | None = None) -> dict:  # fmt: skip
    import torch

    from r4r.rago.plumb import PlumbConfig, fit_lens

    k = torch.tensor([[f0, 0, (width - 1) / 2], [0, f0, (height - 1) / 2], [0, 0, 1]], dtype=torch.float64)
    d = torch.tensor((list(start or []) + [0.0] * 4)[:4], dtype=torch.float64)
    r = fit_lens(chains, k, d, fisheye, PlumbConfig(coefficients=coefficients))
    return {"k": [float(x) for x in r.distortion[:coefficients]], "std": [float(x) for x in r.distortion_std[:coefficients]],
            "before_px": r.before_px, "after_px": r.after_px, "chains": r.chains}  # fmt: skip


def rescale(coeffs: list[float], f0: float, f: float) -> list[float]:
    """Pinhole radial coefficients fitted at focal `f0`, for the same pixel bending at focal `f`."""
    return [c * (f / f0) ** (2 * (i + 1)) for i, c in enumerate(coeffs)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--model", default="pinhole")
    ap.add_argument("--f0", type=float, required=True)
    ap.add_argument("--coefficients", type=int, default=2)
    ap.add_argument("--frames-per-clip", type=int, default=10)
    ap.add_argument("--tag", default="plumb")
    args = ap.parse_args()
    folder = Path(args.dir)
    meta = json.loads(next(folder.glob("clip-*/meta.json")).read_text())
    per = chains_of(folder, args.frames_per_clip)
    fisheye = args.model == "kb4"
    allc = [c for cs in per for c in cs]
    out = {"f0": args.f0, "model": args.model, "all": fit(allc, meta["width"], meta["height"], args.f0, fisheye, args.coefficients)}
    halves = [[c for cs in per[0::2] for c in cs], [c for cs in per[1::2] for c in cs]]
    out["halves"] = [fit(h, meta["width"], meta["height"], args.f0, fisheye, args.coefficients) for h in halves if h]
    (folder / f"{args.tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
