"""Plumb distortion + SfM focal: undistort the clips with the plumb lens at `f0`, reconstruct the undistorted
clips with a zero-distortion pinhole, compose.

For the pinhole radial model the composition is exact: pixels bent by `k_i` at `f0` and a true focal `f_u`
of the undistorted image give the lens `f_u`, `k_i (f_u / f0)^(2i)` (`plumb.rescale`).

    python -m r4r.ego.scal.compose undistort DIR --plumb DIR/plumb.json      -> DIR-u/
    python -m r4r.ego.scal.compose score DIR --plumb DIR/plumb.json --sfm DIR-u/ms-SIMPLE_PINHOLE.json"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from r4r.ego.lens import Lens
from r4r.ego.scal import sfm
from r4r.ego.scal.compare import focal_error, lens_error, mk
from r4r.ego.scal.plumb import rescale


def plumb_lens(plumb: dict, width: int, height: int) -> Lens:
    f0 = plumb["f0"]
    k = (list(plumb["all"]["k"]) + [0.0, 0.0, 0.0])[:3]
    return mk("pinhole", f0, f0, (width - 1) / 2, (height - 1) / 2, k, width, height)


def undistort(folder: Path, plumb: dict) -> Path:
    import cv2

    out = folder.with_name(folder.name + "-u")
    for clip in sorted(folder.glob("clip-*")):
        meta = json.loads((clip / "meta.json").read_text())
        w, h = meta["width"], meta["height"]
        bent = plumb_lens(plumb, w, h)
        straight = mk("pinhole", bent.fx, bent.fy, bent.cx, bent.cy, (0, 0, 0), w, h)
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        rays, _ = straight.unproject(np.stack([u, v], -1))
        src, ok = bent.project(rays)
        mx = np.where(ok, src[..., 0], -1).astype(np.float32)
        my = np.where(ok, src[..., 1], -1).astype(np.float32)
        (out / clip.name / "images").mkdir(parents=True, exist_ok=True)
        for p in sorted((clip / "images").glob("*.jpg")):
            img = cv2.imread(str(p))
            cv2.imwrite(str(out / clip.name / "images" / p.name), cv2.remap(img, mx, my, cv2.INTER_LINEAR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])  # fmt: skip
        shutil.copy(clip / "meta.json", out / clip.name / "meta.json")
    return out


def composed(plumb: dict, sfm_lens: dict) -> Lens:
    """The original-raster lens from the plumb lens at f0 and the undistorted image's SfM focal."""
    f0 = plumb["f0"]
    fx, fy = float(sfm_lens["params"][0]), float(sfm_lens["params"][1])
    # Radial bending in the undistorted image's normalised coordinates: exact for a square focal,
    # first order (mean focal) for an anamorphic one
    k = rescale((list(plumb["all"]["k"]) + [0.0, 0.0, 0.0])[:3], f0, (fx + fy) / 2)
    w, h = sfm_lens["width"], sfm_lens["height"]
    return mk("pinhole", fx, fy, (w - 1) / 2, (h - 1) / 2, k, w, h)


def score(folder: Path, plumb: dict, result: dict) -> dict:
    truths = []
    for clip in sorted(folder.glob("clip-*")):
        t = json.loads((clip / "meta.json").read_text())["truth"]
        truths.append(sfm.lens_from(t) if t else None)
    out = {"clips": []}
    for r in result["clips"]:
        if not r.get("lens"):
            continue
        lens = composed(plumb, r["lens"])
        t = truths[int(r["clip"].split("-")[1])]
        out["clips"].append({"clip": r["clip"], "stable": r.get("stable"), "f": lens.fx,
                             "ferr": t and focal_error(t, lens), "p95": t and lens_error(t, lens)["p95"]})  # fmt: skip
    if result["combined"].get("ok"):
        lens = composed(plumb, result["combined"]["lens"])
        errs = [lens_error(t, lens) for t in truths if t]
        out["combined"] = {"lens": sfm.lens_dict(lens), "clips": result["combined"]["clips"],
                           "ferr": float(np.median([focal_error(t, lens) for t in truths if t])) if errs else None,
                           "px_median": float(np.median([e["median"] for e in errs])) if errs else None,
                           "px_p95": float(np.median([e["p95"] for e in errs])) if errs else None,
                           "px_max": float(np.median([e["max"] for e in errs])) if errs else None}  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["undistort", "score"])
    ap.add_argument("dir")
    ap.add_argument("--plumb", required=True)
    ap.add_argument("--sfm")
    args = ap.parse_args()
    plumb = json.loads(Path(args.plumb).read_text())
    if args.cmd == "undistort":
        print(undistort(Path(args.dir), plumb))
    else:
        out = score(Path(args.dir), plumb, json.loads(Path(args.sfm).read_text()))
        Path(args.sfm).with_suffix(".composed.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out))


if __name__ == "__main__":
    main()
