"""Structure-from-motion self-calibration of one camera from inner-frame clips (pycolmap).

One incremental reconstruction per clip (SIFT, exhaustive matching, one camera shared by the clip's frames,
focal and distortion refined in every bundle adjustment, principal point held at the raster centre unless
`refine_pp`). The per-clip cameras are then combined robustly (`combine`): median of the parameter vectors
of the clips that reconstructed enough of their frames, with the median absolute deviation as the spread.
The start focal is a generic prior from the lens family only (never a value of the camera under test)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from r4r.ego.lens import Lens
from r4r.ego.scal.compare import from_colmap, mk, to_colmap

# Generic start: a ~70° horizontal view for perspective lenses, f = w/π (180° across the width) for fisheye
START_HFOV_DEG = 70.0
MIN_REGISTERED = 0.6  # share of a clip's frames a usable reconstruction registers
STABLE_TOL = 0.03  # a clip is stable when its starts agree on the focal within 3 %
START_HFOVS = (45.0, 75.0, 120.0)  # bracketing starts (perspective); fisheye uses FISHEYE_HFOVS
FISHEYE_HFOVS = (120.0, 180.0, 240.0)
FISHEYE_MODELS = {"OPENCV_FISHEYE", "RADIAL_FISHEYE", "SIMPLE_RADIAL_FISHEYE"}


def start_lens(model: str, width: int, height: int, hfov_deg: float = START_HFOV_DEG) -> Lens:
    """Start focal from a horizontal field of view (equidistant for fisheye models)."""
    if model in FISHEYE_MODELS:
        f = (width / 2) / np.radians(hfov_deg / 2)
    else:
        f = (width / 2) / np.tan(np.radians(hfov_deg / 2))
    return mk("pinhole", f, f, (width - 1) / 2, (height - 1) / 2, (0.0, 0.0, 0.0), width, height)


def write_frames(frames: list[np.ndarray], folder: Path, prefix: str = "") -> list[str]:
    import cv2

    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for i, image in enumerate(frames):
        name = f"{prefix}{i:04d}.jpg"
        cv2.imwrite(str(folder / name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        names.append(name)
    return names


def features(images: Path, work: Path, model: str, threads: int = 8, mask: Path | None = None,
             size: tuple[int, int] | None = None) -> Path:  # fmt: skip
    """SIFT features and exhaustive matches of a clip into `work/base.db`, once per clip and model.

    Perspective models: no focal prior, so geometric verification uses the fundamental matrix, independent
    of any start. Fisheye models: a generic equidistant 180° camera (the lens family only), since a
    fundamental matrix on raw fisheye pixels finds no inliers."""
    import pycolmap

    db = work / "base.db"
    if db.exists():
        return db
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / "base.partial.db"
    tmp.unlink(missing_ok=True)
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = model
    if model in FISHEYE_MODELS and size is not None:
        reader.camera_params = ",".join(f"{v:.6f}" for v in to_colmap(start_lens(model, *size, 180.0), model))
    if mask is not None:
        reader.camera_mask_path = str(mask)
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.num_threads = threads
    extraction.use_gpu = False
    extraction.sift.max_num_features = 8192
    extraction.sift.first_octave = -1  # upsample: 512 px video
    extraction.sift.peak_threshold = 0.004  # low-texture egocentric scenes (default 0.0067)
    pycolmap.extract_features(tmp, images, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
                              extraction_options=extraction, device=pycolmap.Device.cpu)  # fmt: skip
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = threads
    matching.use_gpu = False
    matching.guided_matching = True
    pycolmap.match_exhaustive(tmp, matching_options=matching, device=pycolmap.Device.cpu)
    tmp.rename(db)
    return db


def reconstruct(images: Path, work: Path, model: str, width: int, height: int, refine_pp: bool = False,
                start: Lens | None = None, threads: int = 8, mask: Path | None = None,
                fixed: dict[int, float] | None = None, tag: str = "run") -> dict:  # fmt: skip
    """One clip's reconstruction from `start` (features shared through `features`): camera (COLMAP params
    and `Lens`), registered share, residual. `fixed` holds COLMAP params (index → value) not refined:
    only extra params can be held (focal refined unless the model has none free)."""
    import pycolmap

    base = features(images, work, model, threads, mask, (width, height))
    run = work / tag
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True)
    db = run / "db.db"
    shutil.copy(base, db)
    start = start or start_lens(model, width, height)
    params = to_colmap(start, model)
    for i, v in (fixed or {}).items():
        params[i] = v
    with pycolmap.Database.open(db) as handle:
        for cam in handle.read_all_cameras():
            cam.params = params
            cam.has_prior_focal_length = True
            handle.update_camera(cam)
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = threads
    options.ba_refine_focal_length = True
    options.ba_refine_principal_point = refine_pp
    options.ba_refine_extra_params = not fixed
    options.multiple_models = True
    options.min_model_size = 12
    options.min_focal_length_ratio = 0.2
    options.max_focal_length_ratio = 5.0
    options.max_extra_param = 10.0
    # Egocentric heads mostly rotate: the default 16 deg initial triangulation angle rarely exists
    options.mapper.init_min_tri_angle = 4.0
    options.mapper.abs_pose_min_num_inliers = 20
    # A start that has not converged in 4 min is not a stable clip (a d0d4 wrist start took 25 min)
    options.max_runtime_seconds = 240
    out = run / "sparse"
    out.mkdir()
    models = pycolmap.incremental_mapping(db, images, out, options=options)
    count = len(list(images.glob("*.jpg")))
    if not models:
        return {"ok": False, "registered": 0.0, "frames": count}
    rec = max(models.values(), key=lambda r: r.num_reg_images())
    (run / "best").mkdir()
    rec.write(run / "best")
    cam = next(iter(rec.cameras.values()))
    lens = from_colmap(cam.model.name, list(cam.params), width, height)
    registered = rec.num_reg_images() / max(count, 1)
    db.unlink()
    return {
        "ok": registered >= MIN_REGISTERED,
        "registered": registered,
        "frames": count,
        "points": rec.num_points3D(),
        "observations": int(sum(len(p.track.elements) for p in rec.points3D.values())),
        "reproj_px": float(rec.compute_mean_reprojection_error()),
        "model": cam.model.name,
        "start_f": float(start.fx),
        "params": [float(p) for p in cam.params],
        "lens": lens_dict(lens),
        "best": str(run / "best"),
    }


def multistart(images: Path, work: Path, model: str, width: int, height: int, hfovs: tuple[float, ...],
               threads: int = 8, fixed: dict[int, float] | None = None, tol: float = STABLE_TOL,
               refine_pp: bool = False) -> dict:  # fmt: skip
    """The clip reconstructed from each start field of view; `stable` when every usable run lands within
    `tol` (relative focal) of the others (an ambiguous clip, e.g. near-critical head motion, lands on
    different focals from different starts). The kept run is the lowest-residual usable one."""
    runs = []
    for h in hfovs:
        try:
            r = reconstruct(images, work, model, width, height, start=start_lens(model, width, height, h),
                            threads=threads, fixed=fixed, tag=f"h{h:g}{'pp' if refine_pp else ''}",
                            refine_pp=refine_pp)  # fmt: skip
        except Exception as error:  # noqa: BLE001
            r = {"ok": False, "error": repr(error)}
        r["start_hfov"] = h
        runs.append(r)
    usable = [r for r in runs if r.get("ok")]
    if not usable:
        return {"ok": False, "stable": False, "runs": runs}
    focals = np.array([np.mean(r["lens"]["params"][:2]) for r in usable])
    spread = float(focals.max() / focals.min() - 1)
    best = min(usable, key=lambda r: r["reproj_px"])
    # Stable: every start reconstructs the clip and they agree (two of three agreeing while the third
    # fails let a +9.5 % focal through on hrdexdb)
    return {"ok": True, "stable": len(usable) == len(runs) and len(usable) >= 2 and spread <= tol, "spread": spread,
            "focals": focals.tolist(), "lens": best["lens"], "best": best, "runs": runs}  # fmt: skip


def lens_dict(lens: Lens) -> dict:
    return {"model": lens.model, "params": [lens.fx, lens.fy, lens.cx, lens.cy, *lens.coeffs],
            "width": lens.width, "height": lens.height}  # fmt: skip


def lens_from(d: dict) -> Lens:
    fx, fy, cx, cy, *coeffs = d["params"]
    return mk(d["model"], fx, fy, cx, cy, tuple(coeffs), int(d["width"]), int(d["height"]))


MIN_STABLE_CLIPS = 3


def restable(result: dict, tol: float = STABLE_TOL) -> dict:
    """The stability rule applied again to a saved multistart result (rule changes, no re-run)."""
    runs = result.get("runs", [])
    usable = [r for r in runs if r.get("ok")]
    if not usable:
        return dict(result, stable=False)
    focals = np.array([np.mean(r["lens"]["params"][:2]) for r in usable])
    spread = float(focals.max() / focals.min() - 1)
    return dict(result, spread=spread, stable=len(usable) == len(runs) and len(usable) >= 2 and spread <= tol)


def combine(results: list[dict], need_stable: bool = True) -> dict:
    """Median lens of the usable (and stable) clips and the per-parameter MAD (same model in every clip)."""
    good = [r for r in results if r.get("ok") and (r.get("stable") or not need_stable)]
    if len(good) < (MIN_STABLE_CLIPS if need_stable else 1):
        return {"ok": False, "clips": len(good), "of": len(results)}
    vectors = np.array([r["lens"]["params"] for r in good])
    median = np.median(vectors, 0)
    mad = 1.4826 * np.median(np.abs(vectors - median), 0)
    lens = dict(good[0]["lens"], params=[float(v) for v in median])
    return {"ok": True, "clips": len(good), "of": len(results), "lens": lens, "mad": [float(v) for v in mad],
            "focal_spread_pct": float(100 * np.std(vectors[:, :2].mean(1)) / median[:2].mean())}  # fmt: skip


def save(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))
