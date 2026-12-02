"""Per-source joint-definition calibration and accuracy on the sample outputs
(`/tmp/blanchon1/ego/samples/<family>/*.parquet`, `r4r.ego.samples`).

    python -m r4r.ego.somax.calibrate [--samples DIR] [--families a,b] [--write]

Per family: fit (shape per episode and side, pose LM), take each valid keypoint's residual in its
SOMA joint's frame (divided by the scale), median per keypoint and side over the inner frames
(never an episode's first or last) of well-fitting frames, add it to the marker offsets; three
rounds. σ per keypoint = the robust residual spread after the last round (floor 4 mm). Then
the accuracy: fit residual, bone-length deviation, flag rates, and held-out keypoint error
(20 % of the valid keypoints hidden from the fit, error of the fit's prediction on them).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .fit import FLAGS, SEGMENTS, Definition, Fitter, fit_pose, fit_shape
from .hands import HERE, MIN_KEYPOINTS, Options, fit_episodes
from .model import KP, SIDES, hand

PREFIX = "publisher.observation.hand_unified."
# family -> joint definition key (families with the same source definition share one)
FAMILY_DEFINITION = {
    "human-1m-100k": "mediapipe",
    "human-1m-100k-ee4c2f1e": "mediapipe",
    "human-1m-100k-self": "mediapipe",
    "stera-10m": "wilor",
    "holoassist": "openxr-hl2",
    "captaincook4d": "openxr-hl2",
    "axis": "axis",
    "egosuite": "egosuite",
    "robocap-10k": "robocap",
    "openaoe-2000h": "mano",
    "hrdexdb": "mano-hrdexdb",
    "egoverse": "aria-tips",
    "dreamzero-egoverse-360-pretrain": "aria-tips",
    "xperience-10m": "xperience",
}


def read(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = pq.read_table(path, columns=[PREFIX + "joints", PREFIX + "joint_valid", PREFIX + "valid"])
    return arrays(t, len(t))


def arrays(t, rows: int, prefix: str = PREFIX) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # noqa: ANN001
    def flat(name: str) -> np.ndarray:
        import pyarrow as pa

        c = t[prefix + name].combine_chunks()
        while pa.types.is_fixed_size_list(c.type) or pa.types.is_list(c.type):
            c = c.flatten()
        return np.asarray(c.to_numpy(zero_copy_only=False))

    x = flat("joints").astype(np.float64).reshape(rows, 2, 21, 3)
    jv = flat("joint_valid").astype(bool).reshape(rows, 2, 21)
    hv = flat("valid").astype(bool).reshape(rows, 2)
    return x, jv & np.isfinite(x).all(-1), hv


def inner(v: np.ndarray) -> np.ndarray:
    """Drop an episode's first and last frame."""
    v = v.copy()
    v[:1] = False
    v[-1:] = False
    return v


def _fit_side(model, definition: Definition, side: int, eps: list, options: Options, holdout: float = 0.0, seed: int = 0) -> dict:  # noqa: ANN001
    """Fit all episodes of one side; per frame: x, weights, markers, G, P, scale, hidden mask."""
    rng = np.random.default_rng(seed)
    xs, ws, zs, ss, hid = [], [], [], [], []
    for x, jv, hv in eps:
        v = inner(jv[:, side] & hv[:, side, None])
        frames = np.flatnonzero(v.sum(-1) >= MIN_KEYPOINTS)
        if len(frames) < 3:
            continue
        xe = np.where(v[..., None], x[:, side], np.nan)[frames]
        ve = v[frames]
        h = np.zeros_like(ve)
        if holdout:
            h = ve & (rng.random(ve.shape) < holdout)
            h[:, 0] = False  # keep the wrist
            ve = ve & ~h
        shape = fit_shape(model, np.where(ve[..., None], xe, np.nan), ve, definition.offsets[side])
        z = model.zero_joints(torch.tensor(shape["shape"]), torch.tensor(shape["scale"]))
        xs.append(np.nan_to_num(xe))
        ws.append(ve)
        hid.append(h)
        zs.append(z[None].expand(len(frames), 25, 3))
        ss.append(np.full(len(frames), shape["scale"]))
    if not xs:
        return {}
    X = torch.tensor(np.concatenate(xs), dtype=torch.float32)
    W = torch.tensor(np.concatenate(ws), dtype=torch.float32)
    Z = torch.cat(zs)
    S = torch.tensor(np.concatenate(ss), dtype=torch.float32)
    sparse = bool((W.sum(-1) < 15).float().mean() > 0.5)
    fitter = Fitter(model, definition, side, w_prior=options.w_prior_sparse if sparse else options.w_prior)
    out = {"g": [], "p": [], "mk": []}
    for a in range(0, len(X), 8192):
        sl = slice(a, a + 8192)
        o = fit_pose(fitter, X[sl], W[sl], Z[sl], S[sl], iters=options.iters_sparse if sparse else options.iters)
        g, p = model.fk(o["local"], o["root"], Z[sl])
        out["g"].append(g)
        out["p"].append(p)
        out["mk"].append(o["markers"])
    return {"x": X.numpy(), "w": W.numpy() > 0, "hidden": np.concatenate(hid), "s": S.numpy(),
            **{k: torch.cat(v).numpy() for k, v in out.items()}}  # fmt: skip


def calibrate(eps: list, rounds: int = 3, options: Options | None = None, name: str = "") -> tuple[Definition, list]:
    options = options or Options()
    d = Definition(name=name)
    history = []
    for r in range(rounds + 1):
        step = np.zeros((2, 21, 3))
        spread = np.full((2, 21), np.nan)
        rms_all = []
        for side in (0, 1):
            f = _fit_side(hand(SIDES[side]), d, side, eps, options)
            if not f:
                continue
            res = f["x"] - f["mk"]  # [N, 21, 3]
            err = np.linalg.norm(res, axis=-1)
            rms = np.sqrt((np.where(f["w"], err, 0) ** 2).sum(-1) / f["w"].sum(-1))
            rms_all.append(rms)
            good = rms < np.nanpercentile(rms, 80)
            gk = f["g"][:, list(KP)]  # frame of each keypoint's joint
            local = np.einsum("nkba,nkb->nka", gk, res) / f["s"][:, None, None]
            for k in range(21):
                sel = f["w"][:, k] & good
                if sel.sum() >= 50:
                    step[side, k] = np.median(local[sel, k], 0)
                    spread[side, k] = 1.4826 * np.median(np.abs(err[sel, k] - np.median(err[sel, k])))
        allrms = np.concatenate(rms_all) * 1000 if rms_all else np.array([np.nan])
        history.append({"round": r, "rms_median_mm": float(np.nanmedian(allrms)),
                        "rms_p95_mm": float(np.nanpercentile(allrms, 95)),
                        "step_max_mm": float(np.abs(step).max() * 1000)})  # fmt: skip
        if r == rounds:
            break
        d.offsets = np.clip(d.offsets + step, -0.02, 0.02)
    # per-keypoint σ from the final residual magnitude (both sides), floor 4 mm
    sig = np.nanmedian(spread, 0)
    d.sigma = np.where(np.isfinite(sig), np.maximum(sig * 1.5, 0.004), 0.006)
    return d, history


def evaluate(eps: list, d: Definition, options: Options | None = None) -> dict:
    options = options or Options()
    outs = fit_episodes(eps, d, options, return_markers=True)
    rms, mx, flags, bone, nvalid = [], [], [], [], 0
    shape_res = []
    for (x, jv, hv), o in zip(eps, outs, strict=True):
        for side in (0, 1):
            v = inner(o["valid"][:, side])
            nvalid += int(v.sum())
            rms.append(o["fit_rms_mm"][v, side])
            mx.append(o["fit_max_mm"][v, side])
            flags.append(o["flags"][v, side])
            # observed bone length deviation from the sequence's shape (fitted markers' bones)
            a, b = np.array(SEGMENTS[:20]).T
            ok = jv[v][:, side][:, a] & jv[v][:, side][:, b]
            obs = np.linalg.norm(x[v][:, side][:, a] - x[v][:, side][:, b], axis=-1)
            mod = np.linalg.norm(o["markers"][v][:, side][:, a] - o["markers"][v][:, side][:, b], axis=-1)
            bone.append(np.abs(obs / np.maximum(mod, 1e-6) - 1)[ok])
            if o["shape_fit"][side]:
                shape_res.append(o["shape_fit"][side]["residual_mm"])
    rms, mx, fl, bone = (np.concatenate(a) if a else np.zeros(0) for a in (rms, mx, flags, bone))
    if not len(rms):
        return {"hand_frames": 0}
    # held-out keypoints
    held = []
    for side in (0, 1):
        f = _fit_side(hand(SIDES[side]), d, side, eps, options, holdout=0.2, seed=1)
        if f:
            e = np.linalg.norm(f["x"] - f["mk"], axis=-1)[f["hidden"]]
            held.append(e)
    held = np.concatenate(held) * 1000 if held else np.array([np.nan])
    return {
        "hand_frames": int(nvalid),
        "rms_mm": {"median": float(np.median(rms)), "p95": float(np.percentile(rms, 95))},
        "max_mm": {"median": float(np.median(mx)), "p95": float(np.percentile(mx, 95))},
        "bone_dev": {"median": float(np.median(bone)), "p95": float(np.percentile(bone, 95))} if len(bone) else None,
        "heldout_mm": {"median": float(np.nanmedian(held)), "p95": float(np.nanpercentile(held, 95))},
        "shape_segment_rms_mm": float(np.nanmedian(shape_res)) if shape_res else None,
        "flag_rate": {k: float(((fl & b) > 0).mean()) for k, b in FLAGS.items()},
        "flagged_any": float((fl > 0).mean()),
        "flagged_quality": float(((fl & ~(FLAGS["sparse_input"] | FLAGS["default_shape"])) > 0).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="/tmp/blanchon1/ego/samples")
    ap.add_argument("--families", default="")
    ap.add_argument("--write", action="store_true", help="update calibration.json")
    ap.add_argument("--report", default="")
    ap.add_argument("--w-prior", type=float, default=Options.w_prior)
    args = ap.parse_args()
    torch.set_num_threads(4)
    root = Path(args.samples)
    families = args.families.split(",") if args.families else sorted(FAMILY_DEFINITION)
    by_def: dict[str, list] = {}
    for fam in families:
        eps = []
        for p in sorted((root / fam).glob("*.parquet")):
            x, jv, hv = read(p)
            if hv.any():
                eps.append((x, jv, hv))
        if eps:
            by_def.setdefault(FAMILY_DEFINITION[fam], []).append((fam, eps))
    options = Options(w_prior=args.w_prior)
    cal = json.loads((HERE / "calibration.json").read_text()) if (HERE / "calibration.json").exists() else {}
    cal.setdefault("definitions", {})
    cal.setdefault("families", {})
    report = {}
    for key, fams in by_def.items():
        eps = [e for _, fe in fams for e in fe]
        d, history = calibrate(eps, options=options, name=key)
        print(key, json.dumps(history), flush=True)
        cal["definitions"][key] = {
            "offsets_m": d.offsets.round(5).tolist(), "sigma_m": d.sigma.round(5).tolist(),
            "families": [f for f, _ in fams], "rounds": history,
            "offset_norm_mm": {s: np.linalg.norm(d.offsets[i], axis=-1).round(4).__mul__(1000).round(1).tolist()
                               for i, s in enumerate(SIDES)},
        }  # fmt: skip
        for fam, fe in fams:
            cal["families"][fam] = key
            base = evaluate(fe, Definition(name="soma"), options)
            cali = evaluate(fe, d, options)
            report[fam] = {"definition": key, "uncalibrated": base, "calibrated": cali}
            print(fam, json.dumps({"rms_med": [round(base.get("rms_mm", {}).get("median", np.nan), 2), round(cali.get("rms_mm", {}).get("median", np.nan), 2)],
                                   "heldout_med": [round(base.get("heldout_mm", {}).get("median", np.nan), 2), round(cali.get("heldout_mm", {}).get("median", np.nan), 2)],
                                   "frames": cali.get("hand_frames"), "flagged": cali.get("flagged_quality")}), flush=True)  # fmt: skip
    if args.write:
        (HERE / "calibration.json").write_text(json.dumps(cal, indent=1) + "\n")
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
