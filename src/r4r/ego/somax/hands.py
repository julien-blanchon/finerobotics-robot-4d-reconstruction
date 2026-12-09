"""SOMA-X parameters for unified hands (`publisher.observation.hand_unified.*`, docs/ego-spec.md
"SOMA-X hands"): episodes in, the `somax.*` columns out.

`fit_episodes` fits every (episode, side): shape once per episode and side, pose for all frames
batched across episodes. Outputs per frame, hand axis [left, right], in the joints' camera frame:
`global_orient` [2, 3], `hand_pose` [2, 24, 3] (SOMA-X `SOMAHandLayer.pose` poses[:, 0] and
poses[:, 1:], T-pose relative axis-angle), `shape` [2, 20] (native SOMA identity coefficients),
`scale` [2] (`global_scale`), `transl` [2, 3] (`global_translation`), `valid` [2], `fit_rms_mm`
[2], `fit_max_mm` [2] (over the valid keypoints, against the definition-corrected markers),
`flags` [2] (bitmask `fit.FLAGS`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .fit import FLAGS, SEGMENTS, Definition, Fitter, fit_pose, fit_shape
from .model import KP, SIDES, hand, logm, meta

HERE = Path(__file__).resolve().parent
COLUMNS = {  # name: (shape, dtype)
    "global_orient": ([2, 3], "float32"),
    "hand_pose": ([2, 24, 3], "float32"),
    "shape": ([2, 20], "float32"),
    "scale": ([2], "float32"),
    "transl": ([2, 3], "float32"),
    "valid": ([2], "bool"),
    "fit_rms_mm": ([2], "float32"),
    "fit_max_mm": ([2], "float32"),
    "flags": ([2], "int32"),
}
MIN_KEYPOINTS = 4
CHUNK = 8192
THRESH = {"rms_mm": 15.0, "max_mm": 30.0, "prior_sigma": 4.0, "bone": 0.25, "jump_deg": 90.0, "sparse": 15}


@dataclass
class Options:
    w_prior: float = 0.5
    iters: int = 2
    iters_sparse: int = 6
    w_prior_sparse: float = 1.0


def calibration() -> dict:
    path = HERE / "calibration.json"
    return json.loads(path.read_text()) if path.exists() else {"definitions": {}, "families": {}}


def definition_for(family: str | None, source: str | None = None) -> Definition:
    """The calibrated joint definition of a family (or a source string), else SOMA's own."""
    cal = calibration()
    key = cal["families"].get(family or "")
    if key is None and source:
        for pattern, name in cal.get("sources", {}).items():
            if pattern.lower() in source.lower():
                key = name
                break
    d = cal["definitions"].get(key or "")
    if not d:
        return Definition()
    return Definition(name=key, offsets=np.array(d["offsets_m"], float), sigma=np.array(d["sigma_m"], float))


def _sparse(v: np.ndarray) -> bool:
    return bool(v.any() and v.sum(-1)[v.any(-1)].max() < THRESH["sparse"])


def fit_episodes(
    episodes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    definition: Definition | None = None,
    options: Options | None = None,
    return_markers: bool = False,
) -> list[dict[str, np.ndarray]]:
    """`episodes`: per episode (joints [T, 2, 21, 3], joint_valid [T, 2, 21], valid [T, 2]).
    Returns per episode the somax columns (`COLUMNS`) and, with `return_markers`, the fitted
    keypoints [T, 2, 21, 3] and per-side shape fit records."""
    options = options or Options()
    definition = definition or Definition()
    outs = []
    for x, jv, hv in episodes:
        t = len(x)
        out = {k: np.full([t, *s], np.nan, np.float32) for k, (s, d) in COLUMNS.items() if d == "float32"}
        out["valid"] = np.zeros((t, 2), bool)
        out["flags"] = np.zeros((t, 2), np.int32)
        if return_markers:
            out["markers"] = np.full((t, 2, 21, 3), np.nan, np.float32)
            out["shape_fit"] = [None, None]
        outs.append(out)
    for side in (0, 1):
        model = hand(SIDES[side])
        sparse_all = any(_sparse((jv[:, side] & hv[:, side, None] & np.isfinite(x[:, side]).all(-1))) for x, jv, hv in episodes)
        fitter = Fitter(model, definition, side, w_prior=options.w_prior_sparse if sparse_all else options.w_prior)
        xs, ws, zs, ss, where = [], [], [], [], []
        for e, (x, jv, hv) in enumerate(episodes):
            v = jv[:, side] & hv[:, side, None] & np.isfinite(x[:, side]).all(-1)
            frames = np.flatnonzero(v.sum(-1) >= MIN_KEYPOINTS)
            if not len(frames):
                continue
            xe = np.where(v[..., None], x[:, side], np.nan).astype(np.float64)
            shape = fit_shape(model, xe[frames], v[frames], definition.offsets[side])
            if return_markers:
                outs[e]["shape_fit"][side] = shape
            beta, scale = torch.tensor(shape["shape"]), torch.tensor(shape["scale"])
            z = model.zero_joints(beta, scale)
            xs.append(torch.tensor(np.nan_to_num(xe[frames]), dtype=torch.float32))
            ws.append(torch.tensor(v[frames], dtype=torch.float32))
            zs.append(z[None].expand(len(frames), 25, 3))
            ss.append(torch.full((len(frames),), float(scale)))
            where.append((e, frames, shape))
            out = outs[e]
            out["shape"][frames, side] = shape["shape"]
            out["scale"][frames, side] = shape["scale"]
            if shape["default"]:
                out["flags"][frames, side] |= FLAGS["default_shape"]
        if not xs:
            continue
        X, W, Z, S = torch.cat(xs), torch.cat(ws), torch.cat(zs), torch.cat(ss)
        res = {"go": [], "hp": [], "tr": [], "mk": [], "took": [], "maha": []}
        for a in range(0, len(X), CHUNK):
            sl = slice(a, a + CHUNK)
            sparse = (W[sl].sum(-1) < THRESH["sparse"]).any()
            iters = options.iters_sparse if sparse else options.iters
            o = fit_pose(fitter, X[sl], W[sl], Z[sl], S[sl], iters=iters)
            soma = model.to_soma(o["local"], o["root"], Z[sl])
            theta = logm(o["local"][:, fitter.ch])
            maha = torch.einsum("fsab,nfsb->nfsa", fitter.sp, theta - fitter.mu).norm(dim=-1).amax((1, 2))
            res["go"].append(soma["global_orient"])
            res["hp"].append(soma["hand_pose"])
            res["tr"].append(soma["transl"])
            res["mk"].append(o["markers"])
            res["took"].append(o["took"])
            res["maha"].append(maha)
        go, hp, tr, mk = (torch.cat(res[k]).numpy() for k in ("go", "hp", "tr", "mk"))
        took, maha = torch.cat(res["took"]).numpy(), torch.cat(res["maha"]).numpy()
        wv = W.numpy() > 0
        err = np.linalg.norm(mk - X.numpy(), axis=-1)
        rms = np.sqrt((np.where(wv, err, 0) ** 2).sum(-1) / wv.sum(-1)) * 1000
        mx = np.where(wv, err, 0).max(-1) * 1000
        at = 0
        for e, frames, shape in where:
            k = slice(at, at + len(frames))
            at += len(frames)
            out = outs[e]
            ok = np.isfinite(go[k]).all(-1) & np.isfinite(hp[k]).all((-1, -2)) & np.isfinite(tr[k]).all(-1)
            f = np.zeros(len(frames), np.int32)
            nvalid = wv[k].sum(-1)
            f |= np.where(nvalid < THRESH["sparse"], FLAGS["sparse_input"], 0)
            high = (rms[k] > THRESH["rms_mm"]) | (mx[k] > THRESH["max_mm"])
            f |= np.where(high, FLAGS["high_residual"], 0)
            f |= np.where(maha[k] > THRESH["prior_sigma"], FLAGS["implausible_pose"], 0)
            f |= np.where(~took[k] & high, FLAGS["not_converged"], 0)
            f |= np.where(_bone_outliers(X.numpy()[k], wv[k], mk[k]), FLAGS["bone_outlier"], 0)
            f |= np.where(_mirrored(X.numpy()[k], wv[k], side), FLAGS["chirality"], 0)
            f |= np.where(_jumps(go[k], frames), FLAGS["temporal_jump"], 0)
            sel = frames[ok]
            out["global_orient"][sel, side] = go[k][ok]
            out["hand_pose"][sel, side] = hp[k][ok]
            out["transl"][sel, side] = tr[k][ok]
            out["fit_rms_mm"][sel, side] = rms[k][ok]
            out["fit_max_mm"][sel, side] = mx[k][ok]
            out["flags"][frames, side] |= f
            out["flags"][frames[~ok], side] = 0
            out["valid"][sel, side] = True
            invalid = np.setdiff1d(np.arange(len(out["valid"])), sel)
            for name in ("shape", "scale"):
                out[name][invalid, side] = np.nan
            out["flags"][invalid, side] = 0
            if return_markers:
                out["markers"][sel, side] = mk[k][ok]
    return outs


def _bone_outliers(x: np.ndarray, v: np.ndarray, mk: np.ndarray) -> np.ndarray:
    a, b = np.array(SEGMENTS[:20]).T  # tree bones only (palm widths move with cupping)
    ok = v[:, a] & v[:, b]
    obs = np.linalg.norm(x[:, a] - x[:, b], axis=-1)
    mod = np.linalg.norm(mk[:, a] - mk[:, b], axis=-1)
    # the model's bone between two keypoints is fixed (rigid segment) except wrist-MCP (metacarpal joint)
    rel = np.abs(obs / np.maximum(mod, 1e-6) - 1)
    return (ok & (rel > THRESH["bone"])).any(-1)


def _handedness(p: np.ndarray) -> np.ndarray:
    """Sign of (index MCP − wrist) × (pinky MCP − wrist) · (thumb CMC − wrist): fixed by anatomy for
    each side (the CMC sits on one side of the palm plane), whatever the pose; 0 when too flat."""
    n = np.cross(p[..., 5, :] - p[..., 0, :], p[..., 17, :] - p[..., 0, :])
    d = p[..., 1, :] - p[..., 0, :]
    t = (n * d).sum(-1) / np.maximum(np.linalg.norm(n, axis=-1) * np.linalg.norm(d, axis=-1), 1e-12)
    return np.where(np.abs(t) > 0.15, np.sign(t), 0)


def _expected_handedness(side: int) -> float:
    from .model import hand

    z = hand(SIDES[side]).Z0.numpy()[list(KP)]
    return float(_handedness(z))


def _mirrored(x: np.ndarray, v: np.ndarray, side: int) -> np.ndarray:
    """The observed palm is the other hand's (wrist, index and pinky MCP, thumb CMC valid)."""
    ok = v[:, [0, 1, 5, 17]].all(-1)
    return ok & (_handedness(x) == -_expected_handedness(side))


def _jumps(go: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Wrist rotation change > THRESH between consecutive frames (both fitted)."""
    out = np.zeros(len(frames), bool)
    if len(frames) < 2:
        return out
    r = torch.tensor(go, dtype=torch.float64)
    from .model import expm

    m = expm(r)
    rel = m[:-1].transpose(-1, -2) @ m[1:]
    ang = np.degrees(logm(rel).norm(dim=-1).numpy())
    consecutive = np.diff(frames) == 1
    jump = consecutive & (ang > THRESH["jump_deg"])
    out[1:] |= jump
    return out


def feature_info(definition: Definition, options: Options) -> dict:
    """The info block shared by the somax features."""
    m = meta()
    return {
        "model": "SOMA-X hand (SOMAHandLayer, identity_model_type='soma', lod mid)",
        "soma_x": {"commit": m["soma_x_commit"], "hf_repo": m["hf_repo"], "hf_revision": m["hf_revision"],
                   "license": "Apache-2.0"},  # fmt: skip
        "convention": "SOMAHandLayer(hand_type=left|right).prepare_identity(shape, global_scale=scale); "
        "pose(cat(global_orient, hand_pose), global_translation=transl, absolute_pose=False): "
        "joints/vertices in the camera frame of the unified joints (metres, OpenCV axes)",
        "hands": ["left", "right"],
        "frame": "camera",
        "fit": {"definition": definition.name, "w_prior": options.w_prior, "lm_iters": options.iters,
                "fitter": "r4r.ego.somax (shape per episode and side, batched LM)",
                "linearised_identity": "rest joints linear in shape (≤ 0.2 mm for |shape| ≤ 2)"},  # fmt: skip
        "flags": FLAGS,
        "thresholds": THRESH,
        "keypoints": list(KP),
    }
