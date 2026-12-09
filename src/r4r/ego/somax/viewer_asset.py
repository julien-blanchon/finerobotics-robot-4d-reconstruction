"""The SOMA-X hand viewer asset: template mesh, identity basis, skin weights and rig for an
in-browser LBS of `…hand_unified.somax.*` (docs/ego-spec.md, "SOMA-X hands").

Files (`write`): `somax_hand_viewer.json` (header: rig constants as JSON numbers, and the
layout of the binary) and `somax_hand_viewer.bin` (little-endian arrays at the offsets the
header gives), plus `LICENSE` (Apache-2.0) and `NOTICE` (attribution). `read` loads it back and
`lbs` is the reference implementation of the formula in the header (numpy).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

FORMULA = [
    "Inputs per hand-frame: global_orient r_0 [3], hand_pose r_1..r_24 [24,3] (axis-angle), shape beta [20], "
    "scale s, transl t [3]; side picks the 'left' or 'right' block.",
    "R_j = Rodrigues(r_j) for j = 0..24.",
    "Bind mesh v = s * (V0 + sum_k beta_k Vd[k]) [V,3]; bind joints b = s * (B0 + sum_k beta_k Bd[k]) [25,3]; "
    "zero-pose joints z = s * (Z0 + sum_k beta_k Zd[k]) [25,3].",
    "World rotation relative to the zero pose: G_0 = O0^T R_0 O0; G_j = G_parent(j) O0^T R_j O0 (joints in index order: "
    "parents come first).",
    "Joint positions: P_0 = t + z_0; P_j = P_parent(j) + G_parent(j) (z_j - z_parent(j)).",
    "Skinning: K_j = G_j Q_j; v'_i = sum_{n<k} weights[i,n] * (K_{J} (v_i - b_{J}) + P_{J}) with J = joints[i,n].",
    "All in metres, in the frame of the joints (the camera named by the feature info, OpenCV axes).",
]


def write(out: Path, sides: dict[str, dict], meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    blobs: list[bytes] = []
    layout: dict[str, dict] = {}
    offset = 0

    def put(key: str, array: np.ndarray, dtype: str) -> None:
        nonlocal offset
        a = np.ascontiguousarray(array, dtype=dtype)
        pad = (-offset) % 16
        if pad:
            blobs.append(b"\0" * pad)
            offset += pad
        layout[key] = {"offset": offset, "dtype": a.dtype.str.lstrip("<|"), "shape": list(a.shape)}
        blobs.append(a.tobytes(order="C"))
        offset += a.nbytes

    header: dict = {"format": "r4r-somax-hand-viewer/1", "formula": FORMULA, "sides": {}}
    for side, d in sides.items():
        w = d["weights"]
        k = int((w > 0).sum(1).max())
        order = np.argsort(-w, axis=1)[:, :k]
        tw = np.take_along_axis(w, order, 1)
        tw = tw / tw.sum(1, keepdims=True)
        p = f"{side}/"
        put(p + "V0", d["V0"], "<f4")
        put(p + "Vd", np.moveaxis(d["Vd"], -1, 0), "<f4")  # [20, V, 3]
        put(p + "faces", d["faces"], "<u2")
        put(p + "weights", tw, "<f4")
        put(p + "joints", order, "<u1")
        put(p + "B0", d["B0"], "<f4")
        put(p + "Bd", np.moveaxis(d["Bd"], -1, 0), "<f4")
        put(p + "Z0", d["Z0"], "<f4")
        put(p + "Zd", np.moveaxis(d["Zd"], -1, 0), "<f4")
        header["sides"][side] = {
            "joint_names": d["names"],
            "parents": [int(x) for x in d["parents"]],
            "O0": np.asarray(d["O0"], float).round(8).tolist(),
            "Q": np.asarray(d["Q"], float).round(8).tolist(),
            "vertices": int(d["V0"].shape[0]),
            "faces": int(d["faces"].shape[0]),
            "weights_per_vertex": k,
            "lod": "mid",
        }
    header["arrays"] = layout
    header["binary"] = "somax_hand_viewer.bin"
    lic = Path(meta.get("license_file", ""))
    meta = {k: v for k, v in meta.items() if k != "license_file"}
    header["source"] = meta
    (out / "somax_hand_viewer.bin").write_bytes(b"".join(blobs))
    (out / "somax_hand_viewer.json").write_text(json.dumps(header, indent=1) + "\n")
    if lic.is_file():
        shutil.copyfile(lic, out / "LICENSE")
    (out / "NOTICE").write_text(
        "SOMA-X hand model data (template mesh, faces, skin weights, identity basis, rig).\n"
        "Derived from NVIDIA SOMA-X native assets (SOMAHand.npz, SOMA_template_rig.usda),\n"
        f"https://huggingface.co/{meta['hf_repo']} revision {meta['hf_revision']},\n"
        f"code https://github.com/NVlabs/SOMA-X commit {meta['soma_x_commit']}.\n"
        "Copyright (c) NVIDIA Corporation. Licensed under the Apache License, Version 2.0 (LICENSE).\n"
        "Modifications by r4r: identity basis linearised by least squares (bind mesh, bind and zero-pose\n"
        "joints as linear functions of the 20 identity coefficients), skin weights kept as the top-k\n"
        "nonzero entries per vertex, data re-serialised. No MANO data is included.\n"
    )


def read(path: Path) -> dict:
    header = json.loads((path / "somax_hand_viewer.json").read_text())
    blob = (path / header["binary"]).read_bytes()
    out: dict = {}
    for side, info in header["sides"].items():
        d = {k: np.asarray(v) for k, v in info.items() if k in ("O0", "Q", "parents")}
        for key, a in header["arrays"].items():
            s, name = key.split("/")
            if s == side:
                n = int(np.prod(a["shape"]))
                d[name] = np.frombuffer(blob, np.dtype("<" + a["dtype"]) if a["dtype"] != "u1" else np.uint8,
                                        n, a["offset"]).reshape(a["shape"])  # fmt: skip
        out[side] = d
    return out


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(w, axis=-1, keepdims=True)[..., None]
    k = w / np.maximum(th[..., 0], 1e-12)
    x, y, z = np.moveaxis(k, -1, 0)
    o = np.zeros_like(x)
    kx = np.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*w.shape[:-1], 3, 3)
    return np.eye(3) + np.sin(th) * kx + (1 - np.cos(th)) * kx @ kx


def lbs(asset: dict, side: str, global_orient, hand_pose, shape, scale, transl) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN001
    """Vertices [N, V, 3] and joints [N, 25, 3] by the header's formula (one side, N frames)."""
    d = asset[side]
    r = _rodrigues(np.concatenate([np.asarray(global_orient, float)[:, None], np.asarray(hand_pose, float)], 1))
    o0, q, par = d["O0"], d["Q"], d["parents"]
    s = np.asarray(scale, float)[:, None, None]
    beta = np.asarray(shape, float)
    v = s * (d["V0"] + np.einsum("kvc,nk->nvc", d["Vd"], beta))
    b = s * (d["B0"] + np.einsum("kjc,nk->njc", d["Bd"], beta))
    z = s * (d["Z0"] + np.einsum("kjc,nk->njc", d["Zd"], beta))
    loc = o0.T @ r @ o0
    g = [loc[:, 0]]
    p = [np.asarray(transl, float) + z[:, 0]]
    for j in range(1, 25):
        a = par[j]
        g.append(g[a] @ loc[:, j])
        p.append(p[a] + np.einsum("nab,nb->na", g[a], z[:, j] - z[:, a]))
    g, p = np.stack(g, 1), np.stack(p, 1)
    k = g @ q
    idx = d["joints"].astype(int)
    kv = k[:, idx]  # [N, V, n, 3, 3]
    moved = np.einsum("nvkab,nvkb->nvka", kv, v[:, :, None] - b[:, idx]) + p[:, idx]
    return np.einsum("vk,nvka->nva", d["weights"], moved), p
