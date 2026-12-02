"""Build the SOMA-X hand constants (`somax_hand.npz`, committed), the test reference and the
viewer asset from a SOMA-X checkout. Development only: needs SOMA-X (torch mode, no Warp kernels
are used) and its assets; the runtime module needs neither.

    python -m r4r.ego.somax.build --soma /path/SOMA-X [--viewer DIR] [--reference tests/...npz]

Everything exported is from SOMA-X's native hand assets (`SOMAHand.npz`, `SOMA_template_rig.usda`,
Apache-2.0, https://huggingface.co/nvidia/SOMA-X); nothing from MANO.

Conventions (checked here against `SOMAHandLayer.pose`, both hands):

- SOMA pose `R_j` (axis-angle `poses[:, j]`, T-pose-relative, `absolute_pose=False`).
- `O0` = the wrist T-pose orient (identical for both hands). The world rotation of joint j
  relative to the zero pose is `G_j = G_parent · O0ᵀ R_j O0` (root: `G_0 = O0ᵀ R_0 O0`).
- Zero-pose joints `Z(β, s) = s · (Z0 + Zd·β)` (linear in β: regression residual reported);
  posed joints `P_0 = t + Z_0`, `P_j = P_parent + G_parent (Z_j − Z_parent)`.
- LBS (bind pose ≠ zero pose; the bind-from-zero rotations `Q_j` do not depend on β):
  `K_j = G_j Q_j`, `v' = Σ_j w_vj (K_j (v − b_j) + P_j)` with the bind mesh `v = s (V0 + Vd β)` and
  bind joints `b = s (B0 + Bd β)`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KP = [0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24]
ACTIVE = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22, 23]
HF_REPO, HF_REVISION = "nvidia/SOMA-X", "75acbe89a5082d2d36f1150bde8fb7d7b8d77f42"


def _rodrigues(w):  # noqa: ANN001, ANN202
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(w.reshape(-1, 3)).as_matrix().reshape(*w.shape[:-1], 3, 3)


def side_constants(soma: Path, side: str, samples: int = 60000, seed: int = 0) -> tuple[dict, dict, dict]:
    import torch

    sys.path.insert(0, str(soma))
    from soma.geometry.rig_utils import remove_joint_orient_local
    from soma.hand import SOMAHandLayer

    assets = soma / "assets"
    layer = SOMAHandLayer(data_root=str(assets), hand_type=side, device="cpu", mode="torch",
                          correctives_model_path=None)  # fmt: skip
    parents = layer.joint_parent_ids.tolist()
    names = list(layer.rig_data["joint_names"])
    orient = layer._t_pose_orient.double()  # (25, 3, 3) T-pose world orients
    o0 = orient[0]
    rng = np.random.default_rng(seed)

    def identity(beta, scale=1.0):  # noqa: ANN001, ANN202
        layer.prepare_identity(torch.tensor(beta, dtype=torch.float32), global_scale=scale)
        with torch.no_grad():
            out = layer.pose(torch.zeros(len(beta), 25, 3))
        bind = layer._cached_bind_transforms_world.detach().double()
        return (out["joints"].double().numpy(), bind[..., :3, 3].numpy(), bind[..., :3, :3].numpy(),
                layer._cached_rest_shape.detach().double().numpy())  # fmt: skip

    # linear identity bases by regression (beta ~ N(0, 1.5^2)), checked on held-out samples
    betas = np.concatenate([np.zeros((1, 20)), rng.standard_normal((160, 20)) * 1.5])
    zj, bj, brot, verts = identity(betas)
    design = np.concatenate([np.ones((len(betas), 1)), betas], 1)

    def fit(y):  # noqa: ANN001, ANN202
        coef, *_ = np.linalg.lstsq(design, y.reshape(len(y), -1), rcond=None)
        return coef[0].reshape(y.shape[1:]), np.moveaxis(coef[1:].reshape(20, *y.shape[1:]), 0, -1)

    Z0, Zd = fit(zj)
    B0, Bd = fit(bj)
    V0, Vd = fit(verts)
    test = rng.standard_normal((40, 20)) * 2.0
    zt, bt, rt, vt = identity(test)
    err = {
        "zero_pose_joints_mm": float(np.abs(Z0 + np.einsum("jkb,nb->njk", Zd, test) - zt).max() * 1000),
        "bind_joints_mm": float(np.abs(B0 + np.einsum("jkb,nb->njk", Bd, test) - bt).max() * 1000),
        "bind_vertices_mm": float(np.abs(V0 + np.einsum("vkb,nb->nvk", Vd, test) - vt).max() * 1000),
    }
    # bind-from-zero-pose rotations: W^z_j = O0^T O_j at the zero pose, bind world rotation Bw_j
    wz = (o0.T @ orient).numpy()
    q_all = np.einsum("jab,njcb->njac", wz, rt)  # W^z_j Bw_j^T
    Q = q_all.mean(0)
    u, _, vt_ = np.linalg.svd(Q)
    Q = u @ vt_
    err["bind_rotation_spread_deg"] = float(np.degrees(np.arccos(np.clip(
        (np.einsum("njab,jab->nj", q_all, Q) - 1) / 2, -1, 1))).max())  # fmt: skip
    # global scale: everything positional scales by s
    zs, bs, _, vs = identity(test[:4], scale=1.13)
    err["global_scale_mm"] = float(max(np.abs(zs - 1.13 * zt[:4]).max(), np.abs(vs - 1.13 * vt[:4]).max()) * 1000)

    # pose prior: per-joint Gaussian on log(O0^T R_j O0) of SOMA's own pose PCA (bind-relative
    # expmaps of joints 1-24) converted to the T-pose-relative convention
    m = np.load(assets / "SOMAHand.npz")
    p = f"{side}_pose_"
    z = rng.standard_normal((samples, len(m[p + "eigenvalues"])))
    e = m[p + "mean"].reshape(-1) + (z * np.sqrt(m[p + "eigenvalues"])) @ m[p + "components"]
    rel = np.tile(np.eye(3), (samples, 25, 1, 1))
    rel[:, 1:] = _rodrigues(e.reshape(samples, 24, 3))
    absl = m[p + "reference_orient_parent"].swapaxes(-2, -1) @ rel @ m[p + "reference_orient"]
    trel = remove_joint_orient_local(torch.tensor(absl), layer._t_pose_orient.double(),
                                     layer._t_pose_orient_parent_T.double()).numpy()  # fmt: skip
    local = np.einsum("ba,njbc,cd->njad", o0.numpy(), trel, o0.numpy())  # O0^T R O0
    from scipy.spatial.transform import Rotation

    theta = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(samples, 25, 3)
    mu = theta.mean(0)
    cov = np.einsum("nja,njb->jab", theta - mu, theta - mu) / samples + np.eye(3) * np.radians(2.0) ** 2
    w, vec = np.linalg.eigh(cov)
    sqrt_prec = vec @ (np.eye(3)[None] / np.sqrt(w)[:, :, None]) @ vec.swapaxes(-1, -2)
    mu[0], sqrt_prec[0] = 0, 0  # wrist: no prior

    # SOMA reference poses for the tests: random identity, scale, pose, translation
    n = 6
    rb = rng.standard_normal((n, 20))
    rs = rng.uniform(0.85, 1.15, n)
    rp = np.concatenate([rng.standard_normal((n, 1, 3)), rng.standard_normal((n, 24, 3)) * 0.35], 1)
    rt_ = rng.standard_normal((n, 3)) * 0.2
    ref_j, ref_v = [], []
    for k in range(n):
        layer.prepare_identity(torch.tensor(rb[k : k + 1], dtype=torch.float32), global_scale=float(rs[k]))
        with torch.no_grad():
            o = layer.pose(torch.tensor(rp[k : k + 1], dtype=torch.float32),
                           global_translation=torch.tensor(rt_[k : k + 1], dtype=torch.float32))  # fmt: skip
        ref_j.append(o["joints"][0].double().numpy())
        ref_v.append(o["vertices"][0].double().numpy())
    reference = {"shape": rb, "scale": rs, "pose": rp, "transl": rt_, "joints": np.stack(ref_j),
                 "vertices": np.stack(ref_v)[:, ::40]}  # fmt: skip

    constants = {"parents": np.array(parents, np.int16), "O0": o0.numpy(), "Z0": Z0, "Zd": Zd,
                 "prior_mu": mu, "prior_sqrt_prec": sqrt_prec}  # fmt: skip
    weights = layer.skinning_weights.detach().double().numpy()
    faces = layer.faces.detach().numpy() if hasattr(layer, "faces") else None
    viewer = {"names": names, "parents": parents, "O0": o0.numpy(), "Q": Q, "B0": B0, "Bd": Bd,
              "V0": V0, "Vd": Vd, "Z0": Z0, "Zd": Zd, "weights": weights, "faces": faces,
              "full_vertices": np.stack(ref_v)}  # fmt: skip
    print(side, json.dumps({k: round(v, 4) for k, v in err.items()}), flush=True)
    return constants, viewer, {"errors": err, "reference": reference}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--soma", required=True, type=Path)
    ap.add_argument("--viewer", type=Path, default=None)
    ap.add_argument("--reference", type=Path, default=HERE.parents[3] / "tests/ego/data/somax_reference.npz")
    args = ap.parse_args()
    import subprocess

    commit = subprocess.run(["git", "-C", str(args.soma), "rev-parse", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()  # fmt: skip
    digest = hashlib.sha256((args.soma / "assets/SOMAHand.npz").read_bytes()).hexdigest()
    out, refs, viewers, errors = {}, {}, {}, {}
    for side in ("left", "right"):
        c, v, r = side_constants(args.soma, side)
        out |= {f"{side}_{k}": np.asarray(x, np.float32 if x.dtype.kind == "f" else x.dtype) for k, x in c.items()}
        refs |= {f"{side}_{k}": x for k, x in r["reference"].items()}
        viewers[side], errors[side] = v, r["errors"]
    meta = {"soma_x_commit": commit, "hf_repo": HF_REPO, "hf_revision": HF_REVISION,
            "SOMAHand.npz_sha256": digest, "license": "Apache-2.0 (SOMA-X native hand assets)",
            "linearisation_errors": errors, "kp_map": KP, "active": ACTIVE}  # fmt: skip
    out["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(HERE / "somax_hand.npz", **out)
    args.reference.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.reference, **refs, meta=np.array(json.dumps(meta)))
    if args.viewer:
        from r4r.ego.somax.viewer_asset import write

        write(args.viewer, viewers, meta | {"license_file": str(args.soma / "LICENSE")})
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
