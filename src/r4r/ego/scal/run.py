"""Self-calibration driver: sample clips of a camera, run the estimators, compare with ground truth.

    python -m r4r.ego.scal.run sample --repo R --root datasets/X --cam main --out DIR [--clips 6 --frames 60
        --stride 6 --where vendor=... --min-move 0.1]
    python -m r4r.ego.scal.run sfm DIR --model OPENCV [--refine-pp]
    python -m r4r.ego.scal.run rot DIR
    python -m r4r.ego.scal.run vp DIR

`DIR/clip-NN/` holds `images/*.jpg` (inner frames only) and `meta.json` (episode, frame indices, the
recorded lens when the root has one, the recorded camera pose rows when it has them, record notes)."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from r4r.ego.scal import sfm
from r4r.ego.scal.compare import focal_error, lens_error
from r4r.ego.scal.hub import Root, clip, record_lens


def _notes_match(rec: dict, where: dict[str, str]) -> bool:
    notes = rec.get("notes", {})
    return all(str(notes.get(k)) == v for k, v in where.items())


def sample(args: argparse.Namespace) -> None:
    out = Path(args.out)
    root = Root(args.repo, args.root, args.revision, cache=Path(args.cache))
    files = root.meta_files()
    rng = np.random.default_rng(args.seed)
    take = files if len(files) <= args.meta_files else [files[i] for i in
                                                         np.linspace(0, len(files) - 1, args.meta_files).astype(int)]  # fmt: skip
    episodes = root.episodes(take, args.cam)
    need = args.frames * args.stride / 0.8 + 10
    episodes = [e for e in episodes if e["length"] >= need]
    rng.shuffle(episodes)
    where = dict(w.split("=", 1) for w in args.where)
    pose_col = f"observation.camera.{args.cam}.pose"
    k_col = f"observation.camera.{args.cam}.intrinsics"
    d_col = f"observation.camera.{args.cam}.distortion"
    done = len(list(out.glob("clip-*/meta.json")))
    tried = 0
    for ep in episodes:
        if done >= args.clips or tried >= args.max_tries:
            break
        tried += 1
        rec = root.record(ep)
        if where and not _notes_match(rec, where):
            continue
        idx = clip(ep["length"], args.frames, args.stride, rng)
        cols = {}
        try:
            cols = root.columns(ep, [k_col, d_col, pose_col], idx)
        except Exception:  # noqa: BLE001 - a root without the pose column
            try:
                cols = root.columns(ep, [k_col, d_col], idx)
            except Exception:  # noqa: BLE001
                cols = {}
        move = None
        if pose_col in cols and np.isfinite(cols[pose_col]).all():
            xyz = cols[pose_col][:, :3]
            move = float(np.linalg.norm(xyz.max(0) - xyz.min(0)))
            if move < args.min_move:
                print(f"skip ep {ep['episode_index']}: camera moved {move:.3f} m", flush=True)
                continue
        frames = root.frames(ep, args.cam, idx, args.fps)
        if len(frames) < 0.9 * len(idx):
            print(f"skip ep {ep['episode_index']}: {len(frames)}/{len(idx)} frames decoded", flush=True)
            continue
        folder = out / f"clip-{done:02d}"
        sfm.write_frames(frames, folder / "images")
        truth = record_lens(rec, args.cam)
        meta = {
            "repo": args.repo, "root": args.root, "revision": args.revision, "cam": args.cam,
            "episode_index": ep["episode_index"], "length": ep["length"], "indices": idx.tolist(),
            "fps": args.fps, "width": int(frames[0].shape[1]), "height": int(frames[0].shape[0]),
            "truth": sfm.lens_dict(truth) if truth is not None else None,
            "intrinsics_col": cols[k_col][0].tolist() if k_col in cols else None,
            "distortion_col": cols[d_col][0].tolist() if d_col in cols else None,
            "pose": cols[pose_col].tolist() if pose_col in cols else None,
            "move_m": move, "notes": rec.get("notes", {}),
        }  # fmt: skip
        sfm.save(folder / "meta.json", meta)
        print(f"clip {done}: ep {ep['episode_index']} frames {len(frames)} move {move}", flush=True)
        done += 1


def _clips(folder: Path) -> list[Path]:
    return sorted(p.parent for p in folder.glob("clip-*/meta.json"))


def _truth(folder: Path) -> list:
    out = []
    for c in _clips(folder):
        t = json.loads((c / "meta.json").read_text())["truth"]
        out.append(sfm.lens_from(t) if t else None)
    return out


def _score(lens_d: dict, truths: list) -> dict | None:
    truths = [t for t in truths if t is not None]
    if not truths:
        return None
    est = sfm.lens_from(lens_d)
    errs = [lens_error(t, est) for t in truths]
    # Diagnostic: the same with the truth's centre (separates centre error from focal + distortion)
    centred = [lens_error(t, replace(est, cx=t.cx, cy=t.cy)) for t in truths]
    inner = [lens_error(t, est, inner=0.7) for t in truths]
    return {"focal_err_pct": float(np.median([focal_error(t, est) for t in truths])),
            "px_median": float(np.median([e["median"] for e in errs])),
            "px_p95": float(np.median([e["p95"] for e in errs])),
            "px_max": float(np.median([e["max"] for e in errs])),
            "px_p95_inner70": float(np.median([e["p95"] for e in inner])),
            "px_p95_truth_centre": float(np.median([e["p95"] for e in centred]))}  # fmt: skip


def run_sfm(args: argparse.Namespace) -> None:
    folder = Path(args.dir)
    tag = args.tag or f"ms-{args.model}{'-pp' if args.refine_pp else ''}"
    fixed = {int(k): float(v) for k, v in (kv.split("=") for kv in args.fix)} if args.fix else None
    hfovs = tuple(args.hfovs) if args.hfovs else (sfm.FISHEYE_HFOVS if args.model in sfm.FISHEYE_MODELS else sfm.START_HFOVS)
    results = []
    truths = _truth(folder)
    for c, truth in zip(_clips(folder), truths, strict=True):
        if args.only and c.name not in args.only:
            continue
        meta = json.loads((c / "meta.json").read_text())
        t0 = time.time()
        r = sfm.multistart(c / "images", Path(args.work) / folder.name / c.name / args.model, args.model,
                           meta["width"], meta["height"], hfovs, threads=args.threads, fixed=fixed,
                           refine_pp=args.refine_pp)  # fmt: skip
        r["clip"] = c.name
        r["seconds"] = round(time.time() - t0, 1)
        if r.get("lens"):
            r["score"] = _score(r["lens"], [truth])
        results.append(r)
        print(json.dumps({"clip": c.name, "stable": r.get("stable"), "focals": [round(f, 1) for f in r.get("focals", [])],
                          "reproj": [round(x.get("reproj_px", -1), 3) for x in r["runs"]],
                          "reg": [round(x.get("registered", 0), 2) for x in r["runs"]],
                          "ferr": r.get("score") and round(r["score"]["focal_err_pct"], 2), "s": r["seconds"]}), flush=True)  # fmt: skip
    combined = sfm.combine(results)
    if combined.get("ok"):
        combined["score"] = _score(combined["lens"], truths)
    sfm.save(folder / f"{tag}.json", {"clips": results, "combined": combined, "hfovs": hfovs, "fixed": fixed})
    print("COMBINED", json.dumps(combined), flush=True)


def evaluate(args: argparse.Namespace) -> None:
    """Re-apply the stability rule and the combination to a saved multistart JSON (and score)."""
    path = Path(args.json)
    d = json.loads(path.read_text())
    folder = path.parent
    truths = _truth(folder)
    clips = [sfm.restable(c) for c in d["clips"]]
    combined = sfm.combine(clips)
    if combined.get("ok"):
        combined["score"] = _score(combined["lens"], truths)
    from r4r.ego.scal.rot import pose_focal

    metas = {c.name: json.loads((c / "meta.json").read_text()) for c in _clips(folder)}
    meta_dir = Path(args.meta_dir) if args.meta_dir else None
    if meta_dir:
        metas = {c.name: json.loads((c / "meta.json").read_text()) for c in _clips(meta_dir)}
    for c in clips:
        pose = metas.get(c["clip"], {}).get("pose")
        if c.get("stable") and pose and np.isfinite(np.array(pose, float)).all():
            try:
                c["pose_check"] = pose_focal(c["best"]["best"], pose)
            except Exception as error:  # noqa: BLE001
                c["pose_check"] = {"error": repr(error)}
    checks = [c["pose_check"]["f_pose"] for c in clips if c.get("pose_check", {}).get("pairs", 0) >= 10]
    if checks and combined.get("ok"):
        combined["pose_focal"] = {"median": float(np.median(checks)), "clips": len(checks),
                                  "vs_sfm_pct": 100 * (float(np.median(checks)) / np.mean(combined["lens"]["params"][:2]) - 1)}  # fmt: skip
    out = {"clips": [{"clip": c["clip"], "stable": c["stable"], "focals": c.get("focals"), "pose_check": c.get("pose_check"),
                      "f": c.get("lens") and float(np.mean(c["lens"]["params"][:2])),
                      "score": c.get("lens") and _score(c["lens"], [truths[int(c["clip"].split("-")[1])]])} for c in clips],
           "combined": combined}  # fmt: skip
    path.with_suffix(".eval.json").write_text(json.dumps(out, indent=1))
    for c in out["clips"]:
        pc = c.get("pose_check") or {}
        print(c["clip"], c["stable"], [round(f, 1) for f in c["focals"] or []], c["score"] and round(c["score"]["focal_err_pct"], 2),
              pc.get("f_pose") and round(pc["f_pose"], 1), pc.get("pairs"))
    print("COMBINED", json.dumps({k: v for k, v in combined.items() if k != "mad"}))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--repo", required=True)
    s.add_argument("--root", required=True)
    s.add_argument("--revision", default="main")
    s.add_argument("--cam", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--clips", type=int, default=6)
    s.add_argument("--frames", type=int, default=60)
    s.add_argument("--stride", type=int, default=6)
    s.add_argument("--fps", type=float, default=30.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--meta-files", type=int, default=3)
    s.add_argument("--max-tries", type=int, default=60)
    s.add_argument("--min-move", type=float, default=0.10)
    s.add_argument("--where", nargs="*", default=[])
    s.add_argument("--cache", default="/tmp/blanchon1/ego/tmp/scal/hub/trees")
    f = sub.add_parser("sfm")
    f.add_argument("dir")
    f.add_argument("--model", default="OPENCV")
    f.add_argument("--refine-pp", action="store_true")
    f.add_argument("--threads", type=int, default=8)
    f.add_argument("--tag")
    f.add_argument("--hfovs", type=float, nargs="*")
    f.add_argument("--fix", nargs="*", help="COLMAP param index=value held (extra params only)")
    f.add_argument("--only", nargs="*", default=[])
    f.add_argument("--work", default="/tmp/blanchon1/ego/tmp/scal/work")
    e = sub.add_parser("eval")
    e.add_argument("json")
    e.add_argument("--meta-dir", help="clips with the pose (when the JSON sits in an undistorted copy)")
    args = ap.parse_args()
    {"sample": sample, "sfm": run_sfm, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
