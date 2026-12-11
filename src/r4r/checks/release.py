"""Release checks of a published r4r root: the bug classes the 2026-12-05 audit found shipped
(`/tmp/blanchon1/audit/2026-12-05/SUMMARY.md`, "Cross-cutting patterns"), as automatic rules
on what a consumer reads: `meta/info.json`, `meta/robot.json` and its URDF, `meta/episodes`, and
the data parquet of a spread sample of files (interior frames only: never an episode's first or
last frame).

| check | class | rule (fails the root) |
|---|---|---|
| `qa_coverage` | wrist / sim cameras never QA'd | a posed camera whose episodes are mostly never judged (verdict `unchecked` or null, no `error_px` / `qa_px`); a simulation root with a camera whose numeric QA is not ≈ 0 px |
| `over_bar_valid` | QA too lenient | episodes `r4r/valid` not false whose own `error_px` / `qa_px` is over the 20 px bar |
| `mount_drift` | QA blind (molmobot OmniCam) | a camera rigid on a link whose `link_from_camera` is far from the root's (group's) median while the episode stays valid |
| `failed_valid` | invalid published as valid | an episode with `r4r/error` or a failed route, or every r4r pose NaN, not `r4r/valid` false |
| `intrinsics` | K not rescaled | principal point off the image centre; a focal far from the camera's root median; (a pinhole wider than 140 deg warns); a resized video whose priors give pixel values without their `resolution` |
| `frozen_signal` | frozen source signal | a pose constant over a valid episode (`meta/episodes` stats min = max) while another pose of the episode moves |
| `pose_jump` | tracker jumps | (warns only) a pose stepping faster than 5 m/s between two interior frames in a valid episode |
| `gripper_stroke` | gripper map over the stroke | per-episode opening q99 over the jaw stroke (source description limits, else the preset's data-sheet stroke) |
| `gripper_view` | inverted / misscaled map | a parallel gripper with a calibrated wrist view never checked against its jaws (`r4r.checks.gripper_view`), or `mismatch` on > 10 % |
| `gripper_railed` | commanded 0/1 or railed encoder | episodes that use the gripper but sit on its two rails |

Thresholds are module constants (validated on the audit's bad roots and on good roots:
`/tmp/blanchon1/fixes/qa-checks.md`). Each check gives `ok`, `warn` or `fail` with counts and
example episodes; the root passes when no check fails.

    python -m r4r.checks.release ROOT [--subpath P] [--revision R] [--priors FILE] [--files 8]
    python -m r4r.checks.release finerobotics/xvla-soft-fold --subpath datasets/xvla-soft-fold

`ROOT`: a local root, or a Hub dataset (`org/name` with `--subpath`, `hf://datasets/...`), read
by range requests (`r4r.replay`: numpy and pyarrow only, no r4r install needed: the module runs
from a copy next to `replay.py`).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa

try:  # an r4r checkout, else a copy of replay.py next to this file (an HF job)
    from r4r import replay as rp
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import replay as rp  # type: ignore[no-redef]

BAR_PX = 20.0  # the bar: median <= 20 px at 512 wide
SIM_PX = 2.0  # a simulation root's numeric QA median (px at 512): "sim = ~0 px"
COVERAGE = 0.5  # a posed camera judged on fewer than this share of its episodes: never QA'd
OVER_BAR_SHARE = 0.05  # valid episodes over the bar: at most this share ...
OVER_BAR_MIN = 5  # ... or this many
MOUNT_MM = 50.0  # link_from_camera this far from the median (audit: > 50 mm <-> > 20 px)
MOUNT_DEG = 15.0  # per-station held mounts differ by ~6 deg (roco wrists): not a misplaced frame
MOUNT_SHARE = 0.01
CENTRE = (0.35, 0.65)  # principal point / image size
STEREO_ASPECT = 2.4  # width / height from which a video is two side-by-side eyes
FOCAL_RATIO = 1.25  # fx / median(fx) outside [1/r, r]: a K at another resolution
FOCAL_SHARE = 0.001  # episodes with an off focal: at most this share (and fewer than 3)
MIN_HFOV = 25.0  # pinhole lower bound for multi-device ego roots (catches unrescaled placeholder K)
MAX_HFOV = 140.0  # pinhole
FROZEN_M, FROZEN_Q = 2e-4, 2e-5  # translation range (m), quaternion component range
SIM_FROZEN_M, SIM_FROZEN_Q = 1e-6, 1e-6  # sim: bit-exact frozen vs parked active joint (10-30 um jitter)
MIN_FROZEN = 60  # frames an episode needs for the frozen rule
MOVING_M = 0.05  # "the other pose moves": translation range over the episode (m)
BY_DESIGN = 0.1  # a pose frozen in more than this share of episodes is so by design (an idle arm of a one-arm task)
FROZEN_SHARE = 0.005
JUMP_MPS = 5.0
JUMP_SHARE = 0.01
MIN_INTERIOR = 10  # interior frames an episode needs for the per-frame rules
STROKE_TOL = 1.05  # opening over stroke x this + 1 mm
STROKE_SHARE = 0.01
RAIL_M = 1e-3
RAILED_FRAMES = 0.97  # an episode on its rails this share of its interior frames
RAILED_SHARE = 0.5  # of the episodes that use the gripper

VIEW_MISMATCH = 0.1  # wrist-view gripper mismatches allowed
FAILED_SHARE = 0.01  # failed episodes a root without r4r/valid may publish

POSE_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]


@dataclass
class Result:
    check: str
    status: str  # ok | warn | fail | skip
    message: str
    count: int = 0
    total: int = 0
    examples: list = field(default_factory=list)
    detail: dict = field(default_factory=dict)


# -- reading ------------------------------------------------------------------------------------


def _read(files, path: str, columns: list[str] | None = None) -> pa.Table:
    parquet = rp._Parquet(files, path)
    names = parquet.names if columns is None else [c for c in columns if c in parquet.names]
    return parquet.read(list(range(parquet.meta.num_row_groups)), names)


def episodes_table(files, wanted) -> pa.Table:
    """`meta/episodes`, the columns `wanted(name)` keeps (all files)."""

    parts = []
    for path in files.list("meta/episodes", ".parquet"):
        names = rp._Parquet(files, path).names
        parts.append(_read(files, path, [n for n in names if wanted(n)]))
    return pa.concat_tables(parts, promote_options="default") if parts else pa.table({})


def _episode_columns(name: str) -> bool:
    if name in ("episode_index", "length", "data/chunk_index", "data/file_index", "source/is_simulation"):
        return True
    if name in ("r4r/valid", "r4r/route", "r4r/error", "r4r/group", "r4r/base/tracked_fraction"):
        return True
    if re.match(r"r4r/camera/[^/]+/(source|verdict|error_px|qa_px|link|link_from_camera)$", name):
        return True
    if re.match(r"stats/observation\.camera\.[^/]+\.intrinsics/(min|max)$", name):
        return True
    if re.match(r"stats/observation\.ee\.[^/.]+\.gripper/(q99|count)$", name):
        return True
    return bool(re.match(r"stats/observation\.[^/]+\.pose/(min|max|count)$", name))


def _column(table: pa.Table, name: str) -> list:
    return table[name].to_pylist() if name in table.column_names else [None] * table.num_rows


def _floats(table: pa.Table, name: str) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in _column(table, name)])


def pose_features(info: dict) -> list[str]:
    return [k for k, f in info["features"].items()
            if f.get("dtype", "").startswith("float") and list(f.get("shape") or []) == [7]
            and (f.get("names") == POSE_NAMES or k.endswith(".pose"))]  # fmt: skip


def cameras(info: dict) -> dict[str, tuple[int, int, str]]:
    """Camera name -> (width, height, lens) of the video its intrinsics are in."""

    out = {}
    for key, feature in info["features"].items():
        found = re.match(r"observation\.camera\.(.+)\.intrinsics$", key)
        if not found:
            continue
        video = info["features"].get((feature.get("info") or {}).get("camera") or "") or info["features"].get(
            f"observation.images.{found.group(1)}"
        )
        if not video:
            continue
        vinfo = video.get("info") or {}
        width = int(vinfo.get("video.width") or video["shape"][1])
        height = int(vinfo.get("video.height") or video["shape"][0])
        out[found.group(1)] = (width, height, vinfo.get("camera.lens") or "pinhole")
    return out


# -- meta/episodes rules -------------------------------------------------------------------------


def _posed(table: pa.Table, cam: str) -> np.ndarray:
    source = _column(table, f"r4r/camera/{cam}/source")
    verdict = _column(table, f"r4r/camera/{cam}/verdict")
    return np.array([s not in (None, "not calibrated", "ignored") and v != "nan" for s, v in zip(source, verdict)])


def _numeric(table: pa.Table, cam: str) -> np.ndarray:
    """Per episode the camera's numeric QA (px at 512), NaN when none.

    Prefers authoritative mask QA (`qa_px`) when finite over noisy CPU Canny `error_px`."""

    qa = _floats(table, f"r4r/camera/{cam}/qa_px")
    err = _floats(table, f"r4r/camera/{cam}/error_px")
    return np.where(np.isfinite(qa), qa, err)


def qa_cameras(table: pa.Table) -> list[str]:
    return sorted({m.group(1) for n in table.column_names if (m := re.match(r"r4r/camera/([^/]+)/source$", n))})


def check_coverage(table: pa.Table, simulated: bool) -> Result:
    names = qa_cameras(table)
    if not names:
        return Result("qa_coverage", "warn", "no r4r/camera/*/source columns: no per-camera QA in this root")
    unjudged, sim_off, detail = [], [], {}
    for cam in names:
        posed = _posed(table, cam)
        if not posed.any():
            continue
        verdict = np.array(_column(table, f"r4r/camera/{cam}/verdict"), dtype=object)
        numeric = _numeric(table, cam)
        judged = (np.isin(verdict, ["ok", "flagged"]) | np.isfinite(numeric))[posed]
        share = float(judged.mean())
        median = float(np.nanmedian(numeric[posed])) if np.isfinite(numeric[posed]).any() else None
        detail[cam] = {"posed": int(posed.sum()), "judged_share": round(share, 4), "median_px": median}
        if share < COVERAGE:
            unjudged.append(cam)
        elif simulated and (median is None or median > SIM_PX):
            sim_off.append(cam)
    bad = unjudged + sim_off
    parts = []
    if unjudged:
        parts.append(f"never QA'd (judged on < {COVERAGE:.0%} of posed episodes): {', '.join(unjudged)}")
    if sim_off:
        parts.append(f"simulation cameras over {SIM_PX} px median: {', '.join(sim_off)}")
    return Result("qa_coverage", "fail" if bad else "ok", "; ".join(parts) or "every posed camera is QA'd",
                  len(bad), len(detail), bad, detail)  # fmt: skip


def _valid(table: pa.Table) -> np.ndarray:
    """Published as usable: `r4r/valid` true or null (not judged)."""

    return np.array([v is not False for v in _column(table, "r4r/valid")])


def check_over_bar(table: pa.Table) -> Result:
    names = qa_cameras(table)
    if not names:
        return Result("over_bar_valid", "skip", "no per-camera QA columns")
    worst = np.full(table.num_rows, np.nan)
    valid = _valid(table)
    per_camera = {}
    for cam in names:
        numeric = np.where(_posed(table, cam), _numeric(table, cam), np.nan)
        worst = np.fmax(worst, numeric)
        has = valid & np.isfinite(numeric)
        if has.any():
            per_camera[cam] = {"measured": int(has.sum()), "over": int((numeric[has] > BAR_PX).sum()),
                               "median_px": round(float(np.median(numeric[has])), 1)}  # fmt: skip
    measured = valid & np.isfinite(worst)
    bad = measured & (worst > BAR_PX)
    n, total = int(bad.sum()), int(measured.sum())
    fail = n > max(OVER_BAR_MIN, OVER_BAR_SHARE * total)
    index = np.asarray(_column(table, "episode_index"))
    order = np.argsort(-np.nan_to_num(worst))[: min(n, 10)]
    return Result("over_bar_valid", "fail" if fail else ("warn" if n else "ok"),
                  f"{n} of {total} measured valid episodes over {BAR_PX:.0f} px",
                  n, total, [int(index[i]) for i in order if bad[i]],
                  {"share": round(n / total, 4) if total else None, "cameras": per_camera})  # fmt: skip


def _quat_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = np.abs((a * b).sum(-1)) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(2 * np.arccos(np.clip(dot, -1, 1)))


def _declared_mounts(priors: dict | None, cam: str, link: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Declared calibrated (position, quat_xyzw) mounts for (cam, link) across priors base + stations."""

    if not priors:
        return []
    base_cam = (priors.get("cameras") or {}).get(cam) or {}
    base_link = base_cam.get("link") or ""
    blocks = []
    if base_cam.get("position") is not None and base_cam.get("orientation") is not None and base_link in ("", link):
        blocks.append(base_cam)
    for st in (priors.get("stations") or {}).values():
        scam = (st.get("cameras") or {}).get(cam) or {}
        slink = scam.get("link") or base_link
        if scam.get("position") is not None and scam.get("orientation") is not None and slink in ("", link):
            blocks.append(scam)
    out = []
    for b in blocks:
        pos = np.asarray(b["position"], float)
        w, x, y, z = (float(v) for v in b["orientation"])  # priors store wxyz; link_from_camera is xyzw
        q = np.array([x, y, z, w], float)
        n = float(np.linalg.norm(q))
        if np.isfinite(pos).all() and n > 0:
            out.append((pos, q / n))
    return out


def check_mount_drift(table: pa.Table, *, robot: dict | None = None, info: dict | None = None,
                      priors: dict | None = None) -> Result:  # fmt: skip
    if robot is not None and not robot:
        return Result("mount_drift", "skip", "no robot.json (ego headset)")
    names = [c for c in qa_cameras(table) if f"r4r/camera/{c}/link_from_camera" in table.column_names]
    groups = np.array([g or "" for g in _column(table, "r4r/group")], dtype=object)
    valid = _valid(table)
    index = np.asarray(_column(table, "episode_index"))
    bad_any = np.zeros(table.num_rows, bool)
    detail = {}
    features = (info or {}).get("features") or {}
    for cam in names:
        links = np.array([x or "" for x in _column(table, f"r4r/camera/{cam}/link")], dtype=object)
        sources = np.array([x or "" for x in _column(table, f"r4r/camera/{cam}/source")], dtype=object)
        vinfo = (features.get(f"observation.images.{cam}") or {}).get("info") or {}
        values = np.array([v if v is not None and len(v) == 7 else [np.nan] * 7
                           for v in _column(table, f"r4r/camera/{cam}/link_from_camera")], float)  # fmt: skip
        for group in np.unique(groups):
            for link in np.unique(links):
                take = (groups == group) & (links == link) & np.isfinite(values).all(1)
                if link in ("", "world") or take.sum() < 20:
                    continue
                # Wearable UMI VR headset (floating human head with per-episode recorded extrinsics)
                if (link == "head" and vinfo.get("camera.role") == "head" and vinfo.get("camera.view") == "ego"
                        and float(np.mean(sources[take] == "recorded")) > 0.5):
                    continue
                pose = values[take]
                centre = np.median(pose[:, :3], axis=0)
                q = pose[:, 3:]
                q_norm = np.linalg.norm(q, axis=1, keepdims=True)
                q = np.where(q_norm > 0, q / np.where(q_norm > 0, q_norm, 1.0), 0.0)
                ref = np.linalg.eigh(q.T @ q)[1][:, -1]
                q = q * np.where((q @ ref) < 0, -1.0, 1.0)[:, None]
                mean_q = np.median(q, axis=0)
                refs = [(centre, mean_q), *_declared_mounts(priors, cam, link)]
                far = np.ones(len(pose), bool)
                for r_pos, r_q in refs:
                    far &= (np.linalg.norm(pose[:, :3] - r_pos, axis=1) * 1e3 > MOUNT_MM) | (
                        _quat_angle(q, r_q[None]) > MOUNT_DEG
                    )
                where = np.flatnonzero(take)[far]
                bad_any[where] = True
                key = f"{cam}@{link}" + (f"[{group}]" if group else "")
                detail[key] = {"episodes": int(take.sum()), "far": int(far.sum())}
    bad = bad_any & valid
    n, total = int(bad.sum()), int(valid.sum())
    if not detail:
        return Result("mount_drift", "skip", "no camera rigid on a link")
    fail = n > max(OVER_BAR_MIN, MOUNT_SHARE * total)
    return Result("mount_drift", "fail" if fail else ("warn" if n else "ok"),
                  f"{n} of {total} valid episodes with a camera mount over {MOUNT_MM:.0f} mm / {MOUNT_DEG:.0f} deg from its median",
                  n, total, [int(i) for i in index[bad][:10]], detail)  # fmt: skip


def check_failed_valid(table: pa.Table, all_nan: set[int]) -> Result:
    """With `r4r/valid`: failed episodes (r4r/error, a failed route, every r4r pose NaN) must
    not read valid. Without it (ego roots): failed episodes over `FAILED_SHARE` of the root
    (the no-blank-cameras rule; captaincook4d's HoloLens root)."""

    error = _column(table, "r4r/error")
    route = _column(table, "r4r/route")
    index = np.asarray(_column(table, "episode_index"))
    failed = np.array([e is not None or r in ("failed", "not_produced") for e, r in zip(error, route)])
    failed |= np.isin(index, sorted(all_nan))
    if "r4r/valid" in table.column_names:
        bad = failed & _valid(table)
        n = int(bad.sum())
        return Result("failed_valid", "fail" if n else "ok",
                      f"{n} episodes failed (r4r/error, failed route, or every r4r pose NaN) but not r4r/valid false",
                      n, table.num_rows, [int(i) for i in index[bad][:10]])  # fmt: skip
    n = int(failed.sum())
    fail = n > FAILED_SHARE * table.num_rows
    return Result("failed_valid", "fail" if fail else ("warn" if n else "ok"),
                  f"{n} of {table.num_rows} episodes failed (no r4r/valid column; at most {FAILED_SHARE:.0%})",
                  n, table.num_rows, [int(i) for i in index[failed][:10]])  # fmt: skip

def _declared_principals(priors: dict | None, cam: str, width: int, height: int) -> list[tuple[float, float]]:
    """Declared calibrated principal points (cx, cy) in video pixels for `cam` across priors base + stations."""

    if not priors:
        return []
    base = (priors.get("cameras") or {}).get(cam) or {}
    blocks = [base] if base.get("principal") is not None else []
    for st in (priors.get("stations") or {}).values():
        scam = (st.get("cameras") or {}).get(cam) or {}
        if scam.get("principal") is not None:
            blocks.append(scam)
    out: list[tuple[float, float]] = []
    for block in blocks:
        p = block.get("principal")
        if p is None or len(p) != 2:
            continue
        cx, cy = float(p[0]), float(p[1])
        res = block.get("resolution") or block.get("size") or base.get("resolution") or base.get("size")
        if res and len(res) == 2 and float(res[0]) > 0 and float(res[1]) > 0:
            sx, sy = width / float(res[0]), height / float(res[1])
            cx = (cx + 0.5) * sx - 0.5
            cy = (cy + 0.5) * sy - 0.5
        if math.isfinite(cx) and math.isfinite(cy):
            out.append((cx, cy))
    return out


def check_intrinsics(table: pa.Table, info: dict, priors: dict | None, *, simulated: bool = False) -> Result:
    cams = cameras(info)
    index = np.asarray(_column(table, "episode_index"))
    problems: dict[str, list[int]] = {}
    detail: dict[str, dict] = {}
    multi_device_cams: set[str] = set()
    lint = []
    for cam, (width, height, lens) in cams.items():
        lo, hi = (f"stats/observation.camera.{cam}.intrinsics/{s}" for s in ("min", "max"))
        if lo not in table.column_names:
            continue
        k_lo = np.array([v if v is not None else [np.nan] * 4 for v in table[lo].to_pylist()], float)
        k_hi = np.array([v if v is not None else [np.nan] * 4 for v in table[hi].to_pylist()], float)
        k = (k_lo + k_hi) / 2
        ok = np.isfinite(k).all(1) & (k[:, 0] > 0)
        if not ok.any():
            continue
        fx, fy, cx, cy = (k[:, i] for i in range(4))
        intr_feat = info["features"].get(f"observation.camera.{cam}.intrinsics") or {}
        vid_key = (intr_feat.get("info") or {}).get("camera") or f"observation.images.{cam}"
        vinfo = (info["features"].get(vid_key) or info["features"].get(f"observation.images.{cam}") or {}).get("info") or {}
        stereo = width / height >= STEREO_ASPECT or vinfo.get("camera.stereo") == "sbs"
        half = width / 2 if stereo else width
        u = (cx % half) / half if stereo else cx / width
        v = cy / height
        off_centre = ok & ((u < CENTRE[0]) | (u > CENTRE[1]) | (v < CENTRE[0]) | (v > CENTRE[1]))
        for dcx, dcy in _declared_principals(priors, cam, width, height):
            off_centre &= (np.abs(cx - dcx) > 2.0) | (np.abs(cy - dcy) > 2.0)
        median = np.median(fx[ok])
        ratio = fx / median
        cal = vinfo.get("camera.calibration") or {}
        multi_device = bool(cal.get("params_per_episode"))
        if multi_device:
            multi_device_cams.add(cam)
        off_focal = np.zeros_like(ok) if multi_device else (ok & ((ratio > FOCAL_RATIO) | (ratio < 1 / FOCAL_RATIO)))
        hfov = np.degrees(2 * np.arctan(half / (2 * np.where(ok, fx, np.nan))))
        bad_hfov = ok & ((hfov > MAX_HFOV) | (multi_device & (hfov < MIN_HFOV))) if lens == "pinhole" else np.zeros_like(ok)
        varies = ok & (np.abs(k_hi - k_lo).max(1) > 0.5)
        for name, mask in (("principal", off_centre), ("focal", off_focal), ("hfov", bad_hfov), ("varies", varies)):
            if mask.any():
                problems[f"{cam}:{name}"] = [int(i) for i in index[mask]]
        detail[cam] = {"size": [width, height], "fx_median": round(float(median), 2),
                       "hfov_median": round(float(np.nanmedian(hfov[ok])), 1),
                       "u_median": round(float(np.median(u[ok])), 3), "v_median": round(float(np.median(v[ok])), 3)}  # fmt: skip
    for cam, (width, height, _) in cams.items():  # priors pixels on a resized video
        video = info["features"].get(f"observation.images.{cam}") or {}
        source = (video.get("info") or {}).get("video.source_resolution")
        block = ((priors or {}).get("cameras") or {}).get(cam) or {}
        if not source or list(source) == [width, height] or not block:
            continue
        pixels = [k for k in ("focal", "principal", "crop") if block.get(k) is not None]
        if pixels and not block.get("resolution") and not block.get("size"):
            lint.append(f"{cam}: video resized from {source[0]}x{source[1]} to {width}x{height}, priors "
                        f"{'/'.join(pixels)} without a `resolution`")  # fmt: skip
    total = int(table.num_rows)
    fails = []
    for key, eps in problems.items():
        cam_name, kind = key.split(":", 1)
        many = len(eps) >= 3 or len(eps) > FOCAL_SHARE * total
        # a wide pinhole alone is no error in sim (molmobot's simulated GoPro: 156 deg); on multi-device
        # ego roots (params_per_episode), out-of-range pinhole HFOV (> 140 deg / < 25 deg) fails (openaoe HONOR)
        if kind == "principal" or (kind == "focal" and many) or (
            kind == "hfov" and cam_name in multi_device_cams and not simulated and many
        ):
            fails.append(key)
    message = "; ".join([f"{k}: {len(v)} episodes" for k, v in problems.items()] + lint) or "K plausible"
    # the priors lint warns: a focal already given at the video's size reads the same (dexbench)
    status = "fail" if fails else ("warn" if problems or lint else "ok")
    examples = sorted({e for k in fails for e in problems[k][:5]})
    return Result("intrinsics", status, message, sum(len(problems[k]) for k in fails) + len(lint), total, examples,
                  {"cameras": detail, "problems": {k: v[:20] for k, v in problems.items()}, "priors": lint})  # fmt: skip


# -- data rules --------------------------------------------------------------------------------


def _urdf_limits(text: str) -> dict[str, tuple[float, float]]:
    out = {}
    for j in ET.fromstring(text).iter("joint"):
        limit = j.find("limit")
        if limit is not None and j.get("type") in ("revolute", "prismatic"):
            out[j.get("name", "")] = (float(limit.get("lower", 0)), float(limit.get("upper", 0)))
    return out


# Jaw strokes (m, pad gap fully open) by effector preset, when the source description's limits
# are not at hand: Franka Hand 80 mm and Robotiq 2F-85 85 mm (manufacturer data sheets), the
# OmniPicker 0-0.129 m (`r4r.effectors`)
STROKES = {"franka_hand": 0.080, "robotiq_2f85": 0.085, "omnipicker": 0.129, "omnipicker_g2": 0.129}


def strokes(files, robot: dict, checkout: Path | None = None, priors: dict | None = None) -> dict[str, float]:
    """Per parallel effector, its largest opening with the finger joints at their limits in the
    source description (`priors/descriptions/<embodiment>/<source_description>` of the
    checkout: the published URDF's limits are opened to +-1000), else its preset's `STROKES`
    (overridden by an explicit `priors.ee.<arm>.stroke_m` when a variant's stroke differs)."""

    out = {}
    for desc in [robot, *[rp.description(robot, g) for g in robot.get("groups") or {}]]:
        for name, eff in (desc.get("effectors") or {}).items():
            if eff.get("preset") in STROKES:
                out[name] = STROKES[eff["preset"]]
        try:
            text = files.text(f"meta/{desc['urdf']}")
        except Exception:  # noqa: BLE001  # a root without its URDF: no stroke
            continue
        source = (checkout / "priors" / "descriptions" / str(desc.get("embodiment") or robot.get("embodiment"))
                  / str(desc.get("source_description") or "")) if checkout else None  # fmt: skip
        limits = _urdf_limits(source.read_text()) if source and source.is_file() and source.suffix == ".urdf" else {}
        limits = {k: v for k, v in limits.items() if max(abs(v[0]), abs(v[1])) < 100}
        if not limits:
            continue
        urdf = rp.parse_urdf(text)
        parent = {j.child: j for j in urdf}
        for name, eff in (desc.get("effectors") or {}).items():
            if eff.get("type") != "parallel" or len(eff.get("pads") or []) != 2:
                continue
            def up(link: str) -> list[str]:  # the link and its ancestors
                out = [link]
                while out[-1] in parent:
                    out.append(parent[out[-1]].parent)
                return out

            a, b = (up(p["link"]) for p in eff["pads"])
            common = next((x for x in a if x in set(b)), None)  # the pads' lowest common ancestor
            chain = []
            for path in (a, b):
                for link in path[: path.index(common)] if common in path else []:
                    j = parent[link]
                    if j.kind in ("revolute", "prismatic") and j.mimic is None and j.name in limits:
                        chain.append(j.name)
            chain = list(dict.fromkeys(chain))
            if not chain or len(chain) > 6:
                continue
            best = 0.0
            for combo in itertools.product(*[limits[c] for c in chain]):
                q = dict(zip(chain, (np.array([v]) for v in combo)))
                for j in urdf:  # mimic joints follow their source
                    if j.mimic and j.mimic[0] in q:
                        q[j.name] = q[j.mimic[0]] * j.mimic[1] + j.mimic[2]
                poses = rp.link_poses(urdf, q, {j.child: np.eye(4)[None] for j in urdf if j.kind == "floating"}, {}, 1)
                if all(p["link"] in poses for p in eff["pads"]) and eff["link"] in poses:
                    best = max(best, float(rp._opening(eff, poses, eff["link"])[0]))
            if 0 < best < 0.5:  # metres; anything wider is not a gripper's stroke
                out[name] = best
    for name, eff in ((priors or {}).get("ee") or {}).items():
        if eff.get("stroke_m") is not None:
            out[name] = float(eff["stroke_m"])
    return out


def _stat(table: pa.Table, feature: str, stat: str, width: int) -> np.ndarray | None:
    name = f"stats/{feature}/{stat}"
    if name not in table.column_names:
        return None
    rows = []
    for v in table[name].to_pylist():
        v = [v] if isinstance(v, (int, float)) else v
        rows.append([np.nan] * width if v is None or len(v) < width else [np.nan if x is None else x for x in v[:width]])
    return np.array(rows, float)


def pose_spans(table: pa.Table, info: dict) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per pose feature with per-episode stats: (translation range m, quaternion component
    range, finite rows) per episode, from `meta/episodes` `stats/<feature>/min|max|count`
    (min == max over the whole episode: constant over its interior too)."""

    out = {}
    for c in pose_features(info):
        lo, hi, count = _stat(table, c, "min", 7), _stat(table, c, "max", 7), _stat(table, c, "count", 1)
        if lo is None or hi is None:
            continue
        span = hi - lo
        out[c] = (span[:, :3].max(1), span[:, 3:].max(1), count[:, 0] if count is not None else np.full(len(span), np.nan))
    return out


def check_frozen(table: pa.Table, spans: dict, *, simulated: bool = False) -> Result:
    """A pose constant over the whole episode while another pose of the episode moves (> 5 cm),
    in an episode published valid; a pose constant in most episodes (evaluated per `r4r/group`
    when present) is so by design (a static camera, a fixed base, a locked-waist or single-arm
    subset). On ego / single-pose roots (where `ee.*.pose` are absent or all NaN so no other
    pose moves), a strictly constant `observation.base.pose` over >= MIN_FROZEN frames with
    `r4r/base/tracked_fraction > 0` (or finite base pose when moving in most episodes) is also
    flagged as frozen SLAM."""

    length = _floats(table, "length")
    valid = _valid(table) & (np.isnan(length) | (length >= MIN_FROZEN))  # a few frames stand still anyway
    index = np.asarray(_column(table, "episode_index"))
    groups = np.array([g or "" for g in _column(table, "r4r/group")], dtype=object)
    unique_groups = np.unique(groups)
    frozen_any = np.zeros(table.num_rows, bool)
    moving_any = np.zeros(table.num_rows, bool)
    detail = {}
    fm, fq = (SIM_FROZEN_M, SIM_FROZEN_Q) if simulated else (FROZEN_M, FROZEN_Q)
    for c, (trans, quat, cnt) in spans.items():
        finite = np.isfinite(trans) & np.isfinite(quat)
        enough = np.isnan(cnt) | (cnt >= MIN_FROZEN)  # sparse detections (e.g. 1 frame) trivially have min == max
        frozen = finite & enough & (trans < fm) & (quat < fq)
        share = float(frozen.sum() / max(finite.sum(), 1))
        detail[c] = {"frozen": int(frozen.sum()), "share": round(share, 4)}
        moving_any |= finite & (trans > MOVING_M)
    for group in unique_groups:
        gmask = groups == group
        fixed_sim_base = False
        if simulated and "observation.base.pose" in spans:
            b_tr, b_qr, b_cnt = spans["observation.base.pose"]
            b_fin = gmask & np.isfinite(b_tr) & np.isfinite(b_qr)
            b_en = np.isnan(b_cnt) | (b_cnt >= MIN_FROZEN)
            fixed_sim_base = float((b_fin & b_en & (b_tr < fm) & (b_qr < fq)).sum() / max(b_fin.sum(), 1)) > BY_DESIGN
        for c, (trans, quat, cnt) in spans.items():
            finite = gmask & np.isfinite(trans) & np.isfinite(quat)
            enough = np.isnan(cnt) | (cnt >= MIN_FROZEN)
            frozen = finite & enough & (trans < fm) & (quat < fq)
            share = float(frozen.sum() / max(finite.sum(), 1))
            if len(unique_groups) > 1:
                detail[c].setdefault("by_group", {})[group or "_default"] = {
                    "frozen": int(frozen.sum()),
                    "share": round(share, 4),
                }
            # In simulation with a fixed base (e.g. DexEngine), a stationary virtual camera is not frozen SLAM
            if share <= BY_DESIGN and not (fixed_sim_base and c.startswith("observation.camera.")):
                frozen_any |= frozen
    base_frozen = np.zeros(table.num_rows, bool)
    if "observation.base.pose" in spans:
        b_trans, b_quat, b_cnt = spans["observation.base.pose"]
        b_finite = np.isfinite(b_trans) & np.isfinite(b_quat)
        b_const = b_finite & (b_trans < fm) & (b_quat < fq)
        enough = np.isnan(b_cnt) | (b_cnt >= MIN_FROZEN)
        if "r4r/base/tracked_fraction" in table.column_names:
            tracked = _floats(table, "r4r/base/tracked_fraction") > 0
            base_frozen = b_const & tracked & enough
        else:
            other_moving = np.zeros(table.num_rows, bool)
            for c, (trans, quat, _) in spans.items():
                if c != "observation.base.pose" and not c.startswith("observation.camera."):
                    other_moving |= np.isfinite(trans) & np.isfinite(quat)
            for group in unique_groups:
                gmask = groups == group
                b_share = float((b_const & gmask).sum() / max((b_finite & gmask).sum(), 1))
                if b_share <= BY_DESIGN:
                    base_frozen |= b_const & gmask & ~other_moving & enough
        if base_frozen.any():
            detail["observation.base.pose"]["single_pose_frozen"] = int((base_frozen & valid).sum())
    bad = ((frozen_any & moving_any) | base_frozen) & valid
    n, total = int(bad.sum()), int(valid.sum())
    if not spans:
        return Result("frozen_signal", "skip", "no per-episode pose stats")
    fail = n >= 2 and n > FROZEN_SHARE * total
    return Result("frozen_signal", "fail" if fail else ("warn" if n else "ok"),
                  f"{n} of {total} valid episodes with a frozen pose (constant over the episode)",
                  n, total, [int(i) for i in index[bad][:10]], detail)  # fmt: skip


def all_nan_episodes(table: pa.Table, spans: dict) -> set[int]:
    """Episodes where every r4r pose (end effectors, cameras) is NaN in every frame."""

    counts = [cnt for c, (_, _, cnt) in spans.items() if c.startswith(("observation.ee.", "observation.camera."))]
    if not counts or any(np.isnan(cnt).all() for cnt in counts):
        return set()
    none = np.all([np.nan_to_num(cnt, nan=1) == 0 for cnt in counts], axis=0)
    return {int(i) for i in np.asarray(_column(table, "episode_index"))[none]}


def check_stroke(table: pa.Table, info: dict, strokes_m: dict[str, float]) -> Result:
    """Per parallel gripper, episodes whose opening q99 is over its URDF stroke."""

    valid = _valid(table)
    index = np.asarray(_column(table, "episode_index"))
    bad_names, detail, examples = [], {}, []
    for k in info["features"]:
        found = re.match(r"observation\.ee\.([^.]+)\.gripper$", k)
        q99 = _stat(table, k, "q99", 1) if found else None
        stroke = strokes_m.get(found.group(1)) if found else None
        if q99 is None or not stroke:
            continue
        q = q99[:, 0]
        has = np.isfinite(q) & valid
        over = has & (q > stroke * STROKE_TOL + 1e-3)
        detail[k] = {"stroke_m": round(stroke, 4), "episodes": int(has.sum()), "over": int(over.sum()),
                     "q99_max": round(float(np.nanmax(q)), 4) if has.any() else None}  # fmt: skip
        if over.sum() >= 2 and over.sum() > STROKE_SHARE * has.sum():
            bad_names.append(k)
            examples += [int(i) for i in index[over][:5]]
    if not detail:
        return Result("gripper_stroke", "skip", "no parallel gripper with a URDF stroke and per-episode stats")
    return Result("gripper_stroke", "fail" if bad_names else "ok",
                  f"opening q99 over the URDF stroke: {', '.join(bad_names) or 'none'}",
                  len(bad_names), len(detail), examples, detail)  # fmt: skip



def check_gripper_view(info: dict, robot: dict, table: pa.Table) -> Result:
    """A parallel gripper with a calibrated wrist view is checked against the jaws it shows
    (`r4r.checks.gripper_view`: `meta/info.json` `r4r.gripper_view` for a sample, or
    `r4r/ee/<arm>/gripper_view` per episode): the only rule that sees an inverted or
    misscaled map (agibot g2-cohort-03, axis Panda); missing fails, `mismatch` on more than
    `VIEW_MISMATCH` of the checked episode-arms fails."""

    effectors = {k: v for d in [robot, *[rp.description(robot, g) for g in robot.get("groups") or {}]]
                 for k, v in (d.get("effectors") or {}).items()} if robot else {}  # fmt: skip
    parallel = [k for k, v in effectors.items() if v.get("type") == "parallel"]
    wrist = [k for k, f in info["features"].items()
             if k.startswith("observation.images.") and (f.get("info") or {}).get("camera.role") == "wrist"
             and (f.get("info") or {}).get("camera.calibrated")]  # fmt: skip
    if not parallel or not wrist:
        return Result("gripper_view", "skip", "no parallel gripper with a calibrated wrist view")
    counts: dict[str, int] = {}
    sample = (info.get("r4r") or {}).get("gripper_view")
    if sample:
        counts = {v: int(sample.get(v) or 0) for v in ("ok", "mismatch", "unreadable")}
    for name in table.column_names:
        if re.match(r"r4r/ee/[^/]+/gripper_view$", name):
            for v in _column(table, name):
                if v:
                    counts[v] = counts.get(v, 0) + 1
    readable = counts.get("ok", 0) + counts.get("mismatch", 0)
    if not readable:
        return Result("gripper_view", "fail", f"grippers {', '.join(parallel)} never checked in their wrist views",
                      0, 0, [], {"wrist": wrist})  # fmt: skip
    share = counts.get("mismatch", 0) / readable
    if readable < 10:  # too few to judge (dexmimicgen transport: 1 of 2)
        return Result("gripper_view", "warn", f"only {readable} checked episode-arms", counts.get("mismatch", 0),
                      readable, [], counts)  # fmt: skip
    return Result("gripper_view", "fail" if share > VIEW_MISMATCH else "ok",
                  f"{counts.get('mismatch', 0)} of {readable} checked episode-arms mismatch their wrist view",
                  counts.get("mismatch", 0), readable, [], counts)  # fmt: skip


def _segments(episode: np.ndarray, frame: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """(episode, row indices of its interior frames in frame order) per episode in a table."""

    out = []
    order = np.lexsort((frame, episode))
    ep_sorted = episode[order]
    cuts = np.flatnonzero(np.diff(ep_sorted)) + 1
    for rows in np.split(order, cuts):
        if len(rows) >= MIN_INTERIOR + 2:
            out.append((int(episode[rows[0]]), rows[1:-1]))
    return out


def _matrix(column: pa.ChunkedArray, width: int) -> np.ndarray:
    flat = column.combine_chunks().flatten() if pa.types.is_list(column.type) or pa.types.is_fixed_size_list(column.type) else None
    if flat is None:
        return np.asarray(column.to_numpy(zero_copy_only=False), float).reshape(-1, width)
    return np.asarray(flat.to_numpy(zero_copy_only=False), float).reshape(-1, width)


def scan_data(files, info: dict, paths: list[str], movers: list[str], grippers: list[str], fps: float) -> dict:
    """Per sampled episode, from its interior frames: which poses jump, and the gripper
    openings' summary (q99, min, max, median of the first 5 %, the values)."""

    out: dict[int, dict] = {}
    for path in paths:
        table = _read(files, path, ["episode_index", "frame_index", *movers, *grippers])
        if "episode_index" not in table.column_names:
            continue
        episode = np.asarray(table["episode_index"].to_numpy(), np.int64)
        frame = np.asarray(table["frame_index"].to_numpy(), np.int64) if "frame_index" in table.column_names else np.arange(len(episode))
        poses = {c: _matrix(table[c], 7) for c in movers if c in table.column_names}
        opens = {c: _matrix(table[c], 1)[:, 0] for c in grippers if c in table.column_names}
        for ep, rows in _segments(episode, frame):
            row: dict = {"jump": [], "grip": {}, "file": path}
            for c, values in poses.items():
                v = values[rows]
                fin = np.isfinite(v).all(1)
                if fin.mean() < 0.9:
                    continue
                v = v[fin]
                steps = np.linalg.norm(np.diff(v[:, :3], axis=0), axis=1)
                consecutive = np.diff(rows[fin]) == 1
                if (steps[consecutive] * fps > JUMP_MPS).any():
                    row["jump"].append(c)
            for c, values in opens.items():
                v = values[rows]
                v = v[np.isfinite(v)]
                if len(v) >= MIN_INTERIOR:
                    head = v[: max(1, len(v) // 20)]
                    row["grip"][c] = (float(np.quantile(v, 0.99)), float(v.min()), float(v.max()),
                                      float(np.median(head)), v)  # fmt: skip
            out[ep] = row
    return out


def data_sample(files, info: dict, count: int) -> list[str]:
    paths = files.list("data", ".parquet")
    if count and len(paths) > count:
        pick = np.unique(np.linspace(0, len(paths) - 1, count).round().astype(int))
        paths = [paths[i] for i in pick]
    return paths


def check_data(scan: dict, valid_of: dict[int, bool], strokes_m: dict[str, float]) -> list[Result]:
    sampled = [e for e in scan if valid_of.get(e, True)]
    total = len(sampled)
    out = []
    jumps = [e for e in sampled if scan[e]["jump"]]
    n = len(jumps)
    # warns only: no audited root confirms a jump threshold yet (ego hand tracks jump on identity swaps)
    out.append(Result("pose_jump", "warn" if n > max(2, JUMP_SHARE * total) else ("warn" if n else "ok"),
                      f"{n} of {total} sampled valid episodes with a pose step over {JUMP_MPS} m/s",
                      n, total, sorted(jumps)[:10],
                      {"by_feature": {c: sum(c in scan[e]["jump"] for e in jumps) for c in {c for e in jumps for c in scan[e]["jump"]}}}))  # fmt: skip
    # grippers (interior frames of the sample): railed / binary
    features = sorted({c for e in scan for c in scan[e]["grip"]})
    railed_bad, detail = [], {}
    for c in features:
        rows = [(e, scan[e]["grip"][c]) for e in sampled if c in scan[e]["grip"]]
        if not rows:
            continue
        stroke = strokes_m.get(c.split(".")[2])
        top = max(r[2] for _, r in rows)
        scale = min(stroke, top) if stroke else top
        if scale <= 0:
            continue
        used = [(e, r) for e, r in rows if r[2] - r[1] > 0.2 * scale]
        def _is_railed(r: tuple) -> bool:
            v = r[4]
            if not (r[1] < RAIL_M and r[2] > 0.5 * scale):
                return False
            if float(np.mean((v - r[1] < RAIL_M) | (r[2] - v < RAIL_M))) < RAILED_FRAMES:
                return False
            # Long continuous thin-object episodes (e.g. primebot batch3 cloth loading: ~830 frames,
            # 11-14 smooth ramp frames across 5..35 mm) traverse many distinct intermediate openings;
            # binary / commanded 0/1 or railed encoders jump between rails (< 6 distinct mid values).
            span = r[2] - r[1]
            mid = v[(v > r[1] + 0.1 * span) & (v < r[2] - 0.1 * span)]
            return len(np.unique(np.round(mid, 4))) < 6

        railed = [e for e, r in used if _is_railed(r)]
        railed_set = set(railed)
        by_file: dict[str, list[int]] = {}
        for e, _ in used:
            by_file.setdefault(str(scan[e].get("file") or ""), []).append(e)
        railed_files = sum(
            1 for eps_f in by_file.values() if sum(e in railed_set for e in eps_f) > RAILED_SHARE * len(eps_f)
        )
        start_open = float(np.mean([r[3] > 0.5 * scale for _, r in rows]))
        frames = np.concatenate([r[4] for _, r in rows])
        low, high = float(frames.min()), float(frames.max())
        at_closed = float(np.mean(frames - low < 2e-3))
        at_open = float(np.mean(high - frames < 2e-3))
        detail[c] = {"episodes": len(rows), "stroke_m": stroke, "max_m": round(top, 4), "used": len(used),
                     "railed": len(railed), "railed_files": railed_files, "used_files": len(by_file),
                     "start_open": round(start_open, 3),
                     "at_closed_rail": round(at_closed, 3), "at_open_rail": round(at_open, 3)}  # fmt: skip
        # With >= 2 sampled files, require >= 2 files predominantly railed so one dense pushing-task file
        # cannot outweigh 7 continuous files (interndata-a1:arx-lift-2 file-000 vs files 365..400).
        if len(used) >= 5 and len(railed) > RAILED_SHARE * len(used) and (len(by_file) < 2 or railed_files >= 2):
            railed_bad.append(c)
    have = bool(detail)
    out.append(Result("gripper_railed", "fail" if railed_bad else ("ok" if have else "skip"),
                      f"openings on the two rails in most episodes that use the gripper: {', '.join(railed_bad) or 'none'}",
                      len(railed_bad), len(detail), railed_bad, detail))  # fmt: skip
    return out


# -- the whole root ----------------------------------------------------------------------------


def priors_for(info: dict, checkout: Path) -> dict | None:
    source = (info.get("r4r") or {}).get("source")
    path = checkout / "priors" / f"{source}.json" if source else None
    return json.loads(path.read_text()) if path and path.exists() else None


def run(root: str, subpath: str | None = None, revision: str | None = None, priors: dict | None = None,
        files_count: int = 8, checkout: Path | None = None, waive: tuple[str, ...] = ()) -> dict:  # fmt: skip
    files = rp._source(root, subpath, revision, None)
    info = json.loads(files.text("meta/info.json"))
    robot = json.loads(files.text("meta/robot.json")) if files.exists("meta/robot.json") else {}
    table = episodes_table(files, _episode_columns)
    sim = _column(table, "source/is_simulation")
    simulated = bool(sim) and float(np.mean([bool(s) for s in sim])) > 0.5
    spans = pose_spans(table, info)
    strokes_m = strokes(files, robot, checkout, priors) if robot else {}
    results = [check_coverage(table, simulated), check_over_bar(table),
               check_mount_drift(table, robot=robot, info=info, priors=priors),
               check_failed_valid(table, all_nan_episodes(table, spans)),
               check_intrinsics(table, info, priors, simulated=simulated),
               check_frozen(table, spans, simulated=simulated), check_stroke(table, info, strokes_m),
               check_gripper_view(info, robot, table)]  # fmt: skip
    movers = [c for c in pose_features(info) if c != "observation.base.pose"]
    grippers = [k for k in info["features"] if re.match(r"observation\.ee\.[^.]+\.gripper$", k)]
    if (movers or grippers) and files_count >= 0:
        scan = scan_data(files, info, data_sample(files, info, files_count), movers, grippers,
                         float(info.get("fps") or 30))  # fmt: skip
        valid_of = dict(zip(_column(table, "episode_index"), (v is not False for v in _column(table, "r4r/valid"))))
        results += check_data(scan, valid_of, strokes_m)
    for r in results:  # waived rules (a known gap, e.g. no wrist QA yet) report, never fail
        if r.check in waive and r.status == "fail":
            r.status, r.message = "warn", f"(waived) {r.message}"
    failed = [r.check for r in results if r.status == "fail"]
    return {"root": str(files), "episodes": table.num_rows, "simulated": simulated, "ok": not failed,
            "failed": failed, "checks": [asdict(r) for r in results]}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root")
    parser.add_argument("--subpath")
    parser.add_argument("--revision")
    parser.add_argument("--priors", help="the root's priors JSON (default: from --checkout by info r4r.source)")
    parser.add_argument("--checkout", help="the r4r checkout whose priors/ to read (default: this file's)")
    parser.add_argument("--files", type=int, default=8, help="data files read (spread evenly; 0: all)")
    parser.add_argument("--waive", nargs="*", default=[], help="rules that warn instead of failing")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    here = Path(__file__).resolve()
    args.checkout = args.checkout or str(here.parents[3] if len(here.parents) > 3 else here.parent)
    files = rp._source(args.root, args.subpath, args.revision, None)
    info = json.loads(files.text("meta/info.json"))
    priors = json.loads(Path(args.priors).read_text()) if args.priors else priors_for(info, Path(args.checkout))
    report = run(args.root, args.subpath, args.revision, priors, args.files, Path(args.checkout), tuple(args.waive))
    text = json.dumps(report, indent=1, default=lambda x: None if isinstance(x, float) and math.isnan(x) else str(x))
    if args.out:
        Path(args.out).write_text(text)
    for r in report["checks"]:
        print(f"{r['status']:5} {r['check']:16} {r['message']}" + (f"  e.g. {r['examples'][:5]}" if r["examples"] else ""))
    print(f"{'PASS' if report['ok'] else 'FAIL'} {report['root']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
