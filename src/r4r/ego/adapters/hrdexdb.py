"""HRDexDB human roots: head-worn stereo pair tracked in a 21-camera capture studio, MANO right hand (reports/g3.md).

Upstream `HRDexDB/HRDexDB/<embodiment>/<object>/<sequence>/` (the root's `source/episode_id`) has
`cam_param/{intrinsics,extrinsics,ego_calib}.json` and `C2R.npy`:

- Static cameras: `extrinsics.json[id]` 3×4 `camera_from_world` (OpenCV), `intrinsics.json[id]`
  `original_intrinsics` + `dist_params` (k1 k2 p1 p2) at 2048×1536. The root's four exo cameras are
  ids 22641005, 22645021, 23173282, 23280594 (`EXO`; found by projecting the world hand into all
  21 and matching MediaPipe in each exo video, 5-10 px median on two episodes, the runner-up
  ≥ 28 px).
- Ego cameras: `ego_calib.json` `extrinsics[id][frame]` per-frame 3×4 `camera_from_world`, ids
  25452062 = ego_left (the publisher's `observation.hand_pose.*` equal the world joints through it to
  1e-8 m) and 25452066 = ego_right; one shared intrinsics entry (k1 -0.195, k2 0.175).
- World: the capture frame, metres. `C2R.npy` is the robot base from capture (`x_robot = C2R
  x_capture`); its z row is the world's up (assumes the robot base is level).
- The delivered 512×384 videos are the 2048×1536 sources scaled by ¼ (the publisher's
  `hand_pose.camera` is K·¼ without the half-pixel shift, 0.375 px off).

Upstream gaps (2026-12-01, 215 of 801 episodes): `C2R.npy` missing (164): it is the same matrix
in every sequence that has one (both studio calibrations), so `REFERENCE_C2R`'s is used and
noted; `ego_calib.json` missing (48): no head track, so head and camera poses NaN, the ego lenses
from a sibling sequence's `ego_calib.json` (same object folder, same capture session; the ego
intrinsics come in two variants upstream, one per session), else NaN; an ego track one frame shorter or
longer than the rows: frames past the track NaN.

Head = ego_left. ego_right hangs from it by its own per-frame track (not rigid in the upstream
calibration: the left-right offset moves by a few cm over an episode), exo cameras are fixed in
the world. Hands: right hand only (`observation.hand_pose.right_*`, ego_left frame).
"""

from __future__ import annotations

import functools
import io
import json

import numpy as np

from r4r.ego.adapters import hand_pose
from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import invert
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, episode_meta, episode_rows, filesystem, info

UPSTREAM = "HRDexDB/HRDexDB"
# C2R.npy is identical in every upstream sequence that has one (both exo calibrations, checked
# 2026-12-01): this one's stands in where a sequence lacks it
REFERENCE_C2R = "human/apple/0"
# kept raw (coordinator 2026-12-01): the publisher's hands reach the ego frame through these poses
BASE_QA = "upstream per-frame ego poses jitter 4–8 mm/frame; the rig moves 4–9 cm per episode"
SOURCE_SIZE = (2048, 1536)
EGO = {"ego_left": "25452062", "ego_right": "25452066"}
EXO = {"exo_0": "22641005", "exo_1": "22645021", "exo_2": "23173282", "exo_3": "23280594"}


@functools.cache
def calibration(episode_id: str, revision: str) -> dict:
    """Upstream `cam_param/*.json` and `C2R.npy` of an episode."""
    base = f"datasets/{UPSTREAM}@{revision}/{episode_id}"
    out: dict = {"missing": []}
    for name in ("intrinsics", "extrinsics", "ego_calib"):
        try:
            with filesystem().open(f"{base}/cam_param/{name}.json") as handle:
                out[name] = json.load(handle)
        except FileNotFoundError:
            if name != "ego_calib":
                raise
            out["missing"].append(f"cam_param/{name}.json")
    try:
        with filesystem().open(f"{base}/C2R.npy") as handle:
            out["C2R"] = np.load(io.BytesIO(handle.read()))
    except FileNotFoundError:
        out["missing"].append("C2R.npy")
        reference = f"datasets/{UPSTREAM}@{revision}/{REFERENCE_C2R}/C2R.npy"
        with filesystem().open(reference) as handle:
            out["C2R"] = np.load(io.BytesIO(handle.read()))
    if "ego_calib" not in out:  # the ego lenses of a sibling sequence (same session)
        parent = base.rsplit("/", 1)[0]
        for sibling in sorted(filesystem().ls(parent, detail=False)):
            try:
                with filesystem().open(f"{sibling}/cam_param/ego_calib.json") as handle:
                    out["ego_intrinsics"] = json.load(handle)["intrinsics"]
                out["ego_intrinsics_from"] = sibling.split(f"{UPSTREAM}@{revision}/")[-1]
                break
            except FileNotFoundError:
                continue
    return out


def _lens(entry: dict, width: int, height: int) -> Lens:
    """A calibration entry (2048×1536, OpenCV k1 k2 p1 p2) as a delivered-pixel pinhole (p dropped)."""
    k = np.array(entry["original_intrinsics"])
    k1, k2, *_ = entry["dist_params"]
    return Lens(
        model="pinhole",
        fx=k[0, 0],
        fy=k[1, 1],
        cx=k[0, 2],
        cy=k[1, 2],
        coeffs=(k1, k2, 0.0),
        width=SOURCE_SIZE[0],
        height=SOURCE_SIZE[1],
    ).mapped(PixelMap.resize(*SOURCE_SIZE, width, height), width, height)


def _matrix(rows: list) -> np.ndarray:
    """4×4 of a 3×4 list."""
    out = np.eye(4)
    out[:3] = np.array(rows)
    return out


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of an HRDexDB human root."""
    meta = episode_meta(root, episode)
    rows = episode_rows(root, episode, hand_pose.COLUMNS)
    features = info(root)["features"]
    t = len(rows)
    cal = calibration(str(meta["source/episode_id"]), str(meta["source/revision"]))
    ego = cal.get("ego_calib")
    try:
        publisher_lens, lens_notes = hand_pose.lens(rows)
    except AssertionError:  # no publisher camera in this episode (all NaN)
        publisher_lens, lens_notes = None, {"publisher_camera": "none"}

    def ego_track(camera_id: str) -> np.ndarray:
        frames = ego["extrinsics"][camera_id]
        out = np.full((t, 4, 4), np.nan)
        for i in range(t):  # a track a frame short of the rows: NaN past its end
            if f"{i:05d}" in frames:
                out[i] = invert(_matrix(frames[f"{i:05d}"]))
        return out

    cameras = []
    if ego is not None:
        world_from_left = ego_track(EGO["ego_left"])
        world_from_right = ego_track(EGO["ego_right"])
        left_from_right = invert(world_from_left) @ world_from_right
        for key, camera_id in EGO.items():
            height, width = features[f"observation.images.{key}"]["shape"][:2]
            lens = _lens(ego["intrinsics"][camera_id], width, height)
            mount = np.eye(4) if key == "ego_left" else left_from_right
            cameras.append(Camera(key=key, lens=lens, source="upstream", head_from_camera=mount))
    else:  # no head track: poses NaN; the ego lenses of a sibling sequence, else unknown
        world_from_left = np.full((t, 4, 4), np.nan)
        left_from_right = np.full((t, 4, 4), np.nan)
        for key, camera_id in EGO.items():
            height, width = features[f"observation.images.{key}"]["shape"][:2]
            entry = (cal.get("ego_intrinsics") or {}).get(camera_id)
            if entry is not None:
                lens, source = _lens(entry, width, height), "upstream"
            else:
                lens = Lens(model="pinhole", fx=np.nan, fy=np.nan, cx=np.nan, cy=np.nan,
                            coeffs=(0.0, 0.0, 0.0), width=width, height=height)  # fmt: skip
                source = "none"
            mount = np.eye(4) if key == "ego_left" else None
            cameras.append(Camera(key=key, lens=lens, source=source, head_from_camera=mount))
    for key, camera_id in EXO.items():
        height, width = features[f"observation.images.{key}"]["shape"][:2]
        cameras.append(
            Camera(
                key=key,
                lens=_lens(cal["intrinsics"][camera_id], width, height),
                source="upstream",
                head_from_camera=None,
                world_from_camera=invert(_matrix(cal["extrinsics"][camera_id])),
            )
        )

    up = cal["C2R"][2, :3]
    baseline = np.linalg.norm(left_from_right[:, :3, 3], axis=-1)
    baseline = baseline[np.isfinite(baseline)]
    return EgoEpisode(
        dataset="hrdexdb-human",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_left,
        world_up=up / np.linalg.norm(up),
        gravity_aligned=True,
        metric=True,
        cameras=tuple(cameras),
        hands=hand_pose.hands(rows),
        hand_source="publisher:observation.hand_pose (MANO fit, right hand) in ego_left",
        notes={
            "source_frame": "HRDexDB capture world (metres); cameras camera_from_world 3×4; up = C2R z row",
            "head": "ego_left (25452062)",
            "upstream_episode": str(meta["source/episode_id"]),
            "ego_right_baseline_m": np.percentile(baseline, [5, 50, 95]).tolist() if len(baseline) else None,
            "upstream_missing": cal["missing"],
            "base_qa": BASE_QA,
            **({"C2R_from": REFERENCE_C2R} if "C2R.npy" in cal["missing"] else {}),
            "publisher_K_minus_upstream_px": float(
                np.max(np.abs(publisher_lens.vector[:4] - cameras[0].lens.vector[:4]))
            ) if publisher_lens is not None else None,
            **({"ego_intrinsics_from": cal["ego_intrinsics_from"]} if "ego_intrinsics_from" in cal else {}),
            **lens_notes,
        },
    )
