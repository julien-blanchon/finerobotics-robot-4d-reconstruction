"""Gen-HumanWholeBody (GenRobot DAS-Ego headset), `finerobotics/gen-humanwholebody` root `datasets/wholebody`.

One episode per camera view (`observation.images.camera1` is whichever of the six headset cameras the
episode shows: `meta/source-episodes.parquet` `episode_id` = `source-NNNNN--cameraK-segment-SSSS`),
10,617 recordings, 72,128 episodes. The delivered rows carry only the view's camera header times
(`publisher.observation.camera1.header_ns`); everything else is read from the recording's native
channels kept in the same repo (one parquet per MCAP channel, decoded `value` column):

- `source/legacy/recordings/source-NNNNN/package/native/` (main part; recording 0 under
  `source/legacy/pilot/`), `source/archives/gen-humanwholebody-part2/source/pre-merge/source/legacy/
  recordings/source-NNNNN/package/native/` (part 2). Channel ids differ per recording: the topics are in
  `native-verified.json`.
- `/robot0/sensor/cameraK/camera_info` (1600×1300): double sphere `D = fx fy cx cy xi alpha` (Usenko
  2018) and `T_b_c` = `[x y z qx qy qz qw]` body←camera (OpenCV camera). The delivered video is that
  raster resized to 512×416 (×0.32). (`camera_info_resize`, 960×780, is a separate calibration of the
  resized stream, not used.)
- `/robot0/vio/eef_pose` (30 Hz, one per camera2 frame): the headset body (the origin of `T_b_c`) in a
  gravity-aligned z-up metric VIO world, FLU axes (x forward, y left, z up); the calibration's body axes
  are x left, y down, z back (`T_b_c2` is a half turn about y). Checked against MediaPipe on 6 cameras of
  4 recordings: eef at the body origin 4-8 px median at 512 px, eef at camera2 (3 cm off) 14-17 px.
  The head (`observation.base.pose`) is the body origin with OpenCV axes (z = eef forward, y down);
  every camera hangs from it by `HEAD_FROM_BODY · T_b_ck`.
- `/robot0/handtracking/left|right`: 21 bones in MediaPipe order (`LeftHand`, `…Thumb0-3`, `…Index0-3`,
  …), `to_global.position` in the same world (GenRobot's DFM: a reconstructed whole-body model, present on
  every frame; the message's `is_valid` is false on every frame of the recordings checked and is not used).
- `robotx/motioncapture/human_pose_fuse_smooth_concat`: 22 body joints (SMPL-X body order), world.

Time: each stream's sample nearest to the frame's header time (`log_time_ns`), never interpolated; a
frame whose nearest sample is more than `MAX_DT_NS` away is NaN for that stream.
"""

from __future__ import annotations

import fcntl
import functools
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import FLU_FROM_OPENCV, from_pose7, invert, transform
from r4r.ego.hands import hand_valid, to_openpose, unify
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, episode_rows, info

SMPL22 = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar",
    "right_collar", "head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
)  # fmt: skip
CAMERAS = tuple(f"camera{k}" for k in range(6))
NATIVE_SIZE = (1600, 1300)
VIEW = "camera1"  # the root's one video key (every view)
HEADER = f"publisher.observation.{VIEW}.header_ns"
MAX_DT_NS = 16_000_000  # under half a frame at 30 fps
PART2 = "source/archives/gen-humanwholebody-part2/source/pre-merge/"
EPISODE_ID = re.compile(r"source-(\d+)--(camera\d)-segment-(\d+)")
# the head (body origin, OpenCV axes) in the eef frame (body origin, FLU axes)
EEF_FROM_HEAD = transform(FLU_FROM_OPENCV, np.zeros(3))
# the calibration's body axes (x left, y down, z back) in the head frame (x right, y down, z forward)
HEAD_FROM_BODY = np.diag([-1.0, 1.0, -1.0, 1.0])
TOPICS = {
    "eef": "/robot0/vio/eef_pose",
    "left": "/robot0/handtracking/left",
    "right": "/robot0/handtracking/right",
    "body": "robotx/motioncapture/human_pose_fuse_smooth_concat",
    **{c: f"/robot0/sensor/{c}/camera_info" for c in CAMERAS},
}


def cache_dir() -> Path:
    """Where fetched native channels and parsed recordings are kept (a job: under /work)."""
    if found := os.environ.get("R4R_GWB_CACHE"):
        return Path(found)
    return Path("/work/gwb") if Path("/work").is_dir() else Path("/tmp/blanchon1/ego/tmp/gwb/cache")


def native_prefix(source: int, original_repo: str) -> str:
    """The recording's native channel folder in the repo."""
    if original_repo.endswith("-part2"):
        return f"{PART2}source/legacy/recordings/source-{source:05d}/package/native"
    if source == 0:
        return "source/legacy/pilot/source-00000/package/native"
    return f"source/legacy/recordings/source-{source:05d}/package/native"


@functools.cache
def source_episodes(root: Root) -> dict[int, tuple[int, str, int, str]]:
    """episode_index -> (recording, camera, segment, original repo), from `meta/source-episodes.parquet`."""
    path = Path(root.path("meta/source-episodes.parquet"))
    if not path.exists():
        path = _fetch(root, f"{root.root}/meta/source-episodes.parquet")
    t = pq.read_table(path, columns=["episode_index", "episode_id", "original_source_repo"])
    out = {}
    for e, name, repo in zip(*(t[c].to_pylist() for c in t.column_names), strict=True):
        m = EPISODE_ID.fullmatch(name)
        assert m, name
        out[int(e)] = (int(m[1]), m[2], int(m[3]), repo)
    return out


def _fetch(root: Root, path: str) -> Path:
    """A repo file at the root's revision, in the cache (fetched once, by one process)."""
    from r4r.hubio.reads import fetch

    into = cache_dir() / "repo" / root.revision[:12]
    out = into / path
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with _locked(out.with_name(out.name + ".lock")):
        if not out.exists():
            fetch(root.repo, path, into, revision=root.revision)
    return out


class _locked:
    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> None:
        self.handle = self.path.open("w")
        fcntl.flock(self.handle, fcntl.LOCK_EX)

    def __exit__(self, *_: object) -> None:
        fcntl.flock(self.handle, fcntl.LOCK_UN)
        self.handle.close()


# -- native channels -> arrays ------------------------------------------------------------


def _get(array: pa.Array, *path: str) -> pa.Array:
    for name in path:
        array = pc.struct_field(array, name)
    return array


def _xyz(array: pa.Array, keys: str = "xyz") -> np.ndarray:
    return np.stack([_get(array, k).to_numpy(zero_copy_only=False) for k in keys], -1).astype(np.float64)


def _value(path: Path) -> tuple[np.ndarray, pa.Array]:
    t = pq.read_table(path, columns=["log_time_ns", "value"])
    return t["log_time_ns"].to_numpy().astype(np.int64), t["value"].combine_chunks()


def parse_pose_stream(path: Path) -> dict[str, np.ndarray]:
    stamps, value = _value(path)
    pose = _get(value, "pose")
    xyz = np.nan_to_num(_xyz(_get(pose, "position")), nan=0.0)  # proto3: absent field = 0
    quat = np.nan_to_num(_xyz(_get(pose, "orientation"), "xyzw"), nan=0.0)
    return {"t": stamps, "pose": np.concatenate([xyz, quat], 1)}


def parse_hand(path: Path) -> dict[str, np.ndarray]:
    stamps, value = _value(path)
    bones = _get(value, "bone_data")
    counts = pc.list_value_length(bones).to_numpy(zero_copy_only=False)
    counts = np.nan_to_num(counts.astype(float), nan=0).astype(int)
    flat = pc.list_flatten(bones)
    pos = np.nan_to_num(_xyz(_get(flat, "to_global", "position")), nan=0.0)
    names = _get(flat, "bone_name").to_pylist()
    joints = np.full((len(stamps), 21, 3), np.nan)
    ok = counts == 21
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    for i in np.flatnonzero(ok):
        joints[i] = pos[starts[i] : starts[i] + 21]
    first = int(np.flatnonzero(ok)[0]) if ok.any() else None
    bone_names = names[starts[first] : starts[first] + 21] if first is not None else []
    flag = _get(value, "is_valid").to_numpy(zero_copy_only=False)
    return {"t": stamps, "joints": joints, "is_valid": np.nan_to_num(flag.astype(float), nan=0).astype(bool),
            "names": np.array(bone_names)}  # fmt: skip


def parse_body(path: Path) -> dict[str, np.ndarray]:
    stamps, value = _value(path)
    poses = _get(value, "poses")
    counts = np.nan_to_num(pc.list_value_length(poses).to_numpy(zero_copy_only=False).astype(float), nan=0).astype(int)
    pos = np.nan_to_num(_xyz(_get(pc.list_flatten(poses), "position")), nan=0.0)
    joints = np.full((len(stamps), 22, 3), np.nan)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    for i in np.flatnonzero(counts == 22):
        joints[i] = pos[starts[i] : starts[i] + 22]
    return {"t": stamps, "joints": joints}


def parse_calibration(path: Path) -> dict:
    v = pq.read_table(path, columns=["value"]).to_pylist()[0]["value"]
    return {"model": v["distortion_model"], "D": list(v["D"]), "T_b_c": list(v["T_b_c"]),
            "width": int(v["width"]), "height": int(v["height"]), "frame_id": v["frame_id"]}  # fmt: skip


def channels(native_verified: dict) -> dict[str, int]:
    """Our stream name -> channel id of one recording."""
    by_topic = {c["topic"]: int(c["channel_id"]) for c in native_verified["channels"]}
    missing = [k for k, t in TOPICS.items() if t not in by_topic]
    if missing:
        raise ValueError(f"recording without {missing}")
    return {k: by_topic[t] for k, t in TOPICS.items()}


MANIFESTS = (  # the same channel table, under the name each recording's processing left it
    "package/native/native-verified.json",
    "meta/processing/local-all-native-pass.json",  # e.g. source-00321..00352
    "meta/processing/local-reused-native-proof.json",  # e.g. source-00005
)


def _manifest(root: Root, prefix: str) -> Path:
    """The recording's channel manifest: the first of `MANIFESTS` it has."""
    base = prefix.removesuffix("package/native")
    for k, name in enumerate(MANIFESTS):
        try:
            return _fetch(root, base + name)
        except FileNotFoundError:
            if k == len(MANIFESTS) - 1:
                raise
    raise AssertionError


def parse_recording(native: Path, manifest: Path | None = None) -> dict:
    """The recording's streams as arrays (and calibrations), from its native folder on disk."""
    ids = channels(json.loads((manifest or native / "native-verified.json").read_text()))
    out: dict = {"eef": parse_pose_stream(native / f"channel-{ids['eef']:02d}.parquet"),
                 "body": parse_body(native / f"channel-{ids['body']:02d}.parquet")}  # fmt: skip
    for side in ("left", "right"):
        out[side] = parse_hand(native / f"channel-{ids[side]:02d}.parquet")
    out["calibration"] = {c: parse_calibration(native / f"channel-{ids[c]:02d}.parquet") for c in CAMERAS}
    return out


def _save(recording: dict, path: Path) -> None:
    flat = {}
    for k, v in recording.items():
        if k == "calibration":
            flat["calibration"] = np.array(json.dumps(v))
        else:
            for kk, vv in v.items():
                flat[f"{k}.{kk}"] = vv
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **flat)
    tmp.rename(path)


def _load(path: Path) -> dict:
    with np.load(path) as z:
        out: dict = {}
        for k in z.files:
            if k == "calibration":
                out["calibration"] = json.loads(str(z[k]))
            else:
                a, b = k.split(".", 1)
                out.setdefault(a, {})[b] = z[k]
    return out


@functools.lru_cache(maxsize=4)
def recording(root: Root, source: int, original_repo: str) -> dict:
    """One recording's parsed streams: from the cache, else fetched (its needed channels only) and
    parsed by one process while the others wait."""
    cached = cache_dir() / "parsed" / f"source-{source:05d}.npz"
    if cached.exists():
        return _load(cached)
    cached.parent.mkdir(parents=True, exist_ok=True)
    with _locked(cached.with_name(cached.name + ".lock")):
        if cached.exists():
            return _load(cached)
        prefix = native_prefix(source, original_repo)
        verified = _manifest(root, prefix)
        ids = channels(json.loads(verified.read_text()))
        paths = [_fetch(root, f"{prefix}/channel-{i:02d}.parquet") for i in sorted(set(ids.values()))]
        parsed = parse_recording(paths[0].parent, verified)
        _save(parsed, cached)
        for p in [verified, *paths]:  # the raw channels are not needed again
            p.unlink(missing_ok=True)
    return parsed


# -- frames -------------------------------------------------------------------------------


def nearest(stamps: np.ndarray, wanted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index of each `wanted` time's nearest sample in sorted `stamps`, and the signed offset (ns)."""
    order = np.argsort(stamps, kind="stable")
    s = stamps[order]
    i = np.clip(np.searchsorted(s, wanted), 1, len(s) - 1)
    left, right = s[i - 1], s[i]
    pick = np.where(np.abs(wanted - left) <= np.abs(right - wanted), i - 1, i)
    return order[pick], s[pick] - wanted


def body_from_camera(calibration: dict) -> np.ndarray:
    """`T_b_c` [x y z qx qy qz qw] as 4×4 body←camera."""
    return from_pose7(np.asarray(calibration["T_b_c"], np.float64), "xyzw")


def head_from_camera(calibration: dict, camera: str) -> np.ndarray:
    """camera (OpenCV) in the head frame (body origin, OpenCV axes)."""
    return HEAD_FROM_BODY @ body_from_camera(calibration[camera])


def lens(calibration: dict, width: int, height: int) -> Lens:
    """The camera's double-sphere lens mapped to the delivered raster."""
    fx, fy, cx, cy, xi, alpha = calibration["D"]
    w, h = int(calibration["width"]), int(calibration["height"])
    assert calibration["model"] == "ds", calibration["model"]
    assert (w, h) == NATIVE_SIZE, (w, h)
    rich = Lens(model="double_sphere", fx=fx, fy=fy, cx=cx, cy=cy, coeffs=(xi, alpha), width=w, height=h)
    return rich.mapped(PixelMap.resize(w, h, width, height), width, height)


def world_from_head(eef_pose: np.ndarray) -> np.ndarray:
    """Head poses (body origin, OpenCV axes) from eef poses [N, 7] (xyzw); a zero quaternion is NaN."""
    norm = np.linalg.norm(eef_pose[:, 3:], axis=1)
    pose = eef_pose.copy()
    bad = ~np.isfinite(pose).all(1) | (np.abs(norm - 1) > 1e-3)
    pose[bad] = np.nan
    pose[~bad, 3:] /= norm[~bad, None]
    return from_pose7(pose, "xyzw") @ EEF_FROM_HEAD


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode (module doc)."""
    source, camera, segment, original = source_episodes(root)[episode]
    rec = recording(root, source, original)
    rows = episode_rows(root, episode, [HEADER])
    header = rows[HEADER].to_numpy().astype(np.int64)
    t = len(header)
    height, width = info(root)["features"][f"observation.images.{VIEW}"]["shape"][:2]
    calib = rec["calibration"]

    i, dt = nearest(rec["eef"]["t"], header)
    far = np.abs(dt) > MAX_DT_NS
    poses = world_from_head(rec["eef"]["pose"])[i]
    poses[far] = np.nan
    head_cam = head_from_camera(calib, camera)
    world_from_cam = poses @ head_cam

    hands_world = np.full((t, 2, 21, 3), np.nan)
    flags = np.zeros((t, 2), bool)
    hand_dt = []
    for s, side in enumerate(("left", "right")):
        stream = rec[side]
        j, d = nearest(stream["t"], header)
        ok = np.abs(d) <= MAX_DT_NS
        hands_world[ok, s] = stream["joints"][j[ok]]
        flags[:, s] = ok
        hand_dt.append(d)
    cam_from_world = invert(world_from_cam)
    joints = np.einsum("tij,tshj->tshi", cam_from_world[:, :3, :3], hands_world) + cam_from_world[:, None, None, :3, 3]
    joints, present = to_openpose(joints, "openpose")
    valid = hand_valid(flags, joints, present)

    j, d = nearest(rec["body"]["t"], header)
    body = rec["body"]["joints"][j].copy()
    body[np.abs(d) > MAX_DT_NS] = np.nan
    body[np.abs(np.nan_to_num(body)).sum((-1, -2)) == 0] = np.nan

    view_lens = lens(calib[camera], width, height)
    names = [str(n) for n in rec["left"]["names"]]
    return EgoEpisode(
        dataset="gen-humanwholebody",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=poses,
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=True,
        metric=True,
        cameras=(Camera(key=VIEW, lens=view_lens, source="recorded", head_from_camera=head_cam,
                        calibration_info=CALIBRATION_INFO),),  # fmt: skip
        hands=unify(joints, present, valid, None),
        hand_source="publisher:genrobot-dfm-handtracking21-world",
        body=body,
        body_joints=SMPL22,
        body_source="publisher:genrobot-dfm human_pose_fuse_smooth_concat 22 joints, world (SMPL-X body order)",
        notes={
            "source_frame": "VIO world z-up metric (publisher eef_pose: headset body, FLU, quaternion xyzw); "
            "camera OpenCV; T_b_c body<-camera with body axes x left, y down, z back",
            "head": "headset body origin (eef_pose), OpenCV axes; cameras by HEAD_FROM_BODY @ T_b_c",
            "recording": source,
            "view": camera,
            "segment": segment,
            "native": native_prefix(source, original),
            "frame_id": calib[camera]["frame_id"],
            "T_b_c": calib[camera]["T_b_c"],
            "dt_ms": {"eef_max": float(np.abs(dt).max() / 1e6),
                      "hands_max": [float(np.abs(x).max() / 1e6) for x in hand_dt],
                      "body_max": float(np.abs(d).max() / 1e6)},  # fmt: skip
            "far_fraction": float(far.mean()),
            "publisher_is_valid_fraction": [float(rec[s]["is_valid"].mean()) for s in ("left", "right")],
            "bone_names": names[:2] + names[-1:],
        },
    )


# Lens verdict (docs/ego-spec.md, "Reliable values"; checks of 2026-12-03 on recordings 1, 105 (part 2),
# 1069, 2751, 7437 (part 2), 13245, all six cameras, inner frames):
# - stereo epipolar error of SIFT matches through the recorded double-sphere lenses and T_b_c (no hands
#   involved): 15 pairs per recording, baselines 37-198 mm, median 0.3-1.5 px for 33 of 40 pairs, 1.7-3.9 px
#   on wide-baseline side pairs (few matches at the image edges);
# - DFM hands vs MediaPipe 2D: 4.6-7.2 px median per camera at 512 px; a common focal scale scanned
#   0.94-1.06 is best at 1.00 (6.2 px; 7.8 / 7.0 px at 0.97 / 1.03);
# - GenRobot's product page: 6 RGB cameras, 1600 × 1300, 30 Hz, combined field > 270° × 150° (each lens
#   here ~163° × 135°, 201° diagonal); no published calibration found;
# - spec KB4 fit of the double sphere: ≤ 0.023 px.
CALIBRATION_INFO: dict | None = {
    "verification": "verified",
    "verification_methods": ["stereo_epipolar_error", "hand_reprojection_mediapipe", "lens_fit_residual",
                             "spec_sheet_fov_resolution"],
    "error_px": 2.0,
    "references": ["https://www.roboticscenter.ai/store/product/genrobot-das-ego",
                   "https://arxiv.org/abs/1807.08957",
                   "r4r ego-gwb lens check 2026-12-03 (/tmp/blanchon1/ego/reports/gwb-lens.json)"],
    "native_raster": [1600, 1300],
    "delivered_from_native": "resize x0.32 (pixel centres kept)",
}  # fmt: skip
