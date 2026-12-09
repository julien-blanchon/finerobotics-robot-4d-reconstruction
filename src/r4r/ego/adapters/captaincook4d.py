"""CaptainCook4D HoloLens 2 root: PV camera pose and articulated hands from the upstream hl2ss pickles (reports/g3.md).

Upstream (CaptainCook4D downloader `metadata/download_links.json`, pinned by the root's
`source/revision`), per recording, "sync" variants (one entry per frame of the delivered
`hololens_sync_pv_video`, so row f = entry f; the root rows are that video's frames):

- `hololens_sync_pv_pose_pkl` (~3 MB): `{i: (timestamp, pose)}`, `pose` 4×4 float32 in hl2ss's
  row-vector layout (`x_world = x_cam · pose`, translation in the last row), PV camera to the
  HoloLens world (y up, metres); camera axes x right, y up, z backward (OpenGL). This reading is the
  only one of the eight tried that puts the hands in front of the camera and on them in the image.
- `hololens_sync_spatial_pkl` (~35 MB): `{i: (timestamp, hl2ss.unpack_si)}`; the payload is a
  1-byte validity mask (1 head, 2 eye, 4 left hand, 8 right hand), head position/forward/up (9
  float32), eye ray (6), then two hands × 26 OpenXR joints × (quaternion xyzw, position, radius,
  accuracy) float32, world frame.
- The pickles name `hl2ss.unpack_si`; they are read with a restricted unpickler (numpy arrays,
  bytearrays, and a stub for that class only). A file is either one pickled dict or a stream of
  pickled `(timestamp, value)` records (both occur).
- Intrinsics: not published (the PV frame zips hold only JPEGs). `PV_LENS`: focal from these hands
  against MediaPipe on the sample episodes, principal point HoloAssist's (see `PV_LENS_NOTE`).

Time: against MediaPipe the hands fit best 1 or 2 frames later (+1/+2, gaining ~1 px, changing
between episodes): not a stable lag, so none is applied; flagged in the hand feature info
(`HAND_QA`).

Tracking jumps: a step between consecutive frames over `JUMP_M` (3 m/s at 30 fps) or `JUMP_DEG`
(750°/s) is a HoloLens relocalisation or a tracking fault, not head motion (the clean episodes stay
under 0.06 m and 12° per frame): the frames within `JUMP_PAD` of each such step are NaN (the
trajectory is split there, never interpolated). Most recordings have none; episode 5 jumps all
along (77 steps).

Episode frame: origin at the head (spec); upstream has no floor (no spatial mesh in the
downloader; AHAT depth reaches ~1 m), so no floor-referenced origin.

GoPro roots (gopro_360p, gopro_4k) have no pose, hands or calibration anywhere: not handled here.
Recordings without `is_spatial_enabled` (about 40 of 335) have no hands; without pv_pose, no pose.
"""

from __future__ import annotations

import functools
import json
import os
import pickle
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import OPENGL_FROM_OPENCV, apply, invert, matrix_to_rotvec, transform
from r4r.ego.hands import hand_valid, none, to_openpose, unify
from r4r.ego.lens import Lens
from r4r.ego.source import Root, episode_meta, info

KEY = "ego"
LINKS = "https://raw.githubusercontent.com/CaptainCook4D/downloader/{commit}/metadata/download_links.json"
CACHE = (
    Path(os.environ.get("R4R_EGO_CACHE", Path(tempfile.gettempdir()) / "r4r-ego-cache"))
    / "captaincook4d"
)
LEFT, RIGHT = 4, 8
HAND_OFFSETS = (61, 997)  # byte offsets of the left and right hand blocks in the si payload
JOINT_FLOATS = 9
JUMP_M = 0.10  # per frame (30 fps)
JUMP_DEG = 25.0  # per frame
JUMP_PAD = 3  # frames NaN on each side of a jump
HAND_QA = {
    "lag": "flagged, not applied: best +1/+2 frames vs MediaPipe, unstable across episodes",
    "reprojection_px_512": [14, 26],
}
# HL2 PV at 512×288: the focal is the hand self-calibration (HL2 hands, from the head-tracking
# cameras, against MediaPipe; square pixels, 380–386 on 5 recordings), 2–3 % shorter than
# HoloAssist's recorded HL2 PV K (389.4/389.9/254.5/135.7), whose principal point is kept.
# CaptainCook4D's own per-device hl2ss PV calibration is referenced by their loader, not published.
PV_LENS = Lens(
    model="pinhole",
    fx=383.0,
    fy=383.0,
    cx=254.5,
    cy=135.7,
    coeffs=(0.0, 0.0, 0.0),
    width=512,
    height=288,
)
PV_LENS_SOURCE = "self"
PV_LENS_NOTE = "focal: HL2 hands vs MediaPipe self-fit (380-386, square); principal point: HoloAssist's HL2 PV K"
PV_VERDICT = {
    "verification": "plausible",
    "verification_methods": ["hand_self_calibration", "cross_dataset_same_device", "plumb_line_scan"],
    "error_px": 6.0,
    "references": [
        "https://learn.microsoft.com/en-us/windows/mixed-reality/develop/advanced-concepts/locatable-camera-overview",
        "https://github.com/CaptainCook4D/datacollection/blob/main/backend/app/post_processing/sequence_loader.py",
        "r4r lens audit 2026-12-02 (docs/ego-spec.md, Reliable values for every dataset)",
    ],
    "self_calibration": {"focal_px": [380, 386], "episodes": 5, "principal_point": "HoloAssist HL2 PV K"},
}


class _Stub:
    """Stand-in for `hl2ss.unpack_si`: keeps its pickled state."""

    def __setstate__(self, state: dict) -> None:
        self.state = state


class _Unpickler(pickle.Unpickler):
    """Only numpy arrays, bytearrays and the hl2ss spatial-input packet."""

    def find_class(self, module: str, name: str) -> object:
        if name == "_reconstruct" and module in ("numpy.core.multiarray", "numpy._core.multiarray"):
            return np._core.multiarray._reconstruct
        if (module, name) == ("numpy", "ndarray"):
            return np.ndarray
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if (module, name) == ("builtins", "bytearray"):
            return bytearray
        if module.endswith("hl2ss") and name == "unpack_si":
            return _Stub
        message = f"refusing {module}.{name}"
        raise pickle.UnpicklingError(message)


@functools.cache
def links(commit: str) -> dict:
    """The downloader's `download_links.json` at `commit`."""
    with urllib.request.urlopen(LINKS.format(commit=commit), timeout=60) as response:
        return json.load(response)


def _pickle(recording: str, stream: str, commit: str) -> dict | None:
    """An upstream pickle of a recording (downloaded once to `CACHE`), None if not published."""
    url = links(commit)[recording].get(stream)
    if url is None:
        return None
    path = CACHE / f"{recording}_{stream}.pkl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=300) as response, partial.open("wb") as out:
            out.write(response.read())
        partial.rename(path)
    # Two layouts upstream: one pickled dict `{i: (timestamp, value)}`, or a stream of pickled
    # `(timestamp, value)` tuples appended one per frame
    records = []
    with path.open("rb") as handle:
        while True:
            try:
                records.append(_Unpickler(handle).load())
            except EOFError:
                break
    if len(records) == 1 and isinstance(records[0], dict):
        return records[0]
    return dict(enumerate(records))


def spatial_hands(packets: dict, length: int) -> tuple[np.ndarray, np.ndarray]:
    """World joints [T, 2, 26, 3] (NaN where the hand is not valid) and hand flags [T, 2] of si packets."""
    joints = np.full((length, 2, 26, 3), np.nan)
    flags = np.zeros((length, 2), bool)
    for i in range(min(length, len(packets))):
        state = packets[i][1].state
        valid = int(np.asarray(state["_valid"]).reshape(-1)[0])
        data = bytes(state["_data"])
        for side, (bit, offset) in enumerate(zip((LEFT, RIGHT), HAND_OFFSETS, strict=True)):
            if valid & bit:
                block = np.frombuffer(data, np.float32, 26 * JOINT_FLOATS, offset).reshape(26, -1)
                joints[i, side] = block[:, 4:7]
                flags[i, side] = True
    return joints, flags


def _allowed_tail_pad(length: int) -> int:
    """Maximum trailing shortfall allowed between an upstream sync pickle and the delivered video
    (8 recordings have 2-18 fewer sync pose entries than video frames, <= 0.06 % at the tail)."""
    return max(20, int(0.002 * length))


def jumps(world_from_head: np.ndarray) -> np.ndarray:
    """Frames [T] bool within `JUMP_PAD` of a step over `JUMP_M` or `JUMP_DEG` between consecutive frames."""
    t = len(world_from_head)
    rotation = np.nan_to_num(world_from_head[:, :3, :3])
    step = np.linalg.norm(np.diff(world_from_head[:, :3, 3], axis=0), axis=1)
    turn = np.degrees(
        np.linalg.norm(matrix_to_rotvec(np.swapaxes(rotation[:-1], 1, 2) @ rotation[1:]), axis=1)
    )
    bad = np.zeros(t, bool)
    for i in np.flatnonzero((step > JUMP_M) | (turn > JUMP_DEG)):  # NaN comparisons are False
        bad[max(i + 1 - JUMP_PAD, 0) : i + 1 + JUMP_PAD] = True
    return bad


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of the CaptainCook4D HoloLens root."""
    meta = episode_meta(root, episode)
    recording = str(meta["source/recording_id"])
    commit = str(meta["source/revision"]).rsplit("@", 1)[-1]
    t = int(meta["length"])
    poses = _pickle(recording, "hololens_sync_pv_pose_pkl", commit)
    packets = _pickle(recording, "hololens_sync_spatial_pkl", commit)
    notes: dict = {"recording": recording, "lens": PV_LENS_NOTE}

    if poses is None:
        world_from_head = np.full((t, 4, 4), np.nan)
        notes["pose"] = "no sync pv_pose upstream"
        n_pose = 0
    else:
        n_pose = len(poses)
        pad = t - n_pose
        assert 0 <= pad <= _allowed_tail_pad(t), (n_pose, t)
        rows = np.stack([np.asarray(poses[i][1], np.float64) for i in range(n_pose)])
        world_from_source = np.swapaxes(rows, -1, -2)
        world_from_head = np.full((t, 4, 4), np.nan)
        valid_poses = world_from_source @ transform(OPENGL_FROM_OPENCV, np.zeros(3))
        lost = ~np.isfinite(valid_poses).all((-1, -2)) | (np.abs(rows).sum((-1, -2)) == 0)
        valid_poses[lost] = np.nan
        world_from_head[:n_pose] = valid_poses
        jumped = jumps(world_from_head)
        world_from_head[jumped] = np.nan
        notes["pose_jump_frames"] = int(jumped.sum())
        stamps = np.array([poses[i][0] for i in range(n_pose)], np.float64)
        notes["pose_dt_ms"] = float(np.median(np.diff(stamps)) / 1e4)
        notes["pose_lost"] = float((lost.sum() + pad) / t)
        if pad:
            notes["pose_tail_pad"] = pad

    if packets is None or poses is None:
        hands = none(t)
        notes["hands"] = (
            "no sync spatial upstream" if packets is None else "no pose to bring them in"
        )
    else:
        n_si = len(packets)
        si_pad = t - n_si
        assert 0 <= si_pad <= _allowed_tail_pad(t), (n_si, t)
        world, flags = spatial_hands(packets, t)
        world21, present = to_openpose(world, "openxr26")
        joints = apply(invert(world_from_head)[:, None], world21)
        hands = unify(joints, present, hand_valid(flags, joints, present), None)
        n_both = min(n_si, n_pose)
        si_stamps = np.array([packets[i][0] for i in range(n_both)], np.float64)
        pv_stamps = np.array([poses[i][0] for i in range(n_both)], np.float64)
        notes["si_minus_pv_ms"] = np.percentile((si_stamps - pv_stamps) / 1e4, [5, 50, 95]).tolist()
        if si_pad:
            notes["spatial_tail_pad"] = si_pad

    return EgoEpisode(
        dataset="captaincook4d-hololens",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_head,
        world_up=np.array([0.0, 1.0, 0.0]),
        gravity_aligned=True,
        metric=True,
        cameras=(
            Camera(
                key=KEY,
                lens=PV_LENS,
                source=PV_LENS_SOURCE,
                head_from_camera=np.eye(4),
                calibration_info=PV_VERDICT,
            ),
        ),
        hands=hands,
        hand_source="upstream:hl2ss spatial input, OpenXR 26 world joints (sync)",
        hand_qa=HAND_QA,
        notes=notes,
    )
