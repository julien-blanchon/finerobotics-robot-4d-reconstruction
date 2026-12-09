"""EgoVerse (WAM/Psi) aria and mecka roots: per-episode pinhole K, camera-frame wrist + fingertips (reports/g2.md).

- Intrinsics: `observation.hand_pose.camera` `[fx fy cx cy w h]` in delivered pixels, constant per
  episode; `camera_distortion` all zero. These columns were added by the finerobotics conversion
  (the upstream WAM/Psi LeRobot has only `action` [48]); their origin is not recorded. Three
  devices: Aria (213.46/212.26/254.46/191.64 at 512×384), the "scale" device
  (139.73/157.81/259.37/205.71 at 512×384, non-square, visibly barrel-distorted) and Mecka
  (201.29/199.04/255.70/145.80 at 512×288).
- Lens per device (lens audit 2026-12-02): Aria is replaced by EgoVerse's exact render K
  (`aria_utils.py`: projectaria `get_linear_camera_calibration`, f 266.51 at 640×480, centred,
  undistorted, rot90 -> 213.207/213.207/255.5/191.5 at 512×384, source `upstream`, verified).
  Episodes without an EgoVerse record keep this (Aria) or the delivered K (scale, mecka; the
  delivered "scale" K is off, see below).
- Pose (2026-12-02, EgoVerse's store, `r4r.ego.egoverse_store`): `obs_head_pose` of the episode's
  zarr (`processed_v3/{aria,scale,mecka/freeform,mecka/flagship}/<source/episode_uid>.zarr`) is
  world_from_camera, `x y z qw qx qy qz`, OpenCV camera, gravity z-up world, metric; zarr frame i is
  row i (a source episode over 14,400 frames is split into several of our episodes: the frame
  offset is the length of its earlier pieces, by episode_index). Checked on 20+ episodes: our
  camera-frame hands are EgoVerse's world keypoints through this pose to 1e-8 m (every device),
  image rotation vs pose rotation (axis error 0.07-0.2 deg Aria, 0.3-0.8 deg scale, lag 0), camera
  x level and image-down pointing down. Frames within 3 of a step > 0.10 m or > 25 deg are NaN
  (Aria recording cuts, timestamp gaps > 50 ms, excepted: the video cuts there too).
- Lens per episode from the zarr's recorded K (`intrinsics`, 640-wide raster) scaled to the
  delivered raster (source `recorded`): scale device ~139.5/167.5 (hands vs MediaPipe 3-8 px
  median against 5.5-12 px for the delivered constant 139.7/157.8 and 8-19 px for the code
  constant 171.3/205.6); the 120 "scale-K" episodes of the aria root are Aria recordings
  (`processed_v3/aria`): Aria K, 10.5 px against 43-45 px; Mecka per episode (195-203 px).
- Hands: `observation.hand_pose.*` camera frame (OpenCV, m); only the wrist and the five tips are
  valid (`joint_valid`), the other 15 joints are NaN.
"""

from __future__ import annotations

import numpy as np

import functools

import pyarrow.parquet as pq

from r4r.ego import egoverse_store
from r4r.ego.adapters import hand_pose
from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import from_pose7
from r4r.ego.source import Root, _episode_files, episode_meta, episode_rows, filesystem, info

KEY = "front"
DEVICES = {
    "aria": (213.46, 212.26),
    "scale": (139.73, 157.81),
    "mecka": (201.29, 199.04),
}


ARIA_LENS = (213.207, 213.207, 255.5, 191.5)  # EgoVerse aria_utils.py, at 512×384
EGOVERSE_CODE = "https://github.com/GaTech-RL2/EgoVerse/blob/main/egomimic/rldb/embodiment/human.py"
EGOVERSE_STORE = "EgoVerse rldb processed_v3/<device>/<uid>.zarr zarr.json intrinsics (read 2026-12-02)"
AUDIT = "r4r lens audit 2026-12-02 (docs/ego-spec.md, Reliable values for every dataset)"
VERDICTS = {
    "aria": {
        "verification": "verified",
        "verification_methods": ["upstream_code", "plumb_line_scan"],
        "error_px": 1.5,
        "references": [
            "https://github.com/GaTech-RL2/EgoVerse/blob/main/egomimic/scripts/aria_process/aria_utils.py",
            EGOVERSE_CODE,
            "https://facebookresearch.github.io/projectaria_tools/docs/tech_insights/camera_intrinsic_models",
            AUDIT,
        ],
    },
    "scale": {
        "verification": "plausible",
        "verification_methods": ["recorded_per_episode", "hand_reprojection_vs_mediapipe", "hand_self_calibration"],
        "error_px": 5.0,
        "references": [EGOVERSE_CODE, AUDIT, EGOVERSE_STORE],
        "note": "per-episode K recorded by Scale (EgoVerse zarr camera_intrinsics, ~139.5/167.5 at 512x384); "
        "hands vs MediaPipe 3-8 px median (delivered 139.7/157.8: 5.5-12 px, code 171.3/205.6: 8-19 px), "
        "free hand fit within 2 % of fx/fy; weak barrel distortion visible, not modelled (distortion 0)",
    },
    "mecka": {
        "verification": "verified",
        "verification_methods": ["upstream_code", "plumb_line_scan", "hand_self_calibration"],
        "error_px": 2.0,
        "references": [EGOVERSE_CODE, AUDIT],
    },
}


def calibration_info(devices: set[str]) -> dict:
    """The root's `camera.calibration` verdict: the device's, or per device (worst on top)."""
    if len(devices) == 1:
        return VERDICTS[next(iter(devices))]
    order = ("verified", "plausible", "suspect", "unknown")
    worst = max(devices, key=lambda d: order.index(VERDICTS[d]["verification"]))
    return {**{k: VERDICTS[worst][k] for k in ("verification", "verification_methods", "error_px", "references")},
            "verification_scope": "worst device of the root", "devices": {d: VERDICTS[d] for d in sorted(devices)}}


ROOT_DEVICES = {"aria": {"aria", "scale"}, "mecka": {"mecka"}}


def device(fx: float, fy: float) -> str:
    """The capture device of a K (nearest of the known focal pairs)."""
    return min(DEVICES, key=lambda d: np.hypot(fx - DEVICES[d][0], fy - DEVICES[d][1]))


JUMP_M, JUMP_DEG, JUMP_PAD = 0.10, 25.0, 3
FROZEN_MIN_FRAMES = 60  # matches r4r.checks.release.MIN_FROZEN
FROZEN_POS_M = 2e-4  # translation span / origin radius (m)
FROZEN_QUAT = 2e-5  # quaternion component span (matches release.py FROZEN_Q)
QA = {
    "source": "upstream: EgoVerse obs_head_pose (rldb bucket, processed_v3/<device>/<uid>.zarr), "
    "world_from_camera, wxyz, gravity z-up, metric; nearest sample = the zarr frame of the row",
    "lag_s": 0.0,
    "credits": "EgoVerse (GaTech-RL2, https://github.com/GaTech-RL2/EgoVerse, MIT): head poses and "
    "per-episode intrinsics, with attribution",
    "checks": "hands = EgoVerse world keypoints through the pose to 1e-8 m; image vs pose rotation axis "
    "0.07-0.2 deg (aria), 0.3-0.8 deg (scale; one of 7 episodes weakly correlated), mecka mostly still; lag 0",
    "jumps": f"frames within {JUMP_PAD} of a step > {JUMP_M} m or > {JUMP_DEG:.0f} deg are NaN (aria recording cuts excepted)",
}


def device_of(prefix: str) -> str:
    """The capture device of an EgoVerse zarr prefix."""
    return "mecka" if "/mecka/" in prefix else ("scale" if "/scale/" in prefix else "aria")


@functools.cache
def uid_pieces(root: Root) -> dict[int, tuple[str, int, int]]:
    """Episode -> (source uid, frame offset in it, the uid's summed length): pieces by episode_index."""
    rows = []
    for name, _, _ in _episode_files(root):
        t = pq.read_table(name, columns=["episode_index", "source/episode_uid", "length"],
                          filesystem=root.fs() if root.local is not None else filesystem())  # fmt: skip
        rows += zip(t["episode_index"].to_pylist(), t["source/episode_uid"].to_pylist(), t["length"].to_pylist())
    return pieces(rows)


def pieces(rows: list[tuple[int, str, int]]) -> dict[int, tuple[str, int, int]]:
    """(episode_index, uid, length) -> {episode_index: (uid, offset, total)}: a uid's pieces
    follow each other in episode_index order; `total` is their summed length (equal to the
    zarr's total_frames when the zarr is the one the root was made from)."""
    out: dict[int, tuple[str, int]] = {}
    seen: dict[str, int] = {}
    for index, uid, length in sorted(rows):
        out[index] = (uid, seen.get(uid, 0))
        seen[uid] = seen.get(uid, 0) + int(length)
    return {index: (uid, offset, seen[uid]) for index, (uid, offset) in out.items()}


def jumps(world_from_head: np.ndarray, exempt: np.ndarray) -> np.ndarray:
    """Frames [T] within JUMP_PAD of a step (frame j-1 -> j) over JUMP_M or JUMP_DEG; `exempt[j-1]`
    steps (recording cuts) do not count."""
    t = len(world_from_head)
    bad = np.zeros(t, bool)
    if t < 2:
        return bad
    a, b = world_from_head[:-1], world_from_head[1:]
    step = np.linalg.norm(b[:, :3, 3] - a[:, :3, 3], axis=1)
    rel = np.einsum("tji,tjk->tik", a[:, :3, :3], b[:, :3, :3])
    angle = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    with np.errstate(invalid="ignore"):
        hit = ((step > JUMP_M) | (angle > JUMP_DEG)) & ~exempt
    for j in np.flatnonzero(hit) + 1:
        bad[max(j - JUMP_PAD, 0) : j + JUMP_PAD] = True
    return bad


def frozen_head_track(pose: np.ndarray, ok: np.ndarray) -> str | None:
    """Detect frozen-at-origin or strictly constant SLAM head tracks (audit 2026-12-09: 2,871 mecka,
    133 aria/scale, 2,865 dreamzero eps stuck at [0, 0, 0] with tracked_fraction == 1.0)."""
    valid = pose[ok]
    if len(valid) < FROZEN_MIN_FRAMES:
        return None
    pos = valid[:, :3]
    pos_span = float(np.max(np.ptp(pos, axis=0)))
    max_abs_pos = float(np.max(np.abs(pos)))
    q = valid[:, 3:]
    q = np.where((q @ q[0])[:, None] < 0, -q, q)
    quat_span = float(np.max(np.ptp(q, axis=0)))
    if pos_span < FROZEN_POS_M and quat_span < FROZEN_QUAT:
        where = "at origin [0,0,0]" if max_abs_pos < FROZEN_POS_M else "constant pose"
        return (
            f"frozen SLAM {where} for {len(valid)}/{len(pose)} frames "
            f"(pos_span={pos_span:.1e} m, quat_span={quat_span:.1e})"
        )
    if max_abs_pos < FROZEN_POS_M:
        return (
            f"frozen SLAM stuck at origin [0,0,0] for {len(valid)}/{len(pose)} frames "
            f"(max_abs_pos={max_abs_pos:.1e} m, quat_span={quat_span:.1e})"
        )
    return None


def head_track(record: dict, offset: int, length: int) -> tuple[np.ndarray, dict]:
    """world_from_head [length, 4, 4] of rows offset.. of a fetched record (NaN: untracked/jump/frozen)."""
    head = record["head"][offset : offset + length]
    assert len(head) == length, (record["uid"], offset, length, len(record["head"]))
    ok = np.isfinite(head).all(1) & (np.abs(head).sum(1) > 0) & (np.abs(head[:, :3]).max(1) < 1e6)
    pose = np.where(ok[:, None], head, np.nan)
    world_from_head = from_pose7(pose, "wxyz")
    cuts = np.zeros(max(length - 1, 0), bool)
    for c in record.get("cuts") or []:
        if 0 <= c - offset < length - 1:
            cuts[c - offset] = True
    frozen_reason = frozen_head_track(pose, ok)
    if frozen_reason is not None:
        world_from_head[:] = np.nan
        return world_from_head, {
            "tracked_source": 0.0,
            "jump_frames": 0,
            "cuts": int(cuts.sum()),
            "frozen_slam": True,
            "frozen_reason": frozen_reason,
        }
    bad = jumps(world_from_head, cuts)
    world_from_head[bad] = np.nan
    return world_from_head, {"tracked_source": float(ok.mean()), "jump_frames": int(bad.sum()),
                             "cuts": int(cuts.sum())}  # fmt: skip


def recorded_lens(record: dict, width: int, height: int, dev: str) -> np.ndarray | None:
    """`[fx fy cx cy]` of the record's K at the delivered raster (Aria: the exact render K)."""
    if record.get("k") is None or not record.get("width"):
        return None
    fx, fy, cx, cy = record["k"]
    s = width / record["width"]
    assert abs(record["height"] * s - height) < 1, (record["width"], record["height"], width, height)
    if dev == "aria" and abs(fx - 266.50860444) < 1e-3:
        return np.array(ARIA_LENS)
    return np.array([fx * s, fy * s, (cx + 0.5) * s - 0.5, (cy + 0.5) * s - 0.5])


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of an egoverse root (aria or mecka)."""
    meta = episode_meta(root, episode)
    rows = episode_rows(root, episode, hand_pose.COLUMNS)
    lens, lens_notes = hand_pose.lens(rows)
    t = len(rows)
    found = device(lens.fx, lens.fy)
    uid, offset, expected = uid_pieces(root)[episode]
    assert uid == str(meta.get("source/episode_uid")), (uid, meta.get("source/episode_uid"))
    record = egoverse_store.lookup(uid)
    world_from_head = np.full((t, 4, 4), np.nan)
    source = "recorded"
    pose_notes: dict = {}
    if record is not None and record["total_frames"] != expected:
        # 48 Aria zarrs were reprocessed after the root was made (frame counts differ by -46..+79):
        # rows and zarr frames no longer correspond, so no pose (the recorded K still applies)
        pose_notes["pose"] = (f"none: EgoVerse zarr {record['prefix']} has {record['total_frames']} frames, "
                              f"this source episode {expected} (reprocessed upstream; frames not aligned)")  # fmt: skip
        dev = device_of(record["prefix"])
        k = recorded_lens(record, lens.width, lens.height, dev)
        if k is not None:
            lens_notes["delivered_k"] = [lens.fx, lens.fy, lens.cx, lens.cy]
            lens = lens.with_vector(np.array([*k, 0.0, 0.0, 0.0]))
            source = "upstream" if dev == "aria" else "recorded"
        if dev != found:
            pose_notes["device_corrected"] = dev
        found = dev
        record = None
    elif record is not None:
        if device_of(record["prefix"]) != found:
            pose_notes["device_corrected"] = device_of(record["prefix"])
            pose_notes["device_corrected_reason"] = (
                f"delivered K looks like the {found} device, but EgoVerse stores the episode under "
                f"{record['prefix'].rsplit('/', 1)[0]} with that device's recorded K"
            )
        found = device_of(record["prefix"])
        track_notes: dict
        world_from_head, track_notes = head_track(record, offset, t)
        pose_notes |= track_notes
        k = recorded_lens(record, lens.width, lens.height, found)
        if k is not None:
            lens_notes["delivered_k"] = [lens.fx, lens.fy, lens.cx, lens.cy]
            lens = lens.with_vector(np.array([*k, 0.0, 0.0, 0.0]))
        source = "upstream" if found == "aria" else "recorded"
        pose_desc = (
            f"none: {track_notes['frozen_reason']}"
            if track_notes.get("frozen_slam")
            else "EgoVerse obs_head_pose (world_from_camera, wxyz, z-up)"
        )
        pose_notes |= {"egoverse_prefix": record["prefix"], "frame_offset": offset, "lag_s": 0.0,
                       "pose": pose_desc}  # fmt: skip
    elif found == "aria" and "delivered_k" not in lens_notes:
        lens_notes["delivered_k"] = [lens.fx, lens.fy, lens.cx, lens.cy]
        lens = lens.with_vector(np.array([*ARIA_LENS, 0.0, 0.0, 0.0]))
        source = "upstream"
    name = root.root.rsplit("/", 1)[-1]
    return EgoEpisode(
        dataset=f"egoverse-{name}",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_head,
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=True,
        metric=True,
        cameras=(
            Camera(
                key=KEY,
                lens=lens,
                source=source,
                head_from_camera=np.eye(4),
                calibration_info=calibration_info(ROOT_DEVICES.get(name, {found})),
                role="ego",
            ),
        ),
        hands=hand_pose.hands(rows),
        hand_source="publisher:observation.hand_pose camera frame, wrist + 5 tips",
        notes={
            "device": found,
            "upstream_episode_uid": uid,
            "pose": "none in the EgoVerse store",
            **pose_notes,
            **lens_notes,
            "base_qa": QA,
        },
    )
