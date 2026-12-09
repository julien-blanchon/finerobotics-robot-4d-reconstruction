"""AXIS ego-human-native: head-worn 1080p camera with VIO head pose and 21-joint world hands (reports/g3.md).

- Root: `observation.state` [717]; [0:7] head `x y z qx qy qz qw` = camera→world, OpenCV axes (the
  only reading of six that lands the hands); [7:301] per hand (left, right) 21 joints in OpenPose
  order × `x y z qx qy qz qw`, world frame, metres. World: the VIO frame, y down (camera y averages
  +y on level views), so up = −y. `publisher.ts` is ns from the upstream recording's start: a root
  episode is the 14,400-frame (8 min) chunk `round(ts₀ / 480 s)` of one upstream recording.
- Upstream `axisrobotics/axis-ego-samples/sample-100h-lerobot/<cat>/<scene>/<rec>/` (275 recordings,
  one parquet each): `observation.slam.pose` (= the root head, bit for bit) and
  `observation.slam.tracking_ok` (dropped by the root), and in `meta/info.json` a per-recording
  `camera_parameters` K at 1920×1080 with zero distortion: Fx = Fy = 780 (157 recordings) or 900
  (114) or a few non-round values, always Cx = 960, Cy = 540, identity extrinsic. The round values
  are nominal device settings, not a calibration.
- The recording of a root episode is found by its head trajectory: the recording whose slam pose
  at rows `[chunk · 14400, … + T)` equals the root head (`upstream_index` reads the 275 slam
  columns once, ~470 MB). Frames with `tracking_ok` false get a NaN pose.
- Time: the delivered video is not row-aligned. Video frame f of the chunk starting at upstream
  row `start` shows upstream row `round((start + f) · 1000/1001)` (a 30 vs 30000/1001 fps mix-up
  in the conversion; the upstream mp4 itself has one frame per row). Measured with MediaPipe lag
  scans on four windows of each episode: chunk 2 (ep 400) −29, −33, −37, −41 frames vs −31,
  −34, −38, −41 predicted; chunk 0 (ep 2) 0 to −13 drifting, as predicted. Each video frame
  takes that row (never interpolated); frames whose row is before the chunk (the first
  `start/1001` frames) have no sample and are NaN.
"""

from __future__ import annotations

import functools
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import apply, from_pose7, invert
from r4r.ego.hands import hand_valid, unify
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, column, episode_rows, filesystem, info

UPSTREAM = "axisrobotics/axis-ego-samples"
UPSTREAM_REVISION = "1e363058410ae4564518a966f9d17783afd057d0"
PREFIX = "sample-100h-lerobot"
KEY = "top_head"
CHUNK_FRAMES = 14_400
CHUNK_NS = 480e9
MATCH_TOLERANCE = 1e-4
SOURCE_SIZE = (1920, 1080)
HANDS = slice(7, 301)
# Video frame f of a chunk shows upstream row round((start + f) * VIDEO_RATE)
VIDEO_RATE = 1000 / 1001


@dataclass(frozen=True, slots=True)
class Recording:
    """An upstream recording: its folder, K (1920×1080) and slam track."""

    path: str
    k: tuple[float, float, float, float]
    slam: np.ndarray  # [N, 7]
    tracking_ok: np.ndarray  # [N]


@functools.cache
def upstream_index(revision: str = UPSTREAM_REVISION) -> tuple[Recording, ...]:
    """Every upstream recording with its K and slam track (one column read each)."""
    base = f"datasets/{UPSTREAM}@{revision}/{PREFIX}"
    folders = sorted(
        {
            p.rsplit("/meta/info.json", 1)[0]
            for p in filesystem().glob(f"{base}/*/*/*/meta/info.json")
        }
    )

    def read(folder: str) -> Recording:
        with filesystem().open(f"{folder}/meta/info.json") as handle:
            k = json.load(handle)["camera_parameters"]["0"]["intrinsic_top_head_rgb"]
        assert not any(k[c] for c in ("k1", "k2", "k3", "k4")), k
        tables = [
            pq.read_table(
                name,
                columns=["observation.slam.pose", "observation.slam.tracking_ok"],
                filesystem=filesystem(),
            )
            for name in sorted(filesystem().glob(f"{folder}/data/chunk-*/*.parquet"))
        ]
        slam = np.concatenate(
            [np.stack(t["observation.slam.pose"].to_numpy(zero_copy_only=False)) for t in tables]
        )
        ok = np.concatenate([t["observation.slam.tracking_ok"].to_numpy() for t in tables])
        return Recording(
            path=folder.split(f"{base}/", 1)[1],
            k=(k["Fx"], k["Fy"], k["Cx"], k["Cy"]),
            slam=slam.astype(np.float32),
            tracking_ok=ok.astype(bool),
        )

    with ThreadPoolExecutor(4) as pool:
        return tuple(pool.map(read, folders))


def match(head: np.ndarray, ts0_ns: float) -> tuple[Recording, int, float]:
    """The upstream recording and start row of a root episode's head track, and the max difference."""
    start = round(ts0_ns / CHUNK_NS) * CHUNK_FRAMES
    best, best_diff = None, np.inf
    for recording in upstream_index():
        if len(recording.slam) < start + len(head):
            continue
        diff = float(np.nanmax(np.abs(recording.slam[start : start + len(head)] - head)))
        if diff < best_diff:
            best, best_diff = recording, diff
    assert best is not None and best_diff < MATCH_TOLERANCE, best_diff
    return best, start, best_diff


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of the AXIS ego-human-native root."""
    rows = episode_rows(root, episode, ["observation.state", "publisher.ts"])
    state = column(rows, "observation.state", 717)
    t = len(rows)
    recording, start, diff = match(
        state[:, :7].astype(np.float32), float(rows["publisher.ts"].iloc[0])
    )
    tracking = recording.tracking_ok[start : start + t]
    pick = video_rows(start, t)
    sampled = pick >= 0
    state = np.where(sampled[:, None], state[np.maximum(pick, 0)], np.nan)
    tracking = sampled & tracking[np.maximum(pick, 0)]
    head = state[:, :7]
    world_from_head = from_pose7(head)
    world_from_head[~tracking] = np.nan

    height, width = info(root)["features"][f"observation.images.{KEY}"]["shape"][:2]
    fx, fy, cx, cy = recording.k
    lens = Lens(
        model="pinhole",
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        coeffs=(0.0, 0.0, 0.0),
        width=SOURCE_SIZE[0],
        height=SOURCE_SIZE[1],
    ).mapped(PixelMap.resize(*SOURCE_SIZE, width, height), width, height)

    world = state[:, HANDS].reshape(t, 2, 21, 7)[..., :3]
    joints = apply(invert(from_pose7(head))[:, None], world)
    present = np.ones((t, 2, 21), bool)
    valid = hand_valid(np.repeat(sampled[:, None], 2, 1), joints, present)
    return EgoEpisode(
        dataset="axis-ego-human-native",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_head,
        world_up=np.array([0.0, -1.0, 0.0]),
        gravity_aligned=True,
        metric=True,
        cameras=(Camera(key=KEY, lens=lens, source="upstream", head_from_camera=np.eye(4), mount="dynamic"),),
        hands=unify(joints, present, valid, None),
        hand_source="publisher:observation.state 21 OpenPose joints, world (VIO) frame",
        notes={
            "upstream_recording": recording.path,
            "upstream_start_row": start,
            "head_vs_upstream_slam_max": diff,
            "upstream_K_1080p": list(recording.k),
            "lens": "upstream nominal K (round device setting, zero distortion), not a calibration",
            "tracking_ok": float(tracking.mean()),
            "video_time": {
                "model": "row = round((start + f) * 1000/1001)",
                "offset_frames": [int(pick[0]), int(pick[-1] - (t - 1))],
                "frames_without_sample": int((~sampled).sum()),
            },
        },
    )


def video_rows(start: int, length: int) -> np.ndarray:
    """Local row shown by each of an episode's `length` video frames (-1: before the chunk)."""
    rows = np.round((start + np.arange(length)) * VIDEO_RATE).astype(int) - start
    return np.where(rows >= 0, rows, -1)
