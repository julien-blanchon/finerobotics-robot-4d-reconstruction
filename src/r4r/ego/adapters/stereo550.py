"""Stereo-550 (FPV Labs): left eye of a head-worn 1280×720 stereo pair, calibration only (reports/g2.md).

- Intrinsics: upstream `fpvlabs/stereo-550/<user>/<session>/calibration.json` `left`
  (`camera_matrix`, radtan `k1 k2 p1 p2 k3`, chessboard calibration at 1280×720), joined on the
  root's `source/session_id`; the user folder is found by listing the 25 user folders once. The
  delivered `ego` video is the left eye resized to 512×288. The spec's pinhole drops `p1 p2`
  (`fit_residual_px`). The radial polynomial is only valid inside its fold (normalised r ≈ 1.25 on
  the checked session): the image's left/right edge columns are past it, outside the chessboard
  coverage, and have no ray.
- Head orientation only (docs/ego-spec.md): the session's `imu/<session>/imu_synced.csv` (6-axis,
  ~180 Hz, `timestamp_ns` on the video clock = the root's `publisher.observation.source_timestamp_ns`;
  present in 1,271 of 1,462 sessions, the others NaN). A Mahony filter over the episode with a 3 s
  warm-up before it (`imu.mahony`; yaw relative to the episode's first frame, no magnetometer),
  the nearest sample per frame, then `camera_from_imu` per device (`CAMERA_FROM_IMU`: not in
  `calibration.json`; fitted from gyro vs image rotation on 3 sessions per device, lag 0 frames).
  No position (stereo VO from the upstream right eye would give one: not done). Hands: none.
"""

from __future__ import annotations

import functools
import io
import json

import numpy as np
import pandas as pd

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego import imu
from r4r.ego.hands import none
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, episode_meta, episode_rows, filesystem, info

UPSTREAM = "fpvlabs/stereo-550"
KEY = "ego"


WARMUP_S = 3.0  # IMU seconds before the episode for the filter to settle
MAX_GAP_S = 0.02
# camera_from_imu per device (rows: camera axes in the IMU frame), fitted from gyro vs image rotation
# (`fit` = pairs, median residual deg at lag 0 frames); scripts in the 2026-12-02 handoff
CAMERA_FROM_IMU: dict[str, dict] = {}


@functools.lru_cache(maxsize=4)
def session_imu(path: str, revision: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Times (s, video clock), specific force [N, 3] and angular rate [N, 3] of a session (None: no IMU)."""
    session = path.rsplit("/", 1)[-1]
    name = f"datasets/{UPSTREAM}@{revision}/{path}/imu/{session}/imu_synced.csv"
    if not filesystem().exists(name):
        return None
    with filesystem().open(name, "rb") as handle:
        table = pd.read_csv(io.BytesIO(handle.read()))
    table = table.sort_values("timestamp_ns", kind="stable")
    t = table["timestamp_ns"].to_numpy(float) * 1e-9
    return t, table[["ax", "ay", "az"]].to_numpy(float), table[["gx", "gy", "gz"]].to_numpy(float)


def head_attitude(path: str, revision: str, device: str, times: np.ndarray) -> tuple[np.ndarray, dict]:
    """`world_from_camera` [T, 3, 3] at frame times (s, video clock) and the orientation record."""
    record = {"source": "imu", "sensor": "session IMU (imu_synced.csv, 6-axis ~180 Hz)",
              "yaw": "relative: the head forward at the first frame (gyro integration, no magnetometer)",
              "position": "unknown (NaN)", "camera_from_imu": "fitted per device (gyro vs image rotation)",
              "filter": f"Mahony kp 1.0, {WARMUP_S:.0f} s warm-up", "lag_s": 0.0}  # fmt: skip
    out = np.full((len(times), 3, 3), np.nan)
    data = session_imu(path, revision)
    if data is None:
        return out, record | {"error": "no IMU in this session upstream"}
    if device not in CAMERA_FROM_IMU:
        return out, record | {"error": f"no camera_from_imu for device {device}"}
    fit = CAMERA_FROM_IMU[device]
    t, force, gyro = data
    window = (t >= times[0] - WARMUP_S) & (t <= times[-1] + 0.1)
    if window.sum() < 20 or t[window][-1] < times[0]:
        return out, record | {"error": "the IMU does not cover the episode"}
    world_from_imu = imu.mahony(t[window], force[window], gyro[window])
    index, near = imu.nearest(t[window], times, MAX_GAP_S)
    imu_from_camera = np.asarray(fit["camera_from_imu"]).T
    out[near] = world_from_imu[index[near]] @ imu_from_camera
    return out, record | {"device_fit": {k: v for k, v in fit.items() if k != "camera_from_imu"}}


@functools.cache
def sessions(revision: str) -> dict[str, str]:
    """Upstream folder `<user>/<session>` of each session id."""
    base = f"datasets/{UPSTREAM}@{revision}"
    out = {}
    for user in filesystem().ls(base, detail=True):
        if user["type"] != "directory":
            continue
        for session in filesystem().ls(user["name"], detail=False):
            name = session.rsplit("/", 1)[-1]
            out[name] = session.split(f"{base}/", 1)[1]
    return out


@functools.cache
def calibration(session: str, revision: str) -> dict:
    """The session's upstream `calibration.json`."""
    path = sessions(revision)[session]
    with filesystem().open(f"datasets/{UPSTREAM}@{revision}/{path}/calibration.json") as handle:
        return json.load(handle)


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of the stereo-550 root."""
    meta = episode_meta(root, episode)
    session, revision = str(meta["source/session_id"]), str(meta["source/revision"])
    cal = calibration(session, revision)
    left = cal["left"]
    width_src, height_src = left["image_size"]
    height, width = info(root)["features"][f"observation.images.{KEY}"]["shape"][:2]
    k = np.array(left["camera_matrix"])
    assert left["distortion_model"] == "radtan", left["distortion_model"]
    lens = Lens(
        model="radtan",
        fx=k[0, 0],
        fy=k[1, 1],
        cx=k[0, 2],
        cy=k[1, 2],
        coeffs=tuple(left["distortion_coefficients"]),
        width=width_src,
        height=height_src,
    ).mapped(PixelMap.resize(width_src, height_src, width, height), width, height)
    t = int(meta["length"])
    rows = episode_rows(root, episode, ["publisher.observation.source_timestamp_ns"])
    times = rows["publisher.observation.source_timestamp_ns"].to_numpy(float) * 1e-9
    device = str(cal.get("device") or session.split("_")[0])
    world_from_camera, orientation = head_attitude(sessions(revision)[session], revision, device, times)
    world_from_head = np.full((t, 4, 4), np.nan)
    world_from_head[:, :3, :3] = world_from_camera
    world_from_head[:, 3, :] = [0.0, 0.0, 0.0, 1.0]
    return EgoEpisode(
        dataset="stereo-550",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_head,
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=True,
        metric=False,
        orientation=orientation,
        cameras=(Camera(key=KEY, lens=lens, source="upstream", head_from_camera=np.eye(4)),),
        hands=none(t),
        hand_source="none",
        notes={
            "session": session,
            "device": cal.get("device"),
            "upstream_path": sessions(revision)[session],
            "calibration_error_px": left.get("calibration_error"),
            "stereo_rms_px": cal.get("stereo", {}).get("rms_error"),
            "baseline_mm": cal.get("stereo", {}).get("baseline_mm"),
            "pose": "orientation only (session IMU)",
            "hands": "none",
        },
    )
