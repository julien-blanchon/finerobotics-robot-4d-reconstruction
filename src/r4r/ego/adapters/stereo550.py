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
  `calibration.json`; fitted from 5-point image rotations (essential matrix + Sampson refinement,
  translation-robust) vs the raw gyro over many episodes per device, each at its own lag).
  The IMU-vs-video lag varies per session/episode (0 to 5+ frames on one device): it is fitted per
  episode from the optical-axis roll of the inner video frames (LK tracks) against the gyro's
  (`imu.video_lag`), unmeasurable: the device's median lag, flagged. Earlier table (2026-12-02):
  LK-homography Kabsch image rotations put a spurious ~10° x tilt in every device's mount and one
  lag per device; the orientation then disagreed with the video by 2x (orient-scale report).
  No position (stereo VO from the upstream right eye would give one: not done). Hands: none.
"""

from __future__ import annotations

import functools
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego import imu
from r4r.ego.hands import none
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, cdn_open, episode_meta, episode_rows, filesystem, frame_window, info

UPSTREAM = "fpvlabs/stereo-550"
KEY = "ego"


WARMUP_S = 3.0  # IMU seconds before the episode for the filter to settle
MAX_GAP_S = 0.02
# camera_from_imu per device (rows: camera axes in the IMU frame) from 5-point image rotations vs the raw gyro,
# each episode at its own lag (2026-12-04, 64 episodes, 40 sessions, all 13 devices; scripts and fits in
# /tmp/blanchon1/ego/tmp/fix2/{scripts/fit550.py,s550/fit.json}). Per device the fits scatter 0.5-3 deg (stera010 6.9)
# around the fleet's 0.77 deg, the per-session spread: held out per session, a per-device mount is no better than
# the fleet one (median rel 0.220 vs 0.218), so every device carries the fleet mount; `lag_frames` is the device's
# median per-episode lag, the fallback when an episode's lag is not measurable.
FLEET_CAMERA_FROM_IMU = [[0.99999, 0.0047, -0.00143], [-0.00472, 0.99991, -0.01239], [0.00137, 0.01239, 0.99992]]
CAMERA_FROM_IMU: dict[str, dict] = {
    "stera001": {"camera_from_imu": FLEET_CAMERA_FROM_IMU, "lag_frames": 0.0, "fit_episodes": 6, "device_fit_rotvec_deg": [1.08, -0.19, -1.34]},
    "stera002": {"camera_from_imu": FLEET_CAMERA_FROM_IMU, "lag_frames": 0.0, "fit_episodes": 5, "device_fit_rotvec_deg": [2.49, -0.4, -0.56]},
    "stera003": {"camera_from_imu": FLEET_CAMERA_FROM_IMU, "lag_frames": 1.0, "fit_episodes": 6, "device_fit_rotvec_deg": [1.52, 0.31, -1.24]},
    "stera004": {"camera_from_imu": FLEET_CAMERA_FROM_IMU, "lag_frames": 1.0, "fit_episodes": 4, "device_fit_rotvec_deg": [-1.65, 0.2, 0.81]},
    "stera005": {"camera_from_imu": FLEET_CAMERA_FROM_IMU, "lag_frames": 0.62, "fit_episodes": 6, "device_fit_rotvec_deg": [2.1, -2.51, -0.17]},
    "stera006": {"camera_from_imu": FLEET_CAMERA_FROM_IMU, "lag_frames": 0.0, "fit_episodes": 3, "device_fit_rotvec_deg": [-1.68, 0.82, -1.71]},
    "stera007": {"camera_from_imu": FLEET_CAMERA_FROM_IMU, "lag_frames": 0.0, "fit_episodes": 5, "device_fit_rotvec_deg": [2.03, 0.16, -0.39]},
    "stera008": {"camera_from_imu": FLEET_CAMERA_FROM_IMU, "lag_frames": 0.12, "fit_episodes": 4, "device_fit_rotvec_deg": [2.19, 1.45, -0.17]},
    "stera009": {"camera_from_imu": FLEET_CAMERA_FROM_IMU, "lag_frames": 0.25, "fit_episodes": 5, "device_fit_rotvec_deg": [2.02, 0.03, -1.86]},
    "stera010": {"camera_from_imu": FLEET_CAMERA_FROM_IMU, "lag_frames": 0.25, "fit_episodes": 6, "device_fit_rotvec_deg": [-1.31, 2.57, 6.31]},
    "stera011": {"camera_from_imu": FLEET_CAMERA_FROM_IMU, "lag_frames": 0.25, "fit_episodes": 5, "device_fit_rotvec_deg": [0.53, 0.33, 0.36]},
    "stera012": {"camera_from_imu": FLEET_CAMERA_FROM_IMU, "lag_frames": 0.62, "fit_episodes": 6, "device_fit_rotvec_deg": [-0.2, -0.38, -0.27]},
    "stera013": {"camera_from_imu": FLEET_CAMERA_FROM_IMU, "lag_frames": 0.0, "fit_episodes": 3, "device_fit_rotvec_deg": [1.77, -0.09, -1.93]},
}  # fmt: skip
MOUNT_INFO = ("fleet mount for every device (rotation vector [0.71, -0.08, -0.27] deg): 5-point image rotations vs the raw gyro on 64 episodes of all 13 devices, each at its own lag; per-device fits scatter within the per-session spread")
MOUNT_TABLE = {d: {"camera_from_imu": v["camera_from_imu"], "lag_frames_fallback": v["lag_frames"]} for d, v in CAMERA_FROM_IMU.items()}


@functools.lru_cache(maxsize=4)
def session_imu(path: str, revision: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Times (s, video clock), specific force [N, 3] and angular rate [N, 3] of a session (None: no IMU)."""
    session = path.rsplit("/", 1)[-1]
    name = f"datasets/{UPSTREAM}@{revision}/{path}/imu/{session}/imu_synced.csv"
    try:
        with cdn_open(name) as handle:
            table = pd.read_csv(io.BytesIO(handle.read()))
    except FileNotFoundError:
        return None
    table = table.sort_values("timestamp_ns", kind="stable")
    t = table["timestamp_ns"].to_numpy(float) * 1e-9
    return t, table[["ax", "ay", "az"]].to_numpy(float), table[["gx", "gy", "gz"]].to_numpy(float)


VERIFICATION = ("plausible, not verified: against 5-point image rotations the orientation's residual is above "
                "ground-truth level (pose/cycle 1.30 vs 0.58-0.89 on GT roots; held-out median rel 0.218 = the per-clip "
                "mount+lag optimum, 2026-12-04): use as a weak orientation prior")
LAGS = range(-12, 13)  # frames searched for the IMU-vs-video lag (seen: -0.5 to +5.25)
LAG_WINDOW = 600  # inner video frames (middle of the episode) for the lag fit


def head_attitude(
    path: str, revision: str, device: str, times: np.ndarray, images=None, lens: Lens | None = None,  # noqa: ANN001
    fps: float = 30.0,
) -> tuple[np.ndarray, dict]:  # fmt: skip
    """`world_from_camera` [T, 3, 3] at frame times (s, video clock) and the orientation record.
    `images()` returns the decoded inner frames (index -> RGB) for the per-episode lag fit."""
    record = {"source": "imu", "sensor": "session IMU (imu_synced.csv, 6-axis ~180 Hz)",
              "yaw": "relative: the head forward at the first frame (gyro integration, no magnetometer)",
              "position": "unknown (NaN)", "camera_from_imu": MOUNT_INFO, "camera_from_imu_per_device": MOUNT_TABLE,
              "filter": f"Mahony kp 1.0, {WARMUP_S:.0f} s warm-up", "rate": "~180 Hz (upstream session IMU)",
              "verification": VERIFICATION,
              "lag_method": f"per episode: optical-axis roll of <= {LAG_WINDOW} inner video frames (LK tracks, pairs 6 "
                            f"frames apart every 4) vs the gyro's, correlation peak over {LAGS.start}..{LAGS.stop - 1} "
                            "frames (parabolic sub-frame); not measured: the device's median lag, flagged"}  # fmt: skip
    out = np.full((len(times), 3, 3), np.nan)
    data = session_imu(path, revision)
    if data is None:
        return out, record | {"error": "no IMU in this session upstream"}
    if device not in CAMERA_FROM_IMU:
        return out, record | {"error": f"no camera_from_imu for device {device}"}
    fit = CAMERA_FROM_IMU[device]
    t, force, gyro = data
    window = (t >= times[0] - WARMUP_S) & (t <= times[-1] + 0.5)
    if window.sum() < 20 or t[window][-1] < times[0]:
        return out, record | {"error": "the IMU does not cover the episode"}
    camera_from_imu = np.asarray(fit["camera_from_imu"])
    lag = {"lag": None}
    if images is not None and lens is not None:
        frames = images()
        if len(frames) > 60:
            roll = imu.rate_roll(t[window], gyro[window] @ camera_from_imu.T, times, fps)
            lag = imu.video_lag(frames, lens, roll, gap=6, step=4, lags=LAGS)
    lag_frames = float(fit["lag_frames"]) if lag["lag"] is None else float(lag["lag"])
    lag_s = lag_frames / fps
    world_from_imu = imu.mahony(t[window], force[window], gyro[window])
    index, near = imu.nearest(t[window], times + lag_s, MAX_GAP_S)
    out[near] = world_from_imu[index[near]] @ camera_from_imu.T
    return out, record | {"lag_s": lag_s, "lag_fit": lag,
                          **({"lag_flag": f"not measured: the device's median lag {fit['lag_frames']} frames applied"}
                             if lag["lag"] is None else {})}  # fmt: skip


FIELD = 0.8  # the KB4 is fitted inside this fraction of the radtan's fold radius
LENS_REFERENCES = ["upstream <user>/<session>/calibration.json (chessboard radtan, left eye)",
                   "https://arxiv.org/abs/2608.08285 (Ego-OSCAR, ~105 deg horizontal field of view)",
                   "/tmp/blanchon1/ego/reports/lens-audit.md (2026-12-02: the pinhole k1 k2 k3 copy folds)"]  # fmt: skip


@functools.lru_cache(maxsize=64)
def _kb4(params: tuple, width: int, height: int) -> tuple[Lens, dict]:
    from dataclasses import replace

    from r4r.ego.lens import _levenberg_marquardt

    radtan = Lens(model="radtan", fx=params[0], fy=params[1], cx=params[2], cy=params[3],
                  coeffs=params[4:], width=width, height=height)  # fmt: skip
    k1, k2, _, _, k3 = params[4:]
    ru = np.linspace(0, 3, 30001)
    rd = ru * (1 + k1 * ru**2 + k2 * ru**4 + k3 * ru**6)
    fall = np.flatnonzero(np.diff(rd) <= 0)
    fold = float(rd[fall[0]]) if len(fall) else float(rd[-1])
    ys, xs = np.mgrid[0:height:2, 0:width:2]
    pixels = np.stack([xs.ravel(), ys.ravel()], 1).astype(float)
    radius = np.hypot((pixels[:, 0] - radtan.cx) / radtan.fx, (pixels[:, 1] - radtan.cy) / radtan.fy)
    rays, valid = radtan.unproject(pixels)
    inside = valid & (radius <= FIELD * fold)
    base = Lens(model="kb4", fx=radtan.fx, fy=radtan.fy, cx=radtan.cx, cy=radtan.cy, coeffs=(0.0,) * 4,
                width=width, height=height)  # fmt: skip

    def make(v: np.ndarray) -> Lens:
        return replace(base, fx=v[0], fy=v[1], cx=v[2], cy=v[3], coeffs=(v[4], v[5], 0.0, 0.0))

    def residual(v: np.ndarray) -> np.ndarray:
        uv, ok = make(v).project(rays[inside])
        return np.where(ok[:, None], uv - pixels[inside], 1e3).ravel()

    vector = _levenberg_marquardt(residual, np.r_[radtan.fx, radtan.fy, radtan.cx, radtan.cy, 0.0, 0.0])
    kb4 = make(vector)
    error = np.linalg.norm(residual(vector).reshape(-1, 2), axis=1)
    back, ok = kb4.unproject(pixels)
    theta = np.linspace(0, np.radians(85), 1000)
    r = theta * (1 + kb4.coeffs[0] * theta**2 + kb4.coeffs[1] * theta**4)
    angle = np.degrees(np.arccos(np.clip(back[:, 2], -1, 1)))
    hfov = 0.0
    for x in (kb4.cx / kb4.fx, (width - 1 - kb4.cx) / kb4.fx):  # θ at the left and right edges
        hfov += float(np.degrees(theta[np.searchsorted(r, x)])) if x < r[-1] else float("nan")
    check = {
        "publisher": {"model": "radtan", "params": list(params), "width": width, "height": height},
        "spec_form": "kb4 k1 k2 (k3 = k4 = 0), fitted to the radtan's rays inside "
                     f"{FIELD:.0%} of its fold radius; the radtan has no ray past the fold",
        "fold_radius_px": round(fold * radtan.fx, 1),
        "fit_field_radius_px": round(FIELD * fold * radtan.fx, 1),
        "fit_max_px": round(float(error.max()), 3),
        "fit_median_px": round(float(np.median(error)), 3),
        "every_pixel_has_a_ray": bool(ok.all()),
        "monotonic_to_deg": 85 if bool(np.all(np.diff(r) > 0)) else None,
        "hfov_deg": round(hfov, 1),
        "corner_deg": round(float(np.nanmax(angle)), 1),
        "verification": "plausible",
        "verification_methods": ["upstream chessboard calibration inside its field (fit residual)",
                                 "monotonic extrapolation to the corners; edge field of view vs the device's ~105 deg"],  # fmt: skip
        "error_px": round(float(error.max()), 2),
        "error_note": "inside the calibrated field; beyond it the lens is extrapolated (unverified)",
        "references": LENS_REFERENCES,
    }  # fmt: skip
    return kb4, check


def kb4_lens(radtan: Lens) -> tuple[Lens, dict]:
    """The spec KB4 of the upstream radtan (delivered pixels) and its check record."""
    return _kb4((radtan.fx, radtan.fy, radtan.cx, radtan.cy, *radtan.coeffs), radtan.width, radtan.height)


SESSIONS_FILE = Path(__file__).parent / "data" / "stereo550_sessions.json"


@functools.cache
def sessions(revision: str) -> dict[str, str]:
    """Upstream folder `<user>/<session>` of each session id (`data/stereo550_sessions.json` for
    its revision: no Hub listing per process; else listed, 26 API calls)."""
    saved = json.loads(SESSIONS_FILE.read_text()) if SESSIONS_FILE.exists() else {}
    if saved.get("revision") == revision:
        return saved["sessions"]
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
    with cdn_open(f"datasets/{UPSTREAM}@{revision}/{path}/calibration.json") as handle:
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
    spec, check = kb4_lens(lens)
    t = int(meta["length"])
    rows = episode_rows(root, episode, ["publisher.observation.source_timestamp_ns"])
    times = rows["publisher.observation.source_timestamp_ns"].to_numpy(float) * 1e-9
    device = str(cal.get("device") or session.split("_")[0])
    n = len(times)
    first, last = max(1, n // 2 - LAG_WINDOW // 2), min(n - 2, n // 2 + LAG_WINDOW // 2)  # inner frames only
    world_from_camera, orientation = head_attitude(
        sessions(revision)[session], revision, device, times,
        images=lambda: frame_window(root, episode, KEY, first, last), lens=spec, fps=float(info(root)["fps"]),
    )  # fmt: skip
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
        cameras=(Camera(key=KEY, lens=spec, source="upstream", head_from_camera=np.eye(4), calibration_info=check),),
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
