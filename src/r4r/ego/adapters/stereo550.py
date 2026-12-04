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
from pathlib import Path

import numpy as np
import pandas as pd

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego import imu
from r4r.ego.hands import none
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, cdn_open, episode_meta, episode_rows, filesystem, info

UPSTREAM = "fpvlabs/stereo-550"
KEY = "ego"


WARMUP_S = 3.0  # IMU seconds before the episode for the filter to settle
MAX_GAP_S = 0.02
# camera_from_imu per device (rows: camera axes in the IMU frame), fitted from gyro vs image rotation
# (`fit` = pairs, median residual deg at lag 0 frames); scripts in the 2026-12-02 handoff
CAMERA_FROM_IMU: dict[str, dict] = {
    "stera001": {"camera_from_imu": [[0.99972, -0.02363, 0.00286], [0.0228, 0.98524, 0.16963], [-0.00683, -0.16952, 0.9855]], "lag_frames": -0.13, "pairs": 3247, "median_residual_deg": 0.646, "sessions": ["stera001_lewpd13hn2ib", "stera001_cxfn86v6tsey", "stera001_5tb2d0gdz582"]},
    "stera002": {"camera_from_imu": [[0.99955, -0.02565, -0.01531], [0.02704, 0.99471, 0.09908], [0.01269, -0.09945, 0.99496]], "lag_frames": -0.05, "pairs": 3231, "median_residual_deg": 0.741, "sessions": ["stera002_jhubzmwqpts8", "stera002_c1gaiu0roqas_c4baaa", "stera002_ivpxxd7bq2rr"]},
    "stera003": {"camera_from_imu": [[0.99974, -0.01972, 0.01156], [0.01732, 0.98354, 0.17987], [-0.01492, -0.17963, 0.98362]], "lag_frames": 0.72, "pairs": 2774, "median_residual_deg": 1.25, "sessions": ["stera003_q0cin5v2pjo0", "stera003_f89o2pt2vun4", "stera003_ujkozjci6ugt"]},
    "stera004": {"camera_from_imu": [[0.99966, -0.02622, -0.00017], [0.02555, 0.97268, 0.23073], [-0.00588, -0.23066, 0.97302]], "lag_frames": 0.74, "pairs": 5974, "median_residual_deg": 0.779, "sessions": ["stera004_le4ugcao78y0", "stera004_bcv9r8o0mjkq", "stera004_zkjtwtjj2qi0"]},
    "stera005": {"camera_from_imu": [[0.99882, 0.04858, 3e-05], [-0.04801, 0.98702, 0.15328], [0.00741, -0.1531, 0.98818]], "lag_frames": -0.05, "pairs": 2732, "median_residual_deg": 1.029, "sessions": ["stera005_a6vdykd5xque", "stera005_s62z7jp64j4j", "stera005_nqcuhsm52bkj"]},
    "stera006": {"camera_from_imu": [[0.99751, -0.06985, 0.00978], [0.06774, 0.98743, 0.14283], [-0.01963, -0.14182, 0.9897]], "lag_frames": -0.02, "pairs": 3902, "median_residual_deg": 1.991, "sessions": ["stera006_jlzf0rgue6rw", "stera006_woy0e9e48g48", "stera006_75ux9sxzxpst"]},
    "stera007": {"camera_from_imu": [[0.99918, 0.04049, 0.00043], [-0.03978, 0.97969, 0.19654], [0.00754, -0.1964, 0.9805]], "lag_frames": 1.71, "pairs": 4540, "median_residual_deg": 0.833, "sessions": ["stera007_2upvyc2gdzwx", "stera007_j97uho6drsik", "stera007_ntwe09se1q74"]},
    "stera008": {"camera_from_imu": [[0.99835, 0.03844, -0.04261], [-0.02846, 0.9764, 0.21407], [0.04983, -0.2125, 0.97589]], "lag_frames": -0.01, "pairs": 3200, "median_residual_deg": 0.981, "sessions": ["stera008_m1pv4yfh5iuw", "stera008_xlc5gp5e75x5", "stera008_b2kcb0kw41j3"]},
    "stera009": {"camera_from_imu": [[0.99994, -0.00752, 0.0084], [0.0066, 0.99448, 0.10474], [-0.00914, -0.10468, 0.99446]], "lag_frames": 0.07, "pairs": 2515, "median_residual_deg": 0.698, "sessions": ["stera009_zv6whvkevjfo", "stera009_h2r74vg8ek4n", "stera009_vyuc75hecg1v"]},
    "stera010": {"camera_from_imu": [[0.99986, 0.0041, -0.01622], [-0.00111, 0.98366, 0.18005], [0.01669, -0.18001, 0.98352]], "lag_frames": 1.35, "pairs": 3745, "median_residual_deg": 0.761, "sessions": ["stera010_0n5lz5p00mh9", "stera010_ouhe0xz0vbyu", "stera010_qaahzfsagbf3"]},
    "stera011": {"camera_from_imu": [[0.99857, 0.05292, 0.00776], [-0.05349, 0.98831, 0.14274], [-0.00012, -0.14295, 0.98973]], "lag_frames": 0.15, "pairs": 3150, "median_residual_deg": 0.817, "sessions": ["stera011_7s4ng2o9qfu7", "stera011_8inrq5wzk581", "stera011_ii6a9l979dec"]},
    "stera012": {"camera_from_imu": [[0.99991, -0.00644, 0.01172], [0.00426, 0.98417, 0.17716], [-0.01267, -0.17709, 0.98411]], "lag_frames": 0.57, "pairs": 3605, "median_residual_deg": 1.081, "sessions": ["stera012_6gr5q8iybbns", "stera012_pzy9pnhu31nz", "stera012_d03qm6cwk7hf"]},
    "stera013": {"camera_from_imu": [[0.99989, -0.00707, 0.01306], [0.00445, 0.98154, 0.19122], [-0.01417, -0.19114, 0.98146]], "lag_frames": 0.12, "pairs": 4476, "median_residual_deg": 0.674, "sessions": ["stera013_q6hdykb5anjq", "stera013_lfmv9m7hi3n9", "stera013_s1zhkl6ta5yg"]},
}  # fmt: skip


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


def head_attitude(path: str, revision: str, device: str, times: np.ndarray) -> tuple[np.ndarray, dict]:
    """`world_from_camera` [T, 3, 3] at frame times (s, video clock) and the orientation record."""
    record = {"source": "imu", "sensor": "session IMU (imu_synced.csv, 6-axis ~180 Hz)",
              "yaw": "relative: the head forward at the first frame (gyro integration, no magnetometer)",
              "position": "unknown (NaN)", "camera_from_imu": "fitted per device (gyro vs image rotation)",
              "filter": f"Mahony kp 1.0, {WARMUP_S:.0f} s warm-up", "rate": "~180 Hz (upstream session IMU)"}  # fmt: skip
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
    lag_s = float(fit.get("lag_frames", 0.0)) / 30.0  # the device's IMU-vs-video lag (fitted), removed
    index, near = imu.nearest(t[window], times + lag_s, MAX_GAP_S)
    imu_from_camera = np.asarray(fit["camera_from_imu"]).T
    out[near] = world_from_imu[index[near]] @ imu_from_camera
    return out, record | {"lag_s": lag_s, "device_fit": {k: v for k, v in fit.items() if k != "camera_from_imu"}}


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
