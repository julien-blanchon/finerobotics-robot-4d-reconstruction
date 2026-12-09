"""HubEgo-100K: a head-worn phone, lens from the per-device diagonal field of view (reports/g1.md).

- Video `ego` 512×288 from the phone's 1920×1080 landscape stream (99 % ultra-wide). iOS and
  Android correct the ultra-wide's distortion in video by default, so the delivered image is
  treated as a pinhole without distortion.
- Intrinsics: `source/fov_diag_deg` per episode (constant per device model and lens), read as the
  diagonal field of view of the delivered 16:9 frame: `f = ½ · hypot(W, H) / tan(fov/2)`, square
  pixels, centred principal point. Source `spec` (a device field of view, not a calibration);
  `samples` checks it against the phone gyro (`verify.focal_from_gyro`).
- Head orientation only (docs/ego-spec.md, orientation-only poses): the upstream MCAP `/imu/motion`
  (100 Hz, the OS's fused device motion) is `gravity(3), user acceleration(3), attitude quaternion
  w x y z` = `reference_from_device`, z vertical (checked: it predicts the recorded gravity to
  1e-6° on iOS, ≤ 0.5° on Android; iOS gravity points down in g, Android's up in m/s²). Yaw is the
  OS's (magnetometer-referenced where `/imu/heading` exists). The camera is fixed on the phone:
  `x_cam = −y_dev, y_cam = −x_dev, z_cam = −z_dev` (landscape, rear camera; image vs IMU roll
  correlation 0.92–0.998 on 10 episodes, iOS and Android). The IMU-vs-video lag (−4 to +1 frames
  on those 10) is fitted per episode from the optical-axis roll (`imu.video_lag`, root gyro vs a
  video window) and removed; unmeasurable: lag 0, flagged. No position (no SLAM), no hands.
- Time: `publisher.observation.capture_time_s` is each row's capture time (stream-copied video
  keeps real time, gaps included); the IMU is interpolated at it.
"""

from __future__ import annotations

import numpy as np

import functools

from r4r.ego import imu, mcap
from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import quat_to_matrix
from r4r.ego.hands import unify
from r4r.ego.lens import Lens
from r4r.ego.source import Root, cdn_open, column, episode_meta, episode_rows, frame_window, info

KEY = "ego"
UPSTREAM = "HubLabs/HubEgo-100K"
# device_from_camera (columns: the camera's OpenCV axes in the phone's device frame)
DEVICE_FROM_CAMERA = np.array([[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]])
# The same phone held in the other landscape orientation: the capture app writes upright video either
# way (no rotation tag in the MP4, no orientation field in the MCAP meta), so the camera is turned by
# 180° about its optical axis against the device (audit 2026-12-05: ~4-7 % of episodes, iOS and Android)
DEVICE_FROM_CAMERA_FLIPPED = DEVICE_FROM_CAMERA @ np.diag([-1.0, -1.0, 1.0])
GRAVITY_TOLERANCE_DEG = 2.0  # attitude vs recorded gravity: larger median -> orientation NaN
MAX_GAP_S = 0.05  # a frame without a motion sample this close: NaN
# lens verdict: reports/lens-audit.json + the stabilisation check (2026-12-02). No capture-stabilisation
# field in the MCAP meta_json; electronic stabilisation would damp the image roll against the gyro,
# but on 8 episodes (iOS + Android) the optical-axis roll follows the gyro 1:1 (corr 0.91-0.998,
# slope 0.93-1.19): stabilisation off, no ~10 % crop. Pitch/yaw slopes (focal-sensitive) median
# 0.94 / 1.04, parallax-noisy.
LENS_CHECK = {"verification": "plausible",
              "verification_methods": ["device field of view (spec)", "plumb_line_scan", "gyro_rotation_focal",
                                       "stabilisation off: image roll vs gyro 1:1 on 8 episodes"],
              "error_px": 10.0,
              "references": ["https://arxiv.org/abs/2611.21938", "/tmp/blanchon1/ego/reports/lens-audit.md",
                             "upstream MCAP meta_json device block (no stabilisation field)"]}  # fmt: skip
WINDOW_S = 40.0  # video seconds (middle of the episode) for the lag fit
COLUMNS = ("publisher.observation.imu", "publisher.observation.capture_time_s")


def fov_lens(fov_diag_deg: float, width: int, height: int) -> Lens:
    """Centred square-pixel pinhole whose diagonal field of view is `fov_diag_deg`."""
    f = 0.5 * np.hypot(width, height) / np.tan(np.radians(fov_diag_deg) / 2)
    return Lens(
        model="pinhole",
        fx=f,
        fy=f,
        cx=(width - 1) / 2,
        cy=(height - 1) / 2,
        coeffs=(0.0, 0.0, 0.0),
        width=width,
        height=height,
    )


def no_hands(length: int):  # noqa: ANN201 (Hands)
    """Unified hands of a source without hands: everything NaN / invalid."""
    present = np.ones((length, 2, 21), bool)
    return unify(np.full((length, 2, 21, 3), np.nan), present, np.zeros((length, 2), bool), None)


@functools.lru_cache(maxsize=2)
def motion(revision: str, tar: str, offset: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Times (s) [N] and values [N, 10] of an upstream episode's `/imu/motion`."""
    with cdn_open(f"datasets/{UPSTREAM}@{revision}/mono/{tar}", block_size=2**22) as handle:
        handle.seek(offset)
        data = handle.read(size)
    found = mcap.messages(data, {"/imu/motion"}).get("/imu/motion", [])
    if not found:  # 14 of 153,474 episodes: no device-motion stream recorded
        return np.zeros(0), np.zeros((0, 10))
    t = np.array([m["t_s"] for m in found], float)
    values = np.array([[np.nan if v is None else v for v in m["values"]] for m in found], float)
    order = np.argsort(t, kind="stable")
    return t[order], values[order]


def attitude(meta, capture: np.ndarray, gyro: np.ndarray, root: Root, episode: int, lens: Lens):  # noqa: ANN001, ANN201
    """`world_from_camera` [T, 3, 3] (NaN where unknown) and the orientation record."""
    t, values = motion(str(meta["source/revision"]), str(meta["source/mcap_tar"]),
                       int(meta["source/mcap_offset"]), int(meta["source/mcap_bytes"]))  # fmt: skip
    record = {"source": "imu", "sensor": "phone device motion (/imu/motion, OS sensor fusion)",
              "yaw": "the phone's attitude reference (magnetometer-referenced where available)",
              "position": "unknown (NaN)", "rate": "100 Hz (/imu/motion)",
              "filter": "none: the OS's fused attitude as recorded, nearest sample per frame",
              "camera_from_imu": "fixed: x_cam = -y_dev, y_cam = -x_dev, z_cam = -z_dev (landscape rear camera; "
                                 "image vs IMU roll correlation 0.92-0.998 on 10 episodes)",
              "lag_method": "per episode: optical-axis roll of a <= 40 s video window (LK tracks) vs the root gyro, "
                            "correlation peak over -10..+6 frames; not measured: 0, flagged"}  # fmt: skip
    if len(t) == 0:
        return np.full((len(capture), 3, 3), np.nan), record | {"error": "no /imu/motion in the upstream MCAP"}
    world_from_device = quat_to_matrix(values[:, 6:10], "wxyz")
    gravity = values[:, :3] / np.linalg.norm(values[:, :3], axis=1, keepdims=True)
    down = -1.0 if meta["source/os"] == "ios" else 1.0  # iOS gravity points down, Android's up
    predicted = np.einsum("nji,j->ni", world_from_device, [0.0, 0.0, down])
    gravity_deg = float(np.nanmedian(np.degrees(np.arccos(np.clip((predicted * gravity).sum(1), -1, 1)))))
    record["gravity_check_deg"] = round(gravity_deg, 4)
    if not gravity_deg <= GRAVITY_TOLERANCE_DEG:
        record["error"] = "attitude disagrees with the recorded gravity"
        return np.full((len(capture), 3, 3), np.nan), record
    length = len(capture)
    mid, half = length // 2, int(WINDOW_S * 15)
    first, last = max(1, mid - half), min(length - 2, mid + half)  # inner frames only
    lag = {"lag": None}
    landscape = {"flipped": None, "corr": None, "pairs": 0}
    if last - first > 60:
        images = frame_window(root, episode, KEY, first, last)
        gyro_camera = gyro @ DEVICE_FROM_CAMERA  # rows: (D^T w)^T
        lag = imu.video_lag(images, lens, imu.gyro_roll(gyro_camera, capture))
        shift = 0 if lag["lag"] is None else round(lag["lag"])
        landscape = imu.landscape_check(images, lens, imu.gyro_rotation(gyro_camera, capture), shift)
    lag_s = 0.0 if lag["lag"] is None else lag["lag"] / 30.0
    record |= {"lag_s": lag_s, "lag_fit": lag, **({"lag_flag": "not measured: lag 0 applied"} if lag["lag"] is None else {})}
    device_from_camera = DEVICE_FROM_CAMERA_FLIPPED if landscape["flipped"] else DEVICE_FROM_CAMERA
    record |= {"landscape": {None: "unverified (as mounted assumed)", False: "as mounted", True: "flipped"}[landscape["flipped"]],
               "landscape_check": landscape | {"method": "image pitch/yaw rotation (tracked features) vs the gyro mapped to the camera, same pairs as the lag fit"}}  # fmt: skip
    if landscape["flipped"]:
        record["camera_from_imu"] = "fixed, phone in the other landscape orientation: x_cam = y_dev, y_cam = x_dev, z_cam = -z_dev"
    index, near = imu.nearest(t, capture + lag_s, MAX_GAP_S)
    world_from_camera = world_from_device[index] @ device_from_camera
    world_from_camera[~near] = np.nan
    return world_from_camera, record


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of the HubEgo root (lens only)."""
    meta = episode_meta(root, episode)
    rows = episode_rows(root, episode, COLUMNS)
    height, width = info(root)["features"][f"observation.images.{KEY}"]["shape"][:2]
    lens = fov_lens(float(meta["source/fov_diag_deg"]), width, height)
    t = len(rows)
    capture = rows["publisher.observation.capture_time_s"].to_numpy(float)
    gyro = column(rows, "publisher.observation.imu", 6)[:, 3:]
    world_from_camera, orientation = attitude(meta, capture, gyro, root, episode, lens)
    world_from_head = np.full((t, 4, 4), np.nan)
    world_from_head[:, :3, :3] = world_from_camera
    world_from_head[:, 3, :] = [0.0, 0.0, 0.0, 1.0]
    return EgoEpisode(
        dataset="hubego-100k",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_head,
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=True,
        metric=False,
        orientation=orientation,
        cameras=(Camera(key=KEY, lens=lens, source="spec", head_from_camera=np.eye(4), calibration_info=LENS_CHECK),),
        hands=no_hands(t),
        hand_source="none",
        notes={
            "device": f"{meta['source/device_make']} {meta['source/device_model']}",
            "os": meta["source/os"],
            "lens": meta["source/lens"],
            "fov_diag_deg": float(meta["source/fov_diag_deg"]),
            "video_method": meta["source/video_method"],
            "capture_time_vs_index_max_s": float(np.max(np.abs(capture - np.arange(t) / 30.0))),
            "_imu": column(rows, "publisher.observation.imu", 6),
            "_capture_time_s": capture,
        },
    )
