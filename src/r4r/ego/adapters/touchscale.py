"""TouchScale (2077AI): Orbbec head RGB-D, two wrist D405, tactile gloves; head K only (reports/g3.md).

- Head intrinsics: `observation.camera.head.intrinsics` [fx fy cx cy] in delivered pixels (512×288),
  per episode (device), = upstream `head_param.json` / `kalibr_parameters.yaml` `cam0` ×0.4
  (1280×720). Upstream distortion is zero on purpose: the Orbbec delivers RGB registered to depth
  and undistorted on the device (the black corners of the video are that warp), so the
  pinhole is exact.
- Upstream files sit in 2.5 GB WebDataset shards (`metadata/episodes.parquet` names the shard);
  `head_param` reads one 711-byte member by walking the tar headers with range requests.
- Wrist cameras (RealSense D405): no intrinsics anywhere upstream (not in `episode.h5`, `kalibr`,
  `head_param` or the root). Spec K from the D405 datasheet (87° × 58° FOV, the color stream comes
  from the depth imager at 1280×720): square pixels, f from the 58° vertical FOV (649.4 px at
  1280×720; RealSense units report ≈ 647), centred, no distortion. Checked: straight lines on inner
  frames of 5 episodes per wrist give a residual radial k1 ≈ 0 (median −0.005 / 0.0, IQR ±0.05:
  ≤ 2 px at the corners); the focal is only the datasheet's (87 ± 3° → ±5 %, ≈ 13 px at the image
  edge). No wrist pose (no wrist IMU, no hand tracking).
- Head orientation only (docs/ego-spec.md): the head IMU (Orbbec, kalibr `T_cam_imu` ≈ identity,
  0.5°) as delivered per frame (`publisher.observation.imu.{accel,gyro}`, specific force), a Mahony
  filter at the frame times (`imu.mahony`: roll/pitch from gravity, yaw relative to the first frame
  as the episode frame wants; no magnetometer, so yaw drifts with the gyro bias). Against the
  upstream 200 Hz stream: ≤ 0.2° on a typical episode, ≤ 0.8° on the fastest of shard 0; against
  the image rotation 0.2° median on 0.95° turns. The IMU-vs-video lag is fitted per episode from
  the optical-axis roll and removed. Hands: none (the gloves, Tujian EI-G012, are tactile only:
  no IMU, no finger angles).
"""

from __future__ import annotations

import functools
import json
import tarfile

import numpy as np
import pandas as pd

from r4r.ego import imu
from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.hands import none
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, column, episode_meta, episode_rows, filesystem, frame_window, info

UPSTREAM = "2077AIDataFoundation/TouchScale"
SOURCE_SIZE = (1280, 720)
HEAD = "head"
WRISTS = ("wrist_left", "wrist_right")
TAR_BLOCK = 512
D405_VFOV_DEG = 58.0  # datasheet 87° × 58° (depth = color imager)
WRIST_REFERENCES = ["https://www.intelrealsense.com/depth-camera-d405/ (datasheet FOV 87° x 58°)",
                    "https://blog.csdn.net/weixin_42776565/article/details/137652882 (a D405 at 1280x720: fx = fy = 647.3)"]  # fmt: skip
# straight lines on inner frames of episodes 0, 4000, 8000, 12000, 15300 (6 frames each), 2026-12-02
WRIST_LINES = {"wrist_left": {"segments": 70, "k1_median": -0.005, "k1_iqr": [-0.08, 0.04]},
               "wrist_right": {"segments": 52, "k1_median": 0.0, "k1_iqr": [-0.0425, 0.05]}}  # fmt: skip
# reports/lens-audit.json (2026-12-02) and the straight-line check above (head k1 median 0.0, IQR ±0.01)
HEAD_CHECK = {"verification": "plausible", "verification_methods": ["plumb_line_scan", "visual_inspection", "straight lines (residual radial k1)"],
              "error_px": 2.0, "references": ["https://arxiv.org/abs/2610.10288", "https://www.orbbec.com/345lg/",
                                              "/tmp/blanchon1/ego/reports/lens-audit.md"]}  # fmt: skip
LAG_WINDOW = 600  # frames (middle of the episode) for the lag fit


def wrist_lens(width: int, height: int) -> Lens:
    """The D405 datasheet pinhole in delivered pixels (square pixels, centred, no distortion)."""
    f = SOURCE_SIZE[1] / 2 / np.tan(np.radians(D405_VFOV_DEG) / 2) * height / SOURCE_SIZE[1]
    return Lens(model="pinhole", fx=f, fy=f, cx=(width - 1) / 2, cy=(height - 1) / 2,
                coeffs=(0.0, 0.0, 0.0), width=width, height=height)  # fmt: skip


def head_attitude(root: Root, episode: int, rows, lens: Lens) -> tuple[np.ndarray, dict]:  # noqa: ANN001
    """`world_from_camera` [T, 3, 3] of the head and the orientation record."""
    fps = float(info(root)["fps"])
    accel = column(rows, "publisher.observation.imu.accel", 3).astype(float)
    gyro = column(rows, "publisher.observation.imu.gyro", 3).astype(float)
    t = np.arange(len(rows)) / fps
    ok = np.isfinite(accel).all(1) & np.isfinite(gyro).all(1)
    out = np.full((len(rows), 3, 3), np.nan)
    record = {"source": "imu", "sensor": "head IMU (Orbbec Gemini 345Lg), 6-axis, per frame as delivered",
              "yaw": "relative: the head forward at the first frame (gyro integration, no magnetometer)",
              "position": "unknown (NaN)", "camera_from_imu": "identity (kalibr T_cam_imu within 0.5 deg)",
              "filter": "Mahony kp 1.0", "rate": "30 Hz: the delivered per-frame IMU columns (upstream 200 Hz in the shards)",
              "vs_200hz_deg": "<= 0.2 on a typical episode, <= 0.8 on the fastest head of shard 0",
              "lag_method": "per episode: optical-axis roll of a 600-frame video window (LK tracks) vs the gyro, "
                            "correlation peak over -10..+6 frames, rounded to whole frames; not measured: 0, flagged"}  # fmt: skip
    if ok.sum() < 10 or not ok[:10].all():
        record["error"] = "IMU missing"
        return out, record
    world_from_imu = imu.mahony(t[ok], accel[ok], gyro[ok])
    attitude = np.full((len(rows), 3, 3), np.nan)
    attitude[ok] = world_from_imu
    n = len(rows)
    first, last = max(1, n // 2 - LAG_WINDOW // 2), min(n - 2, n // 2 + LAG_WINDOW // 2)
    lag = {"lag": None}
    if last - first > 60:
        lag = imu.video_lag(frame_window(root, episode, HEAD, first, last), lens, imu.gyro_roll(gyro, t))
    shift = 0 if lag["lag"] is None else round(lag["lag"])
    record |= {"lag_s": shift / fps, "lag_fit": lag,
               **({"lag_flag": "not measured: lag 0 applied"} if lag["lag"] is None else {})}  # fmt: skip
    index = np.arange(n) + shift
    inside = (index >= 0) & (index < n)
    out[inside] = attitude[index[inside]]
    return out, record


@functools.cache
def shards(revision: str) -> dict[str, str]:
    """Shard of each upstream episode id (`metadata/episodes.parquet`)."""
    with filesystem().open(f"datasets/{UPSTREAM}@{revision}/metadata/episodes.parquet") as handle:
        table = pd.read_parquet(handle, columns=["episode_id", "shard"])
    return dict(zip(table["episode_id"], table["shard"], strict=True))


def tar_member(path: str, name: str) -> bytes:
    """One member of a remote tar, found by walking its headers (one small range read per member)."""
    with filesystem().open(path, block_size=4096) as handle:
        offset = 0
        while True:
            handle.seek(offset)
            header = handle.read(TAR_BLOCK)
            if len(header) < TAR_BLOCK or header == b"\0" * TAR_BLOCK:
                message = f"{name} not in {path}"
                raise KeyError(message)
            member = tarfile.TarInfo.frombuf(header, tarfile.ENCODING, "surrogateescape")
            if member.name == name:
                return handle.read(member.size)
            offset += TAR_BLOCK + -(-member.size // TAR_BLOCK) * TAR_BLOCK


@functools.cache
def head_param(episode_id: str, revision: str) -> dict:
    """Upstream `head_param.json` of an episode."""
    shard = shards(revision)[episode_id]
    data = tar_member(f"datasets/{UPSTREAM}@{revision}/{shard}", f"{episode_id}.head_param.json")
    return json.loads(data)


def load(root: Root, episode: int, *, check_upstream: bool = False) -> EgoEpisode:
    """The canonical episode of the TouchScale root (with `check_upstream`, the root K against
    upstream: ≤ 0.3 px on the samples; off in the export, its tar walk costs hundreds of requests)."""
    meta = episode_meta(root, episode)
    rows = episode_rows(root, episode, ["observation.camera.head.intrinsics",
                                        "publisher.observation.imu.accel", "publisher.observation.imu.gyro"])  # fmt: skip
    features = info(root)["features"]
    height, width = features[f"observation.images.{HEAD}"]["shape"][:2]
    k = column(rows, "observation.camera.head.intrinsics", 4)
    assert np.allclose(k, k[0]), "head K changes inside the episode"
    fx, fy, cx, cy = k[0]
    lens = Lens(
        model="pinhole",
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        coeffs=(0.0, 0.0, 0.0),
        width=width,
        height=height,
    )
    notes: dict = {
        "pose": "orientation only (head IMU)",
        "hands": "none (tactile gloves, no IMU or finger angles)",
        "wrist_cameras": "D405 datasheet K (spec), no pose",
    }
    if check_upstream:
        rgb = head_param(str(meta["source/episode_id"]), str(meta["source/revision"]))[
            "rgb_camera"
        ]["intrinsic"]
        upstream = Lens(
            model="pinhole",
            fx=rgb["fx"],
            fy=rgb["fy"],
            cx=rgb["ppx"],
            cy=rgb["ppy"],
            coeffs=(rgb["k1"], rgb["k2"], rgb["k3"]),
            width=SOURCE_SIZE[0],
            height=SOURCE_SIZE[1],
        ).mapped(PixelMap.resize(*SOURCE_SIZE, width, height), width, height)
        notes["upstream_head_K"] = upstream.vector[:4].tolist()
        notes["root_minus_upstream_px"] = float(
            np.max(np.abs(lens.vector[:4] - upstream.vector[:4]))
        )
        notes["upstream_distortion"] = [rgb[n] for n in ("k1", "k2", "p1", "p2", "k3")]
    wrist = wrist_lens(width, height)
    corner = float(np.hypot(wrist.cx, wrist.cy) / wrist.fx)
    t = len(rows)
    world_from_camera, orientation = head_attitude(root, episode, rows, lens)
    world_from_head = np.full((t, 4, 4), np.nan)
    world_from_head[:, :3, :3] = world_from_camera
    world_from_head[:, 3, :] = [0.0, 0.0, 0.0, 1.0]

    def checked(key: str) -> dict:
        lines = WRIST_LINES[key]
        return {
            "verification": "plausible",
            "verification_methods": ["datasheet field of view", "straight lines (residual radial k1)"],
            # focal: the datasheet tolerance (87 ± 3°, ~5 %) at the image edge; distortion: the
            # lines' median k1 plus its standard error (IQR / 1.35 / √n) at the corner
            "error_px": round(max(0.05 * wrist.cx, (abs(lines["k1_median"]) + np.ptp(lines["k1_iqr"]) / 1.35
                                                   / np.sqrt(lines["segments"])) * corner**3 * wrist.fx), 1),
            "straight_lines": lines,
            "references": WRIST_REFERENCES,
        }
    return EgoEpisode(
        dataset="touchscale",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_head,
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=True,
        metric=False,
        orientation=orientation,
        cameras=(
            Camera(key=HEAD, lens=lens, source="recorded", head_from_camera=np.eye(4), calibration_info=HEAD_CHECK),
            *(Camera(key=w, lens=wrist, source="spec", head_from_camera=None, calibration_info=checked(w))
              for w in WRISTS),
        ),
        hands=none(t),
        hand_source="none",
        notes=notes,
    )
