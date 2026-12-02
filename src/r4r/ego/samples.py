"""Convert and verify sample episodes of an egocentric family: `python -m r4r.ego.samples <family>`.

Per episode: the adapter's canonical episode, the spec columns (written to a local parquet), MANO
fit error, 2D hand error and lag against MediaPipe on inner frames, head trajectory and intrinsics
checks, and overlay PNGs. A JSON report sums them up.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from r4r.ego import source, verify
from r4r.ego.adapters import (
    axis,
    captaincook4d,
    dreamzero,
    egosuite,
    egoverse,
    holoassist,
    hrdexdb,
    hubego,
    human1m,
    openaoe,
    rekadaily,
    robocap,
    stera,
    stereo550,
    touchscale,
    xperience,
)
from r4r.ego.episode import EgoEpisode, convert
from r4r.ego.frames import apply, from_pose7, invert
from r4r.ego.mano import ManoModel

LOG = logging.getLogger(__name__)
EGO = Path("/tmp/blanchon1/ego")
MANO_PATH = EGO / "models/MANO_RIGHT.pkl"
DETECTOR_PATH = EGO / "models/hand_landmarker.task"
DETECTION_FRAMES = 40
OVERLAY_FRAMES = 6
ROTATION_PAIRS = 120  # frame pairs of the rotation focal check
ROTATION_GAP = 3  # frames between the two images of a pair
ROTATION_LAGS = range(-4, 5)

_H1M = "finerobotics/human-1m-100k"
_H1M2 = "finerobotics/human-1m-100k-part2"
_H1M_REV = "291b09f9e104cc5ec4112ea7cc73ebff2d6ea4a6"
_H1M2_REV = "367dfc5415d9c2cf40df62654275a040613159a3"
_H1M3 = source.Root(
    repo="finerobotics/human-1m-100k-part3",
    root="datasets/ee4c2f1e-stereo-720p",
    revision="9a0dc3c5d678dbf398056bf500ec02baa7f85198",
)
_H1M_SELF = {
    "22310db8-mono-1080p": ("finerobotics/human-1m-100k-part2", _H1M2_REV, (30_200, 50_000)),
    "dc2746cb-mono-1080p": ("finerobotics/human-1m-100k-part2", _H1M2_REV, (40_000, 115_000)),
    "d0d4ed55-mono-1080p": (
        "finerobotics/human-1m-100k-part3",
        "9a0dc3c5d678dbf398056bf500ec02baa7f85198",
        (100_000, 600_000),
    ),
    "d0d4ed55-stereo-1200p": ("finerobotics/human-1m-100k-part2", _H1M2_REV, (1_000, 6_000)),
    "d0d4ed55-stereo-wrist-720p": (
        "finerobotics/human-1m-100k-part4",
        "6aa898ce62b1325f337b81405d988cfb7ba55b57",
        (120_000, 520_000),
    ),
}
_HUBEGO = source.Root(
    repo="finerobotics/hubego-100k",
    root="datasets/hubego-100k",
    revision="9700aa864b7c634e08e190dcfd199a022bdea351",
)
_DREAMZERO = source.Root(
    repo="finerobotics/dreamzero-egoverse-360-pretrain",
    root="datasets/dreamzero-egoverse-360-pretrain",
    revision="971c21a32faf5f2341485709baf439497773b76d",  # SOMA-X squash 2026-12-02
)
_REKA = source.Root(
    repo="finerobotics/rekadaily-10k",
    root="datasets/rekadaily-10k",
    revision="9303b80296ba2f26f41da83b1f1b3c5a12cd46eb",
)
type Adapter = Callable[[source.Root, int], EgoEpisode]
SAMPLES: dict[str, tuple[Adapter, list[tuple[source.Root, int]]]] = {
    "human-1m-100k": (
        human1m.load,
        [
            (
                source.Root(repo=_H1M, root="datasets/22310db8-stereo-1200p", revision=_H1M_REV),
                210_000,
            ),
            (
                source.Root(repo=_H1M, root="datasets/22310db8-stereo-1200p", revision=_H1M_REV),
                905_000,
            ),
            (
                source.Root(
                    repo=_H1M2, root="datasets/22310db8-stereo-wrist-1200p", revision=_H1M2_REV
                ),
                60_000,
            ),
            (
                source.Root(
                    repo=_H1M2, root="datasets/22310db8-stereo-wrist-1200p", revision=_H1M2_REV
                ),
                190_000,
            ),
            (
                source.Root(
                    repo=_H1M2, root="datasets/22310db8-stereo-wrist-1200p-b", revision=_H1M2_REV
                ),
                4_000,
            ),
        ],
    ),
    "stera-10m": (
        stera.load,
        [
            (source.Root(repo="finerobotics/stera-10m", root="datasets/stera-10m"), e)
            for e in (1_200, 3_100, 5_000, 7_300, 9_500)
        ],
    ),
    "robocap-10k": (
        robocap.load,
        [
            (source.Root(repo="finerobotics/robocap-10k", root="datasets/robocap-10k"), e)
            # episode-calibrated; device-calibrated (×3, rig = device median); calibration "none"
            for e in (151_157, 420_000, 700_000, 980_559, 1_300_000)
        ],
    ),
    "egosuite": (
        egosuite.load,
        [
            (source.Root(repo="finerobotics/egosuite", root=f"datasets/{r}"), e)
            for r, e in (
                ("egostand-fps30", 130_000),
                ("egostand-body-fps30", 12_000),
                ("egostand-fps36", 2_500),
                ("egopro-fps30-schemaC", 11_000),
                ("egopro-fps30-schemaA", 2_800),
            )
        ],
    ),
    "openaoe-2000h": (
        openaoe.load,
        [
            (source.Root(repo="finerobotics/openaoe-2000h", root="datasets/openaoe-2000h"), e)
            # aoe_ clip resampled 30→26 (HONOR); Xiaomi 1280×720; Apple; vivo; OPPO
            for e in (805, 3_000, 8_217, 14_000, 18_056)
        ],
    ),
    "holoassist": (
        holoassist.load,
        [
            (source.Root(repo="finerobotics/holoassist", root="datasets/holoassist"), e)
            for e in (0, 300, 600, 900, 1_150)
        ],
    ),
    # ee4c2f1e: principal points across the device range (cx 399, 700, 882 of 1280) and the root
    "human-1m-100k-ee4c2f1e": (
        human1m.load,
        [(_H1M3, e) for e in (3_722, 28_706, 4_493, 120_000, 300_000)],
    ),
    # roots without intrinsics: two episodes each, none used by the self-calibration
    "human-1m-100k-self": (
        human1m.load,
        [
            (source.Root(repo=repo, root=f"datasets/{name}", revision=revision), e)
            for name, (repo, revision, episodes) in _H1M_SELF.items()
            for e in episodes
        ],
    ),
    # devices: iPhone 13 / 14 Pro Max ultra-wide, Galaxy S22 / S23 FE ultra-wide, iPhone wide
    "hubego-100k": (
        hubego.load,
        [(_HUBEGO, e) for e in (71_597, 69_349, 85_580, 73_271, 2_856)],
    ),
    "dreamzero-egoverse-360-pretrain": (
        dreamzero.load,
        [(_DREAMZERO, e) for e in (21, 5_495, 14_072, 23_556, 34_738)],
    ),
    # sources 2704×1520 GoPro-like, 1920×1440 (4:3), 1080×1920 stored portrait, 1170×2532, 480×360
    "rekadaily-10k": (
        rekadaily.load,
        [(_REKA, e) for e in (0, 33, 1_145, 214, 210)],
    ),
}
_EGOVERSE = "finerobotics/egoverse"
SAMPLES |= {
    "egoverse": (
        egoverse.load,
        [  # aria device: 300, 19675; "scale" device: 5000, 12000, 18000; mecka spread
            *(
                (source.Root(repo=_EGOVERSE, root="datasets/aria"), e)
                for e in (300, 5_000, 12_000, 18_000, 19_675)
            ),
            *(
                (source.Root(repo=_EGOVERSE, root="datasets/mecka"), e)
                for e in (10, 10_000, 20_000, 30_000, 41_000)
            ),
        ],
    ),
    "xperience-10m": (
        xperience.load,
        [
            (source.Root(repo="finerobotics/xperience-10m", root="datasets/xperience-10m"), e)
            for e in (9, 8_000, 17_000, 30_000, 42_000)
        ],
    ),
    "hrdexdb": (
        hrdexdb.load,
        [
            (source.Root(repo="finerobotics/hrdexdb", root="datasets/human"), e)
            for e in (0, 200, 400, 600, 800)
        ],
    ),
    "stereo-550": (
        stereo550.load,
        [
            (source.Root(repo="finerobotics/stereo-550", root="datasets/stereo-550"), e)
            for e in (0, 50_000, 100_000, 150_000, 208_000)
        ],
    ),
    "touchscale": (
        touchscale.load,
        [
            (source.Root(repo="finerobotics/touchscale", root="datasets/touchscale"), e)
            for e in (0, 4_000, 8_000, 12_000, 15_300)
        ],
    ),
    "captaincook4d": (
        captaincook4d.load,
        [
            (
                source.Root(
                    repo="finerobotics/captaincook4d",
                    root="datasets/human-egocentric--hololens_sync_pv_video",
                    revision="1cfb1154d0b2b04b78eea6fc8b2fb1fa1afec4d3",
                ),
                e,
            )
            for e in (1, 73, 146, 229, 308)
        ],
    ),
    "axis": (
        axis.load,
        [
            (source.Root(repo="finerobotics/axis-v1", root="datasets/ego-human-native"), e)
            for e in (2, 200, 400, 600, 850)
        ],
    ),
}


def _write_parquet(path: Path, episode: EgoEpisode, columns: dict[str, np.ndarray]) -> None:
    """Spec columns as flattened fixed-size lists; each column's shape in the schema metadata."""
    t = episode.length
    arrays = {
        "episode_index": pa.array(np.full(t, episode.episode, np.int64)),
        "frame_index": pa.array(np.arange(t, dtype=np.int64)),
        "timestamp": pa.array((np.arange(t) / episode.fps).astype(np.float32)),
    }
    shapes = {}
    for name, value in columns.items():
        flat = value.reshape(t, -1)
        shapes[name] = list(value.shape[1:])
        arrays[name] = pa.FixedSizeListArray.from_arrays(pa.array(flat.ravel()), flat.shape[1])
    table = pa.table(arrays).replace_schema_metadata({"r4r.ego.shapes": json.dumps(shapes)})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _verify(
    root: source.Root,
    episode: EgoEpisode,
    columns: dict[str, np.ndarray],
    detector: verify.HandDetector,
    overlays: Path,
) -> dict:
    """2D error, lag, self-calibration, trajectory and intrinsics of one converted episode; overlays written."""
    main = episode.cameras[0]
    t, width = episode.length, main.lens.width
    frames = np.array(verify.inner_frames(t, DETECTION_FRAMES))
    images = source.frames(root, episode.episode, main.key, frames.tolist())
    common = {
        "frames_checked": len(frames),
        "video_time": _video_time(root, episode),
        "trajectory": verify.trajectory(
            from_pose7(columns["observation.base.pose"].astype(np.float64)), episode.fps
        ),
        "intrinsics": {c.key: verify.intrinsics(c.lens) for c in episode.cameras},
        "rotation_focal": _rotation_check(root, episode),
    }
    name = f"{episode.dataset}__ep{episode.episode}"
    projected = verify.project_hands(main.lens, episode.hands.joints)
    if not np.isfinite(main.lens.fx) or not np.isfinite(projected[frames]).any():
        picks = np.linspace(0, len(frames) - 1, OVERLAY_FRAMES).round().astype(int)
        common["content_box"] = verify.content_box([images[i] for i in picks])
        verify.save(
            overlays / f"{name}__{main.key}.png",
            [
                verify.draw(images[i], np.full((2, 21, 2), np.nan), None, f"{name} f{frames[i]}")
                for i in picks
            ],
        )
        return common
    detections = [detector(image) for image in images]
    lag = verify.fit_lag(lambda f: projected[verify.inner(f, t)], frames, detections, width)

    errors, signed, points, pixels = [], [], [], []
    for f, d in zip(frames, detections, strict=True):
        index = verify.match(projected[f], d, width)
        errors.append(verify.match_errors(projected[f], d, width))
        for side in np.flatnonzero(index >= 0):
            signed.append(np.nanmedian(projected[f, side] - d[index[side]], 0))
            points.append(episode.hands.joints[f, side])
            pixels.append(d[index[side]])
    shifted = projected[verify.inner(frames + lag.best, t)]
    errors_lag = [
        verify.match_errors(p, d, width) for p, d in zip(shifted, detections, strict=True)
    ]
    result = common | {
        "hands_projected": int(np.isfinite(projected[frames]).all(-1).any(-1).sum()),
        "hands_matched": len(signed),
        "reprojection_px": verify_stats(np.stack(errors)),
        "reprojection_px_after_lag": verify_stats(np.stack(errors_lag)),
        "signed_offset_px": np.median(np.array(signed), 0).tolist() if signed else None,
        "lag": {
            "best_frames": lag.best,
            "confident": lag.confident,
            "curve": dict(zip(lag.offsets, lag.median_px, strict=True)),
        },
    }
    if main.lens.model == "pinhole" and points:
        result["self_calibration"] = verify.self_calibrate(
            np.concatenate(points), np.concatenate(pixels)
        )
    if episode.keypoints_2d is not None:
        reference = episode.keypoints_2d[frames]
        both = np.where(
            episode.hands.joint_valid[frames][..., None], reference - projected[frames], np.nan
        )
        result["vs_publisher_2d_px"] = verify_stats(np.linalg.norm(both, axis=-1))

    picks = np.linspace(0, len(frames) - 1, OVERLAY_FRAMES).round().astype(int)
    verify.save(
        overlays / f"{name}__{main.key}.png",
        [
            verify.draw(images[i], projected[frames[i]], detections[i], f"{name} f{frames[i]}")
            for i in picks
        ],
    )
    for camera in episode.cameras[1:]:
        if not np.isfinite(camera.lens.fx):
            continue
        if camera.head_from_camera is not None:
            camera_from_main = invert(camera.head_from_camera)
        elif camera.world_from_camera is not None:
            camera_from_main = invert(camera.world_from_camera) @ episode.world_from_head
        else:
            continue
        other = verify.project_hands(
            camera.lens, apply(camera_from_main[..., None, :, :], episode.hands.joints)
        )
        some = frames[picks].tolist()
        views = source.frames(root, episode.episode, camera.key, some)
        found = [detector(v) for v in views]
        result.setdefault("other_cameras", {})[camera.key] = verify_stats(
            np.stack(
                [verify.match_errors(other[f], d, width) for f, d in zip(some, found, strict=True)]
            )
        )
        verify.save(
            overlays / f"{name}__{camera.key}.png",
            [
                verify.draw(v, other[f], d, f"{name} {camera.key} f{f}")
                for v, f, d in zip(views, some, found, strict=True)
            ],
        )
    return result


def _video_time(root: source.Root, episode: EgoEpisode) -> dict:
    """Video span of the episode against its rows: frames covered by `[from, to)` vs row count."""
    meta = source.episode_meta(root, episode.episode)
    key = f"videos/observation.images.{episode.cameras[0].key}"
    span = float(meta[f"{key}/to_timestamp"]) - float(meta[f"{key}/from_timestamp"])
    frames = span * episode.fps
    return {
        "video_frames": frames,
        "rows": episode.length,
        "aligned": bool(abs(frames - episode.length) < 0.5),
    }


def _rotation_check(root: source.Root, episode: EgoEpisode) -> dict | None:
    """Focal check of the main lens: image rotation of spread frame pairs vs head pose or gyro."""
    main = episode.cameras[0]
    tracked = np.isfinite(episode.world_from_head).all((-1, -2))
    if not np.isfinite(main.lens.fx):
        return None
    if tracked.mean() > 0.5:
        angle, reference = verify.head_angle(episode.world_from_head), "head pose"
    elif "_imu" in episode.notes:
        imu, times = episode.notes["_imu"], episode.notes["_capture_time_s"]
        angle, reference = verify.gyro_angle(imu[:, 3:6], times), "gyro"
    else:
        return None
    starts = verify.inner_frames(episode.length - ROTATION_GAP - max(ROTATION_LAGS), ROTATION_PAIRS)
    if len(starts) < 10:
        return None
    wanted = sorted(set(starts) | {f + ROTATION_GAP for f in starts})
    images = dict(zip(wanted, source.frames(root, episode.episode, main.key, wanted), strict=True))
    tracks = verify.rotation_tracks(
        [images[f] for f in starts], [images[f + ROTATION_GAP] for f in starts]
    )
    angles = {
        k: np.array([angle(f + k, f + ROTATION_GAP + k) for f in starts]) for k in ROTATION_LAGS
    }
    return {"reference": reference, "gap_frames": ROTATION_GAP} | verify.focal_from_rotation(
        tracks, angles, main.lens
    )


def verify_stats(errors: np.ndarray) -> dict[str, float]:
    """Median and p95 of finite per-joint errors."""
    v = errors[np.isfinite(errors)]
    if len(v) == 0:
        return {"median": float("nan"), "p95": float("nan"), "n": 0}
    return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "n": len(v)}


def run(family: str) -> dict:
    """Convert, verify and write the samples of `family`."""
    torch.set_num_threads(4)
    adapter, picks = SAMPLES[family]
    mano = ManoModel(MANO_PATH)
    detector = verify.HandDetector(DETECTOR_PATH)
    out = EGO / "samples" / family
    overlays = EGO / "overlays" / "core"
    report = {}
    for root, index in picks:
        LOG.info("%s %s ep %d", family, root.root, index)
        episode = adapter(root, index)
        columns, meta = convert(episode, mano)
        _write_parquet(out / f"{episode.dataset}__ep{index}.parquet", episode, columns)
        meta["verify"] = _verify(root, episode, columns, detector, overlays)
        meta["length"] = episode.length
        report[f"{episode.dataset}/{index}"] = meta
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    detector.close()
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    run(sys.argv[1])
