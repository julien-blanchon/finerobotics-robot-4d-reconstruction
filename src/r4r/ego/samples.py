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
from r4r.ego.adapters import egosuite, holoassist, human1m, openaoe, robocap, stera
from r4r.ego.episode import EgoEpisode, convert
from r4r.ego.frames import apply, from_pose7, invert
from r4r.ego.mano import ManoModel

LOG = logging.getLogger(__name__)
EGO = Path("/tmp/blanchon1/ego")
MANO_PATH = EGO / "models/MANO_RIGHT.pkl"
DETECTOR_PATH = EGO / "models/hand_landmarker.task"
DETECTION_FRAMES = 40
OVERLAY_FRAMES = 6

_H1M = "finerobotics/human-1m-100k"
_H1M2 = "finerobotics/human-1m-100k-part2"
_H1M_REV = "291b09f9e104cc5ec4112ea7cc73ebff2d6ea4a6"
_H1M2_REV = "367dfc5415d9c2cf40df62654275a040613159a3"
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
    projected = verify.project_hands(main.lens, episode.hands.joints)
    frames = np.array(verify.inner_frames(t, DETECTION_FRAMES))
    images = source.frames(root, episode.episode, main.key, frames.tolist())
    detections = [detector(image) for image in images]
    lag = verify.fit_lag(lambda f: projected[np.clip(f, 0, t - 1)], frames, detections, width)

    errors, signed, points, pixels = [], [], [], []
    for f, d in zip(frames, detections, strict=True):
        index = verify.match(projected[f], d, width)
        errors.append(verify.match_errors(projected[f], d, width))
        for side in np.flatnonzero(index >= 0):
            signed.append(np.nanmedian(projected[f, side] - d[index[side]], 0))
            points.append(episode.hands.joints[f, side])
            pixels.append(d[index[side]])
    shifted = projected[np.clip(frames + lag.best, 0, t - 1)]
    errors_lag = [
        verify.match_errors(p, d, width) for p, d in zip(shifted, detections, strict=True)
    ]
    result = {
        "frames_checked": len(frames),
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
        "trajectory": verify.trajectory(
            from_pose7(columns["observation.base.pose"].astype(np.float64)), episode.fps
        ),
        "intrinsics": {c.key: verify.intrinsics(c.lens) for c in episode.cameras},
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
    name = f"{episode.dataset}__ep{episode.episode}"
    verify.save(
        overlays / f"{name}__{main.key}.png",
        [
            verify.draw(images[i], projected[frames[i]], detections[i], f"{name} f{frames[i]}")
            for i in picks
        ],
    )
    for camera in episode.cameras[1:]:
        if camera.head_from_camera is None:
            continue
        other = verify.project_hands(
            camera.lens, apply(invert(camera.head_from_camera), episode.hands.joints)
        )
        some = frames[picks[1:4]].tolist()
        views = source.frames(root, episode.episode, camera.key, some)
        verify.save(
            overlays / f"{name}__{camera.key}.png",
            [
                verify.draw(v, other[f], None, f"{name} {camera.key} f{f}")
                for v, f in zip(views, some, strict=True)
            ],
        )
    return result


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
