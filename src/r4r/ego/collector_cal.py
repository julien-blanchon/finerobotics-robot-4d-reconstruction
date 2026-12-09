"""Per-device (collector) self-calibration samples for Human-1M roots without intrinsics.

The publisher's 3D camera-frame hands (`publisher.observation.hand_unified.*`, in the main camera's
frame) and MediaPipe 2D detections on inner frames of a few episodes per collector
(`publisher.collector_id`, the only device proxy: `source/rig_id` is null). `samples` collects them
(an HF job: byte ranges of the data file and the main video); the fit itself (`r4r.ego.selfcal`,
bystander-robust pairing) runs on the saved samples.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from r4r.ego.stereo_rows import RangeFile, decode
from r4r.ego.verify import inner_frames

if TYPE_CHECKING:
    from collections.abc import Callable

JOINTS = "publisher.observation.hand_unified.joints"
VALID = "publisher.observation.hand_unified.valid"


DELIVERED = [f"publisher.observation.state.hand_{s}_cam" for s in ("left", "right")] + [
    f"publisher.{s}_hand_mask" for s in ("left", "right")
]


def episode_hands(
    handle, episode: int, nan_mask_valid: bool = True
) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN001
    """Joints [T, 2, 21, 3] (main camera frame, OpenPose order) and validity [T, 2] of `episode`,
    in frame order, from an open data file: the export's unified hands when the file has them,
    else the publisher's camera-frame hands with the Human-1M adapter's validity (`human1m.load`)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from r4r.ego.hands import hand_valid, to_openpose

    pf = pq.ParquetFile(handle)
    unified = JOINTS in pf.schema_arrow.names
    groups = []
    for g in range(pf.num_row_groups):
        st = (
            pf.metadata.row_group(g)
            .column(pf.schema_arrow.get_field_index("episode_index"))
            .statistics
        )
        if st is None or (st.min <= episode <= st.max):
            groups.append(g)
    columns = [JOINTS, VALID] if unified else DELIVERED
    table = pf.read_row_groups(groups, columns=["episode_index", "frame_index", *columns])
    table = table.filter(pc.equal(table["episode_index"], episode)).sort_by("frame_index")

    def values(name: str) -> np.ndarray:
        flat = table[name].combine_chunks()
        while pa.types.is_fixed_size_list(flat.type) or pa.types.is_list(flat.type):
            flat = flat.flatten()
        return np.asarray(flat.to_numpy(zero_copy_only=False), np.float64)

    n = table.num_rows
    if unified:
        valid = np.asarray(
            table[VALID].combine_chunks().flatten().to_numpy(zero_copy_only=False), bool
        )
        return values(JOINTS).reshape(n, 2, 21, 3), valid.reshape(n, 2)
    joints = np.stack([values(DELIVERED[k]).reshape(n, 21, 3) for k in (0, 1)], 1)
    joints, present = to_openpose(joints, "openpose")
    masks = np.stack([values(DELIVERED[k]) for k in (2, 3)], 1)
    flags = (masks == 1) | (np.isnan(masks) & nan_mask_valid)
    return joints, hand_valid(flags, joints, present)


def samples(repo: str, path: str, tasks, video_path: str, data_path: str, fps: float, main: str,  # noqa: ANN001, PLR0913
            detector: Callable[[np.ndarray], np.ndarray], frames: int = 16, revision: str = "main") -> dict:  # fmt: skip
    """Hands and detections of each task episode (`tasks`: rows with episode, length, data chunk and
    file, main video chunk, file and start, sharing one data file): `{episode: {frames, hands,
    valid, detections}}`, or `{episode: {error}}`."""
    first = tasks.iloc[0]
    out: dict[int, dict] = {}
    name = data_path.format(chunk_index=int(first.dc), file_index=int(first.df))
    try:
        with RangeFile(repo, f"{path}/{name}", revision, block=2**21) as handle:
            hands = {
                int(t.episode): episode_hands(handle, int(t.episode)) for t in tasks.itertuples()
            }
    except Exception as error:  # noqa: BLE001
        return {
            int(t.episode): {"error": f"data {type(error).__name__}: {str(error)[:120]}"}
            for t in tasks.itertuples()
        }
    for t in tasks.itertuples():
        e = int(t.episode)
        joints, valid = hands[e]
        inner = inner_frames(len(joints), max(len(joints), 1))
        usable = [i for i in inner if valid[i].any()]
        if len(usable) < 3:
            out[e] = {"error": f"{len(usable)} frames with a valid hand"}
            continue
        chosen = [
            usable[int(k)]
            for k in np.linspace(0, len(usable) - 1, min(frames, len(usable))).round()
        ]
        chosen = sorted(set(chosen))
        video = video_path.format(
            video_key=f"observation.images.{main}", chunk_index=int(t.vc), file_index=int(t.vf)
        )
        try:
            import av

            with RangeFile(repo, f"{path}/{video}", revision) as h, av.open(h) as container:
                got = decode(container, [(float(t.vs), i) for i in chosen], fps, fmt="rgb24")
        except Exception as error:  # noqa: BLE001
            out[e] = {"error": f"video {type(error).__name__}: {str(error)[:120]}"}
            continue
        keep, dets = [], []
        for i in chosen:
            image = got.get(round(float(t.vs) + i / fps, 6))
            if image is None:
                continue
            keep.append(i)
            dets.append(detector(image).astype(np.float32))
        out[e] = {"frames": np.array(keep), "hands": np.where(valid[keep][..., None, None], joints[keep], np.nan).astype(np.float32),
                  "detections": dets, "size": None if not keep else got[round(float(t.vs) + keep[0] / fps, 6)].shape[:2]}  # fmt: skip
    return out
