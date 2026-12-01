"""TouchScale (2077AI): Orbbec head RGB-D, two wrist D405, tactile gloves; head K only (reports/g3.md).

- Head intrinsics: `observation.camera.head.intrinsics` [fx fy cx cy] in delivered pixels (512×288),
  per episode (device), = upstream `head_param.json` / `kalibr_parameters.yaml` `cam0` ×0.4
  (1280×720). Upstream distortion is zero on purpose: the Orbbec delivers RGB registered to depth
  and undistorted on the device (the black corners of the video are that warp), so the
  pinhole is exact.
- Upstream files sit in 2.5 GB WebDataset shards (`metadata/episodes.parquet` names the shard);
  `head_param` reads one 711-byte member by walking the tar headers with range requests.
- Wrist cameras (RealSense D405): no intrinsics anywhere (not in `episode.h5`, `kalibr`, or the
  root): NaN. Pose: none (head IMU only). Hands: none (the `*_hand_data.npz` are tactile arrays).
"""

from __future__ import annotations

import functools
import json
import tarfile

import numpy as np
import pandas as pd

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.hands import none
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, column, episode_meta, episode_rows, filesystem, info

UPSTREAM = "2077AIDataFoundation/TouchScale"
SOURCE_SIZE = (1280, 720)
HEAD = "head"
WRISTS = ("wrist_left", "wrist_right")
TAR_BLOCK = 512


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


def load(root: Root, episode: int, *, check_upstream: bool = True) -> EgoEpisode:
    """The canonical episode of the TouchScale root (with `check_upstream`, the root K against upstream)."""
    meta = episode_meta(root, episode)
    rows = episode_rows(root, episode, ["observation.camera.head.intrinsics"])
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
        "pose": "none (IMU only)",
        "hands": "none (tactile gloves)",
        "wrist_cameras": "no intrinsics",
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
    unknown = Lens(
        model="pinhole",
        fx=np.nan,
        fy=np.nan,
        cx=np.nan,
        cy=np.nan,
        coeffs=(np.nan,) * 3,
        width=width,
        height=height,
    )
    t = len(rows)
    return EgoEpisode(
        dataset="touchscale",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=np.full((t, 4, 4), np.nan),
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=False,
        metric=True,
        cameras=(
            Camera(key=HEAD, lens=lens, source="recorded", head_from_camera=np.eye(4)),
            *(Camera(key=w, lens=unknown, source="none", head_from_camera=None) for w in WRISTS),
        ),
        hands=none(t),
        hand_source="none",
        notes=notes,
    )
