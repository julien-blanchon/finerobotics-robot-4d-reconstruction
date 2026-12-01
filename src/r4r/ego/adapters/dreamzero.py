"""DreamZero EgoVerse-360 pretrain: the EgoVerse mecka clips re-encoded, lens and hands inherited.

The root has no calibration, pose or hands (`action` is a 32-d latent, `observation.state` 0), but
each episode is an EgoVerse mecka clip (reports/g2.md):

- match: `publisher.source_episode_uid` equals mecka's `source/episode_uid` (exact); the task text
  is the same and the clip is one frame shorter (mecka's last frame is dropped);
- alignment: frame `i` here is mecka frame `i` (images checked: offset 0 has the smallest pixel
  difference, ±1 frame is 2–4× worse);
- mecka (`finerobotics/egoverse` `datasets/mecka`): a constant pinhole in
  `observation.hand_pose.camera` `[fx fy cx cy W H]` (delivered 512×288, distortion 0); hands in
  the camera frame (OpenCV, metres) as `observation.hand_pose.<side>_<joint>` with only the wrist
  and the five tips valid (`*_joint_valid`), `*_valid` per hand. No head pose.
"""

from __future__ import annotations

import functools

import numpy as np
import pyarrow.parquet as pq

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.hands import OPENPOSE, hand_valid, unify
from r4r.ego.lens import Lens
from r4r.ego.source import (
    Root,
    _episode_files,
    column,
    episode_meta,
    episode_rows,
    filesystem,
    info,
)

KEY = "front"
MECKA = Root(
    repo="finerobotics/egoverse",
    root="datasets/mecka",
    revision="fa03c2d9eecec3d62976df88258a4de3a92f275e",
)
SIDES = ("left", "right")
HAND_COLUMNS = (
    "observation.hand_pose.camera",
    "observation.hand_pose.camera_distortion",
    *(f"observation.hand_pose.{s}_{n}" for s in SIDES for n in OPENPOSE),
    *(f"observation.hand_pose.{s}_joint_valid" for s in SIDES),
    *(f"observation.hand_pose.{s}_valid" for s in SIDES),
)


@functools.cache
def mecka_by_uid(mecka: Root = MECKA) -> dict[str, int]:
    """Mecka episode index of each `source/episode_uid`."""
    out: dict[str, int] = {}
    for name, _, _ in _episode_files(mecka):
        table = pq.read_table(
            name, columns=["episode_index", "source/episode_uid"], filesystem=filesystem()
        )
        indices = table["episode_index"].to_pylist()
        out |= dict(zip(table["source/episode_uid"].to_pylist(), indices, strict=True))
    return out


def mecka_lens_and_hands(
    rows: object, length: int
) -> tuple[Lens, np.ndarray, np.ndarray, np.ndarray]:
    """Mecka's pinhole and hands: joints [T, 2, 21, 3], joint presence [T, 2, 21], flag [T, 2]."""
    camera = column(rows, "observation.hand_pose.camera", 6)
    distortion = column(rows, "observation.hand_pose.camera_distortion", 4)
    assert np.allclose(camera, camera[0]) and not np.any(distortion), "constant pinhole expected"
    fx, fy, cx, cy, width, height = camera[0]
    lens = Lens(
        model="pinhole",
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        coeffs=(0.0, 0.0, 0.0),
        width=int(width),
        height=int(height),
    )
    joints = np.stack(
        [
            np.stack([column(rows, f"observation.hand_pose.{s}_{n}", 3) for n in OPENPOSE], 1)
            for s in SIDES
        ],
        1,
    )[:length]
    present = np.stack(
        [column(rows, f"observation.hand_pose.{s}_joint_valid", 21) > 0 for s in SIDES], 1
    )[:length]
    flags = np.stack(
        [
            rows[f"observation.hand_pose.{s}_valid"].map(lambda v: bool(np.ravel(v)[0])).to_numpy()
            for s in SIDES
        ],
        1,
    )[:length]
    return lens, joints, present, flags


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of a DreamZero clip, from its EgoVerse mecka twin."""
    meta = episode_meta(root, episode)
    rows = episode_rows(root, episode, ("publisher.source_episode_uid",))
    uids = set(rows["publisher.source_episode_uid"])
    assert len(uids) == 1, uids
    uid = uids.pop()
    twin = mecka_by_uid()[uid]
    twin_meta = episode_meta(MECKA, twin)
    length = len(rows)
    assert list(twin_meta["tasks"]) == list(meta["tasks"]), (episode, twin)
    assert int(twin_meta["length"]) == length + 1, (length, twin_meta["length"])
    twin_rows = episode_rows(MECKA, twin, HAND_COLUMNS)
    lens, joints, present, flags = mecka_lens_and_hands(twin_rows, length)
    height, width = info(root)["features"][f"observation.images.{KEY}"]["shape"][:2]
    assert (lens.width, lens.height) == (width, height), (lens, width, height)
    valid = hand_valid(flags, joints, present)
    return EgoEpisode(
        dataset="dreamzero-egoverse-360-pretrain",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=np.full((length, 4, 4), np.nan),
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=False,
        metric=False,
        cameras=(Camera(key=KEY, lens=lens, source="upstream", head_from_camera=np.eye(4)),),
        hands=unify(joints, present, valid, None),
        hand_source="egoverse-mecka:observation.hand_pose (wrist + 5 tips), camera frame",
        notes={
            "twin": f"{MECKA.repo}@{MECKA.revision}/{MECKA.root} episode {twin}",
            "uid": uid,
            "frame_offset": 0,
            "length": [length, int(twin_meta["length"])],
            "valid_fraction": valid.mean(0).tolist(),
        },
    )
