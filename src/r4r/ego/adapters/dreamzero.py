"""DreamZero EgoVerse-360 pretrain: the EgoVerse mecka clips re-encoded, lens and hands inherited.

The root has no calibration, pose or hands (`action` is a 32-d latent, `observation.state` 0), but
each episode is an EgoVerse mecka clip (reports/g2.md):

- match: `publisher.source_episode_uid` equals mecka's `source/episode_uid` (exact); the task text
  is the same and the clip is one frame shorter (mecka's last frame is dropped);
- alignment: frame `i` here is mecka frame `i` (images checked: offset 0 has the smallest pixel
  difference, ±1 frame is 2–4× worse);
- no twin (~2.6 % of clips: their uid is not in the finerobotics mecka root): the mecka K (constant
  over all 41,610 mecka episodes, per-episode stats min = max) with hands NaN;
- distortion 0 checked: straight-edge fits (`rago.plumb`, focal held, 24 episodes × 3 frames,
  mecka twice and DreamZero once) give k1 -0.002 to -0.019, k2 ≈ 0, chain residual 0.38 → 0.38 px:
  the edges are already straight; the wide view (104° HFOV) only looks bent;
- mecka (`finerobotics/egoverse` `datasets/mecka`): a constant pinhole in
  `observation.hand_pose.camera` `[fx fy cx cy W H]` (delivered 512×288, distortion 0); hands in
  the camera frame (OpenCV, metres) as `observation.hand_pose.<side>_<joint>` with only the wrist
  and the five tips valid (`*_joint_valid`), `*_valid` per hand.
- head pose and per-episode K (2026-12-02): EgoVerse's own mecka zarr of the same uid
  (`r4r.ego.egoverse_store`, `processed_v3/mecka/{freeform,flagship}/<uid>.zarr`, frame i = row i,
  the zarr one frame longer), as the egoverse mecka root (`adapters.egoverse`): world_from_camera,
  gravity z-up, metric, jump frames NaN, recorded K scaled to 512×288. The 914 clips without a
  twin have no EgoVerse record either: pose NaN, mecka constant K, no hands.
"""

from __future__ import annotations

import functools
import os

import numpy as np
import pyarrow.parquet as pq

from r4r.ego import egoverse_store
from r4r.ego.adapters.egoverse import QA, calibration_info, head_track, recorded_lens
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
# the mecka root at a revision that exists (squashes drop the earlier ones; delivered hand
# columns are the same at every revision): egoverse's head after its 2026-12-02 pose redo
MECKA = Root(
    repo="finerobotics/egoverse",
    root="datasets/mecka",
    revision=os.environ.get("R4R_DREAMZERO_MECKA_REVISION", "eda9790dc26ea63dc23d9d778a476b8bb3378d86"),
)
SIDES = ("left", "right")
# Mecka's pinhole `fx fy cx cy` at 512×288: one value over the whole root (episode stats)
MECKA_K = (201.28799438476562, 199.0399932861328, 255.6959991455078, 145.8000030517578)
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
    twin = mecka_by_uid().get(uid)
    length = len(rows)
    if twin is None:
        lens = Lens(
            model="pinhole",
            fx=MECKA_K[0],
            fy=MECKA_K[1],
            cx=MECKA_K[2],
            cy=MECKA_K[3],
            coeffs=(0.0, 0.0, 0.0),
            width=512,
            height=288,
        )
        joints = np.full((length, 2, 21, 3), np.nan)
        present = np.zeros((length, 2, 21), bool)
        flags = np.zeros((length, 2), bool)
        twin_note = "none: uid not in the mecka root (mecka constant K, no hands)"
    else:
        twin_meta = episode_meta(MECKA, twin)
        assert list(twin_meta["tasks"]) == list(meta["tasks"]), (episode, twin)
        assert int(twin_meta["length"]) == length + 1, (length, twin_meta["length"])
        twin_rows = episode_rows(MECKA, twin, HAND_COLUMNS)
        lens, joints, present, flags = mecka_lens_and_hands(twin_rows, length)
        assert np.allclose(lens.vector[:4], MECKA_K), lens
        twin_note = f"{MECKA.repo}@{MECKA.revision}/{MECKA.root} episode {twin}"
    height, width = info(root)["features"][f"observation.images.{KEY}"]["shape"][:2]
    assert (lens.width, lens.height) == (width, height), (lens, width, height)
    valid = hand_valid(flags, joints, present)
    record = egoverse_store.lookup(uid)
    world_from_head = np.full((length, 4, 4), np.nan)
    pose_notes: dict = {"pose": "none in the EgoVerse store"}
    source = "upstream"
    if record is not None and record["total_frames"] != length + 1:  # zarr reprocessed: not aligned
        pose_notes = {"pose": f"none: EgoVerse zarr {record['prefix']} has {record['total_frames']} frames, "
                              f"this clip {length} (+1 expected; reprocessed upstream)"}  # fmt: skip
        record = None
    if record is not None:
        world_from_head, pose_notes = head_track(record, 0, length)
        k = recorded_lens(record, width, height, "mecka")
        if k is not None:
            lens = lens.with_vector(np.array([*k, 0.0, 0.0, 0.0]))
            source = "recorded"
        pose_desc = (
            f"none: {pose_notes['frozen_reason']}"
            if pose_notes.get("frozen_slam")
            else "EgoVerse obs_head_pose (world_from_camera, wxyz, z-up)"
        )
        pose_notes |= {"egoverse_prefix": record["prefix"], "frame_offset": 0, "lag_s": 0.0,
                       "pose": pose_desc}  # fmt: skip
    return EgoEpisode(
        dataset="dreamzero-egoverse-360-pretrain",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_head,
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=True,
        metric=True,
        cameras=(Camera(key=KEY, lens=lens, source=source, head_from_camera=np.eye(4),
                        calibration_info=calibration_info({"mecka"}), role="ego"),),
        hands=unify(joints, present, valid, None),
        hand_source="egoverse-mecka:observation.hand_pose (wrist + 5 tips), camera frame",
        notes={
            "twin": twin_note,
            "uid": uid,
            "frame_offset": 0,
            "valid_fraction": valid.mean(0).tolist(),
            **pose_notes,
            "base_qa": QA,
        },
    )
