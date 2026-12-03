"""Gen-HumanEgo (finerobotics/gen-humanego, -part2; GenRobot DAS-Ego headset, six double-sphere
fisheyes 1600×1300 delivered 512×416) with the upstream MCAP extraction (`r4r.ego.genego`, phase B).

Conventions (checked on overlays of inner frames, all six views, 2026-12-03):

- Calibration (upstream MCAP `/robot0/sensor/camera<k>/camera_info`, per recording): double sphere
  `D = fx fy cx cy xi alpha` at 1600×1300, `TBC` = body from camera optical frame `[x y z qx qy qz qw]`.
- Head: `/robot0/vio/eef_pose` (world: gravity-aligned z up, metric, origin at the start). The
  upstream chain (GenRobot das-datakit `scripts/project_hand_keypoints_to_mp4.py`):
  `T_world_camera = T_vio @ R_BODY @ T_b_c`. The head (OpenCV) is camera2, the main camera, so
  `world_from_head = T_vio @ R_BODY @ T_b_c2` and `head_from_camera<k> = inv(T_b_c2) @ T_b_ck`.
- Time: the VIO header stamp equals camera2's header stamp (root `publisher.camera2.header_ns`, exact
  to < 1 ms); a row takes the VIO sample nearest its camera2 stamp (reference stamp where camera2 is
  not present) within `MAX_DT_NS`, else NaN (the first and last frames have none).
- Hands: root `publisher.observation.hand_{left,right}.bone_global_xyz_xyzw` [21 × 7] (world, MediaPipe
  order) where the root has them (reference view camera2); else the MCAP `/robot0/handtracking/*`
  bones' `toGlobal` (equal to the root where both exist), matched on camera2's stamp exactly.
  Confidence: `/robot0/handtracking/scores_debug` `predScore`.
- Body: none.

The phase-B rows come from `sidecar()`: parquet files under `$R4R_GENEGO_SIDECAR` (rows of
`r4r.ego.genego.schema`, any number of files), loaded once per process.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.frames import from_pose7, invert
from r4r.ego.hands import hand_valid, to_openpose, unify
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, column, episode_meta, episode_rows, info

MAIN = "camera2"
R_BODY = np.eye(4)
R_BODY[:3, :3] = [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
MAX_DT_NS = 2_000_000  # VIO vs camera2 stamps agree to < 1 ms (p99 0.4 µs) where both exist
SIDES = ("left", "right")
CHAIN_REFERENCE = (
    "https://github.com/genrobot-ai/das-datakit/blob/main/scripts/project_hand_keypoints_to_mp4.py"
)
REFERENCES = (
    CHAIN_REFERENCE,
    "https://docs.genrobot.ai/guides/das-ego-data-introduction",
    "upstream MCAP /robot0/sensor/camera<k>/camera_info (genrobot2025/Gen-HumanEgo@3cca54ae)",
    "/tmp/blanchon1/ego/reports/gwb-lens.json (same DAS-Ego device, gen-humanwholebody)",
    "/tmp/blanchon1/ego/reports/genego-mediapipe.json",
)
# Recorded verdict (docs/ego-spec.md "Reliable values"): the per-recording device calibration, checked
# independently on the same device family (gen-humanwholebody: stereo epipolar 0.35-1.5 px native on
# every camera pair, hand reprojection vs MediaPipe 4.6-7.2 px at 512 with the focal scan minimal at
# 1.00) and here by overlays of the publisher's world hands on inner frames of all six views
VERDICT = {
    "verification": "verified",
    "verification_methods": [
        "hand overlay, all six views, inner frames (gen-humanego recordings-part1 and -part2, 2026-12-03)",
        "publisher hands vs MediaPipe, 3 episodes x 8 inner frames x 6 cameras: median 4.4-11.3 px at 512 "
        "(camera2 5.4-7.8), lag scan minimal at 0 (reports/genego-mediapipe.json)",
        "same device: stereo epipolar on every camera pair, MediaPipe hand reprojection, focal scan (gwb-lens.json)",
    ],
    "error_px": 2.0,
    # upstream licence, ShareAlike inherited by these features (coordinator 2026-12-03)
    "license": "cc-by-sa-4.0 (genrobot2025/Gen-HumanEgo)",
}
_SIDECAR: dict[str, dict] = {}  # recording id -> row (tests set it directly)
_INDEX: dict[str, tuple] = {}  # recording id -> (table, row): arrow tables, a row turned to Python on demand


def sidecar(recording_id: str) -> dict:
    """The phase-B row of a recording (KeyError when it is not in `$R4R_GENEGO_SIDECAR`). The
    files stay arrow tables (a part's MCAP hands as Python floats would take several GB per worker)."""
    if recording_id in _SIDECAR:
        return _SIDECAR[recording_id]
    if not _INDEX:
        import pyarrow.parquet as pq

        where = Path(os.environ["R4R_GENEGO_SIDECAR"])
        for f in sorted(where.rglob("*.parquet")):
            table = pq.read_table(f)
            hands = [len(v) for v in table["hand_left_t"].to_pylist()] if "hand_left_t" in table.column_names else None
            for i, (rid, err) in enumerate(zip(table["recording_id"].to_pylist(), table["error"].to_pylist(), strict=True)):
                n = hands[i] if hands else 0
                old = _INDEX.get(rid)
                # a recording extracted twice (a pilot, a retry): the row with hands wins
                if not err and (old is None or n > old[2]):
                    _INDEX[rid] = (table, i, n)
    table, i, _ = _INDEX[recording_id]
    return table.slice(i, 1).to_pylist()[0]


def nearest(times: np.ndarray, at: np.ndarray, max_dt: int) -> np.ndarray:
    """Index of the sample of sorted `times` nearest each of `at` (-1 when farther than `max_dt`)."""
    if len(times) == 0:
        return np.full(len(at), -1)
    j = np.clip(np.searchsorted(times, at), 1, max(len(times) - 1, 1))
    j = np.where(np.abs(times[j - 1] - at) <= np.abs(times[j] - at), j - 1, j)
    return np.where(np.abs(times[j] - at) <= max_dt, j, -1)


def double_sphere(c: dict, width: int, height: int) -> Lens:
    d = c["D"]
    assert c["model"] == "ds" and len(d) == 6, (c["model"], len(d))
    rich = Lens(model="double_sphere", fx=d[0], fy=d[1], cx=d[2], cy=d[3], coeffs=(d[4], d[5]),
                width=c["width"], height=c["height"])  # fmt: skip
    return rich.mapped(PixelMap.resize(c["width"], c["height"], width, height), width, height)


def load(root: Root, episode: int) -> EgoEpisode:
    meta = episode_meta(root, episode)
    features = info(root)["features"]
    keys = sorted(k.removeprefix("observation.images.") for k, v in features.items() if v["dtype"] == "video")
    assert MAIN in keys, f"no {MAIN} in {root.root}"
    keys = [MAIN, *(k for k in keys if k != MAIN)]
    x = sidecar(str(meta["source/recording_id"]))
    hand_cols = [f"publisher.observation.hand_{s}.{f}" for s in SIDES for f in ("bone_global_xyz_xyzw", "bone_present", "present", "valid")]
    rows = episode_rows(root, episode, [
        "publisher.source.primary_reference_header_ns", *(f"publisher.{k}.{f}" for k in keys for f in ("header_ns", "present")),
        *hand_cols,
    ])  # fmt: skip
    t = len(rows)
    cam2 = rows[f"publisher.{MAIN}.header_ns"].to_numpy().astype(np.int64)
    cam2_present = rows[f"publisher.{MAIN}.present"].to_numpy(bool)
    stamp = np.where(cam2_present, cam2, rows["publisher.source.primary_reference_header_ns"].to_numpy().astype(np.int64))

    # head: VIO at each row's stamp
    vio_t = np.asarray(x["vio_t"], np.int64)
    vio = np.asarray(x["vio_pose"], np.float64).reshape(-1, 7)
    j = nearest(vio_t, stamp, MAX_DT_NS)
    world_from_body = np.full((t, 4, 4), np.nan)
    world_from_body[j >= 0] = from_pose7(vio[j[j >= 0]], "xyzw")
    calib = {c["camera"]: c for c in json.loads(x["calib"]) if c["variant"] == "native"}
    if missing := [k for k in keys if k not in calib]:
        raise ValueError(f"no camera_info for {missing}")
    body_from = {k: from_pose7(np.asarray(calib[k]["TBC"], np.float64), "xyzw") for k in keys}
    world_from_head = world_from_body @ R_BODY @ body_from[MAIN]

    cameras = []
    for k in keys:
        height, width = features[f"observation.images.{k}"]["shape"][:2]
        mount = invert(body_from[MAIN]) @ body_from[k]
        cameras.append(Camera(key=k, lens=double_sphere(calib[k], width, height), source="upstream",
                              head_from_camera=np.eye(4) if k == MAIN else mount,
                              calibration_info={"T_b_c": calib[k]["TBC"], "frame_id": calib[k]["frame_id"],
                                                **VERDICT, "references": list(REFERENCES)}))  # fmt: skip

    # hands (world), root first, MCAP where the root has none
    world = np.full((t, 2, 21, 3), np.nan)
    present = np.zeros((t, 2, 21), bool)
    flag = np.zeros((t, 2), bool)
    source = []
    for s, side in enumerate(SIDES):
        p = f"publisher.observation.hand_{side}"
        root_has = rows[f"{p}.present"].to_numpy(bool)
        if root_has.any():
            bones = column(rows, f"{p}.bone_global_xyz_xyzw", 147).reshape(-1, 21, 7)[..., :3]
            world[root_has, s] = bones[root_has]
            present[root_has, s] = np.stack(rows[f"{p}.bone_present"].to_numpy())[root_has].astype(bool)
            flag[root_has, s] = rows[f"{p}.valid"].to_numpy(bool)[root_has]
            source.append(f"{side}: root")
        ht = np.asarray(x.get(f"hand_{side}_t") or [], np.int64)
        if len(ht) and not root_has.all():
            k = nearest(ht, cam2, 0)
            use = (k >= 0) & ~root_has & cam2_present
            xyz = np.asarray(x[f"hand_{side}_xyz"], np.float64).reshape(-1, 21, 3)
            world[use, s] = xyz[k[use]]
            present[use, s] = True
            flag[use, s] = np.asarray(x[f"hand_{side}_valid"], bool)[k[use]]
            source.append(f"{side}: mcap {use.mean():.3f}")
    world, _ = to_openpose(world, "openpose")
    head_from_world = invert(world_from_head)
    joints = world @ np.swapaxes(head_from_world[:, None, :3, :3], -1, -2) + head_from_world[:, None, None, :3, 3]
    valid = hand_valid(flag, joints, present)
    score_t = np.asarray(x["score_t"], np.int64)
    ks = nearest(score_t, cam2, 0)
    confidence = np.full((t, 2), np.nan)
    for s, side in enumerate(SIDES):
        sc = np.asarray(x[f"score_{side}"], np.float64)
        confidence[ks >= 0, s] = sc[ks[ks >= 0]]

    tracked = np.isfinite(world_from_head).all((-1, -2))
    return EgoEpisode(
        dataset=f"gen-humanego-{root.root.split('/')[-1]}",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=world_from_head,
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=True,
        metric=True,
        cameras=tuple(cameras),
        hands=unify(joints, present, valid, confidence),
        hand_source="publisher:gen-humanego DFM hands (21 bones, world; root columns, else upstream MCAP /robot0/handtracking)",
        notes={
            "source_frame": "DAS-Ego VIO world (z up, gravity, metric, origin at the start); body FLU at the IMU; "
                            "T_world_camera = T_vio @ R_BODY @ T_b_c (GenRobot das-datakit)",
            "head": f"{MAIN} optical frame",
            "recording_id": str(meta["source/recording_id"]),
            "upstream_member": str(meta["source/member"]),
            "vio_tracked_fraction": float(tracked.mean()),
            "vio_dt_ns_max": int(np.abs(vio_t[j[j >= 0]] - stamp[j >= 0]).max(initial=0)),
            "hands": source,
            "native_size": [calib[MAIN]["width"], calib[MAIN]["height"]],
            "license": VERDICT["license"],
        },
    )
