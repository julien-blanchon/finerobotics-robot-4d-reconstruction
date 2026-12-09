"""Stereo-550 (FPV Labs): left eye of a head-worn 1280×720 stereo pair, calibration only (reports/g2.md).

- Intrinsics: upstream `fpvlabs/stereo-550/<user>/<session>/calibration.json` `left`
  (`camera_matrix`, radtan `k1 k2 p1 p2 k3`, chessboard calibration at 1280×720), joined on the
  root's `source/session_id`; the user folder is found by listing the 25 user folders once. The
  delivered `ego` video is the left eye resized to 512×288. The spec's pinhole drops `p1 p2`
  (`fit_residual_px`). The radial polynomial is only valid inside its fold (normalised r ≈ 1.25 on
  the checked session): the image's left/right edge columns are past it, outside the chessboard
  coverage, and have no ray.
- Pose: none (the upstream has a 180 Hz IMU only). Hands: none.
"""

from __future__ import annotations

import functools
import json

import numpy as np

from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.hands import none
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, episode_meta, filesystem, info

UPSTREAM = "fpvlabs/stereo-550"
KEY = "ego"


@functools.cache
def sessions(revision: str) -> dict[str, str]:
    """Upstream folder `<user>/<session>` of each session id."""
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
    with filesystem().open(f"datasets/{UPSTREAM}@{revision}/{path}/calibration.json") as handle:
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
    t = int(meta["length"])
    return EgoEpisode(
        dataset="stereo-550",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=np.full((t, 4, 4), np.nan),
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=False,
        metric=True,
        cameras=(Camera(key=KEY, lens=lens, source="upstream", head_from_camera=np.eye(4)),),
        hands=none(t),
        hand_source="none",
        notes={
            "session": session,
            "device": cal.get("device"),
            "upstream_path": sessions(revision)[session],
            "calibration_error_px": left.get("calibration_error"),
            "stereo_rms_px": cal.get("stereo", {}).get("rms_error"),
            "baseline_mm": cal.get("stereo", {}).get("baseline_mm"),
            "pose": "none (IMU only upstream)",
            "hands": "none",
        },
    )
