"""RekaDaily-10k: phone and action-camera videos letterboxed into 512×384; no lens, pose or hands.

Only the raster geometry is known (reports/g1.md, checked on frames):

- `source/source_width/height` are the stored dimensions; the delivered picture is always the
  landscape reading (`max × min`, portrait-stored phone clips are shown landscape), scaled to fit
  512×384 and centred: 16:9 sources fill 512×288 between 48 px bars, 4:3 sources fill the frame,
  19.5:9 sources 512×236 between ~74 px bars;
- a few small sources (e.g. some 480×360) carry their own black bars inside the picture, so the
  measured content box can be smaller than the geometry says (`samples` measures it).

Intrinsics, distortion, pose and hands stay NaN. `notes.pixel_map` is the affine map from source
to delivered pixels, so a later per-video calibration in source pixels maps straight to the
delivered raster (`Lens.mapped`).
"""

from __future__ import annotations

import numpy as np

from r4r.ego.adapters.hubego import no_hands
from r4r.ego.episode import Camera, EgoEpisode
from r4r.ego.lens import Lens, PixelMap
from r4r.ego.source import Root, episode_meta, info

KEY = "ego"


def letterbox(source_w: int, source_h: int, width: int, height: int) -> tuple[PixelMap, dict]:
    """Source→delivered pixel map of a landscape fit-and-centre letterbox, and the content box."""
    w, h = max(source_w, source_h), min(source_w, source_h)
    scale = min(width / w, height / h)
    content_w, content_h = w * scale, h * scale
    left, top = (width - content_w) / 2, (height - content_h) / 2
    pixel_map = PixelMap.resize(w, h, content_w, content_h).then(PixelMap.pad(left, top))
    box = {
        "left": left,
        "top": top,
        "width": content_w,
        "height": content_h,
        "source": [w, h],
        "stored": [source_w, source_h],
    }
    return pixel_map, box


def load(root: Root, episode: int) -> EgoEpisode:
    """The canonical episode of a RekaDaily clip (raster geometry only)."""
    meta = episode_meta(root, episode)
    height, width = info(root)["features"][f"observation.images.{KEY}"]["shape"][:2]
    pixel_map, box = letterbox(
        int(meta["source/source_width"]), int(meta["source/source_height"]), width, height
    )
    length = int(meta["length"])
    unknown = Lens(
        model="pinhole",
        fx=np.nan,
        fy=np.nan,
        cx=np.nan,
        cy=np.nan,
        coeffs=(0.0, 0.0, 0.0),
        width=width,
        height=height,
    )
    return EgoEpisode(
        dataset="rekadaily-10k",
        episode=episode,
        fps=float(info(root)["fps"]),
        world_from_head=np.full((length, 4, 4), np.nan),
        world_up=np.array([0.0, 0.0, 1.0]),
        gravity_aligned=False,
        metric=False,
        cameras=(Camera(key=KEY, lens=unknown, source="none", head_from_camera=np.eye(4)),),
        hands=no_hands(length),
        hand_source="none",
        notes={
            "letterbox": box,
            "pixel_map": [pixel_map.ax, pixel_map.bx, pixel_map.ay, pixel_map.by],
            "source_fps": float(meta["source/source_fps"]),
            "collector": meta.get("source/collector_id"),
        },
    )
