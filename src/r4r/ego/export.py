"""Export the unified egocentric features (docs/ego-spec.md) into a LeRobot v3 root.

The root's own files stay as they are: each data file gains the per-frame features (same rows,
same order, every delivered column unchanged), `meta/episodes` gains each new feature's
`stats/<feature>/<stat>` and the per-episode `r4r/*` columns, `meta/info.json` the features with
their info blocks (the video features' `camera.*` keys, the lens `camera.calibration`) and an
`r4r_ego` provenance block, `meta/stats.json` the new features' statistics. Videos are never
read or written.

1. `convert_file`: one data file of a root copied locally at a pinned revision
   (`source.Root(local=...)`): every episode through its family's adapter and `episode.convert`;
   writes the data file and `.parts/<chunk>-<file>.parquet` (the episodes' new `meta/episodes`
   columns) and `.json` (counts, the features written). An episode whose adapter fails is
   written NaN (bool features false) with `r4r/error`.
2. `finalize`: the parts of every data file into `meta/episodes`, `meta/info.json` and
   `meta/stats.json`; refuses when a data file's part is missing or the files disagree on the
   features.
3. `check`: a written root against its source (rows, delivered columns, schema).
"""

from __future__ import annotations

import datetime
import json
import math
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from r4r.ego.episode import HAND_PREFIX, convert
from r4r.ego.frames import to_pose7
from r4r.ego.hands import MANO_NOT_FITTED, OPENPOSE, WRIST_FRAME

if TYPE_CHECKING:
    from collections.abc import Callable

    from r4r.ego.episode import EgoEpisode
    from r4r.ego.mano import ManoModel
    from r4r.ego.source import Root

FORMAT = "r4r-ego/1"
SOMAX_PREFIX = "publisher.observation.hand_unified.somax."
EGO_FEATURE_PREFIXES = ("observation.base.", "observation.camera.", "observation.ee.",
                        "publisher.observation.hand_unified", "publisher.observation.body_unified")  # fmt: skip
# the video features' keys an ego export writes (`finalize`)
EGO_VIDEO_KEYS = ("camera.lens", "camera.calibrated", "camera.calibration", "camera.pose_key",
                  "camera.intrinsics_key", "camera.distortion_key", "camera.extrinsics_frame", "camera.link")  # fmt: skip


# root-level keys of an orientation-only head (`EgoEpisode.orientation`); the rest (lag_s, fit
# figures) is per episode, in `r4r/record` base.orientation
ORIENTATION_SHARED = ("source", "sensor", "yaw", "position", "camera_from_imu", "filter", "rate", "vs_200hz_deg",
                      "lag_method", "camera_from_imu_per_device", "verification")
# where the per-episode IMU-vs-video lag lives (docs/ego-spec.md: `lag_s` for IMU poses)
LAG_S_INFO = ("per episode: meta/episodes r4r/record base.orientation.lag_s (s; the IMU time of a frame is "
              "its time + lag_s, removed before sampling), lag_fit (the fit), lag_flag (when not measured)")


def previous_ego(info: dict) -> set[str]:
    """The features an earlier ego export of this root wrote (a redo replaces them): ego-named
    features carrying our info block (`frame` / `layout`); a delivered column of an ego name
    (TouchScale's head intrinsics, info `{}`) is not one."""
    if "r4r_ego" not in info:
        return set()
    return {
        n for n, f in info["features"].items()
        if n.startswith(EGO_FEATURE_PREFIXES) and {"frame", "layout"} & set(f.get("info") or {})
        and not n.startswith(SOMAX_PREFIX)  # the SOMA-X pass's columns are not this export's
    }  # fmt: skip


def delivered_info(info: dict) -> dict:
    """`meta/info.json` as delivered, before an earlier ego export (features, video `camera.*`
    keys from `r4r_ego.replaced_video_info`, no `r4r_ego`); unchanged for a root never exported."""
    if "r4r_ego" not in info:
        return info
    out = json.loads(json.dumps(info))
    ours = previous_ego(info)
    out["features"] = {n: f for n, f in out["features"].items() if n not in ours}
    replaced = info["r4r_ego"].get("replaced_video_info", {})
    for key, f in out["features"].items():
        if f.get("dtype") == "video" and isinstance(f.get("info"), dict):
            kept = {k: v for k, v in f["info"].items() if k not in EGO_VIDEO_KEYS}
            f["info"] = kept | replaced.get(key, {})
    for name, before in info["r4r_ego"].get("replaced_features", {}).items():
        out["features"][name] = before
    del out["r4r_ego"]
    return out


def previous_episode_columns(columns: list[str], info: dict) -> list[str]:
    """`meta/episodes` columns an earlier ego export wrote (`r4r/*`, its features' stats)."""
    if "r4r_ego" not in info:
        return []
    ours = previous_ego(info)
    return [c for c in columns
            if (c.startswith("r4r/") and not c.startswith("r4r/somax/"))
            or (c.startswith("stats/") and c.split("/")[1] in ours)]  # fmt: skip
PARTS = ".parts"
QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)  # LeRobot's (as r4r.merge)
POSE_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]
MANO_SOURCE = "NTUYWANG103/ViDiHand@23cf80c2 ManoModel.joint2mano (r4r.ego.mano)"


# ego_roots.json family -> adapter module (`r4r.ego.adapters.<module>`); others: the family's own name.
# Adapters that need more than (root, episode) (human1m's self-calibrated roots `self_k`,
# robocap's detector) take their defaults here.
FAMILY_MODULES = {
    "stera-10m": "stera", "human-1m-100k": "human1m", "openaoe-2000h": "openaoe",
    "robocap-10k": "robocap", "hubego-100k": "hubego", "rekadaily-10k": "rekadaily",
    "dreamzero-egoverse-360-pretrain": "dreamzero", "xperience-10m": "xperience",
    "stereo-550": "stereo550", "gen-humanego": "genego", "gen-humanwholebody": "genwb",
}  # fmt: skip


def adapter(family: str) -> Callable[[Root, int], EgoEpisode]:
    """The family's adapter (`r4r.ego.adapters.<module>.load`)."""
    import importlib

    module = FAMILY_MODULES.get(family, family)
    load = importlib.import_module(f"r4r.ego.adapters.{module}").load
    if module == "robocap":  # the published K only: self-calibrating the rest (~4 %) is a later pass
        return importlib.import_module("r4r.ego.adapters.robocap").load_published
    if module == "touchscale":  # the upstream K cross-check (samples) reads upstream per episode
        import functools

        return functools.partial(load, check_upstream=False)
    return load


# -- 1. one data file ----------------------------------------------------------------------


def _spans(order: np.ndarray, name: str) -> dict[int, tuple[int, int]]:
    cuts = np.flatnonzero(np.diff(order)) + 1
    starts, stops = [0, *cuts.tolist()], [*cuts.tolist(), len(order)]
    spans = {int(order[a]): (a, b) for a, b in zip(starts, stops, strict=True)}
    if len(spans) != len(starts):
        raise ValueError(f"{name}: an episode's rows are not contiguous")
    return spans


def column(values: np.ndarray) -> pa.Array:
    """`[T, *shape]` values as LeRobot stores a feature: a scalar for `[1]`, nested fixed-size
    lists for one or two dimensions, variable-length nested lists for three or more (HF
    datasets' Array3D storage: a 3-level fixed-size list segfaults `Dataset.from_parquet` with
    LeRobot's episode filter over files of several row groups, 2026-12-01); float32, or bool."""
    kind = pa.bool_() if values.dtype == np.bool_ else pa.float32()
    shape = values.shape[1:]
    flat = pa.array(values.reshape(-1), kind)
    if tuple(shape) == (1,):
        return flat
    for size in reversed(shape):
        flat = pa.FixedSizeListArray.from_arrays(flat, size)
    return variable_lists(flat) if len(shape) >= 3 else flat


def variable_lists(array: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    """Nested fixed-size lists cast to variable-length nested lists (same values)."""

    def var(kind: pa.DataType) -> pa.DataType:
        if pa.types.is_fixed_size_list(kind) or pa.types.is_list(kind):
            return pa.list_(var(kind.value_type))
        return kind

    return array.cast(var(array.type))


def retype_file(source: Path, target: Path) -> list[str]:
    """`source` written to `target` with every 3-level fixed-size list column as variable-length
    lists (`column`), row groups kept; every column checked equal to the source (values, nulls;
    the retyped ones through `variable_lists`). Returns the retyped columns ([]: nothing to do,
    `target` not written)."""
    handle = pq.ParquetFile(source)
    schema = handle.schema_arrow
    names = [f.name for f in schema if needs_retype(f.type)]
    if not names:
        return []
    fields = [pa.field(f.name, variable_lists(pa.array([], f.type)).type) if f.name in names else f for f in schema]
    new_schema = pa.schema(fields, metadata=schema.metadata)
    partial = target.with_name(f".{target.name}.partial")
    with pq.ParquetWriter(partial, new_schema, compression="zstd") as writer:
        for i in range(handle.num_row_groups):
            group = handle.read_row_group(i)
            for name in names:
                group = group.set_column(group.column_names.index(name), name, variable_lists(group[name]))
            writer.write_table(group, row_group_size=group.num_rows)
    before, after = pq.read_table(source), pq.read_table(partial)
    if before.num_rows != after.num_rows or before.column_names != after.column_names:
        raise ValueError(f"{source}: rows or columns changed by the retype")
    for name in before.column_names:
        expected = variable_lists(before[name]) if name in names else before[name]
        if not same(after[name], expected):
            raise ValueError(f"{source}: column {name} changed by the retype")
    partial.rename(target)
    return names


def needs_retype(kind: pa.DataType) -> bool:
    """A column of three or more nested fixed-size list levels (see `column`)."""
    depth = 0
    while pa.types.is_fixed_size_list(kind):
        depth += 1
        kind = kind.value_type
    return depth >= 3


def episode_stats(value: np.ndarray) -> dict[str, list]:
    """LeRobot's per-feature statistics over the frames, NaN ignored (null when none)."""
    import warnings

    flat = value.reshape(len(value), -1).astype(np.float64)
    shape = value.shape[1:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        found = {
            "min": np.nanmin(flat, 0) if len(flat) else flat.sum(0) * np.nan,
            "max": np.nanmax(flat, 0) if len(flat) else flat.sum(0) * np.nan,
            "mean": np.nanmean(flat, 0),
            "std": np.nanstd(flat, 0),
            **dict(zip((f"q{round(q * 100):02d}" for q in QUANTILES), _nanquantiles(flat, QUANTILES), strict=True)),
        }
    out = {k: _nulls(v.reshape(shape) if tuple(shape) != (1,) else v) for k, v in found.items()}
    # frames with a value (any component finite): a hand the source never has (HRDexDB's left)
    # is NaN in its components only, and the root's statistics weigh each component apart
    out["count"] = [int(np.isfinite(flat).any(1).sum())]
    return out


def _nanquantiles(flat: np.ndarray, qs) -> list[np.ndarray]:  # noqa: ANN001
    """`np.nanquantile(flat, q, 0)` (linear) for every q, vectorised over the columns: one sort
    (NaN last) instead of numpy's per-column loop (3 s of a 12 s data file, 2026-12-02)."""
    ordered = np.sort(flat, 0)
    count = np.isfinite(flat).sum(0)
    columns = np.arange(flat.shape[1])
    out = []
    for q in qs:
        pos = q * np.maximum(count - 1, 0)
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, np.maximum(count - 1, 0))
        frac = pos - lo
        a, b = ordered[lo, columns], ordered[hi, columns]
        value = a + (b - a) * frac
        value = np.where(frac == 0, a, value)
        out.append(np.where(count > 0, value, np.nan))
    return out


def _nulls(value: np.ndarray) -> list:
    if value.ndim <= 1:
        return [float(v) if np.isfinite(v) else None for v in value.reshape(-1)]
    return [_nulls(v) for v in value]


def _empty(shape: tuple[int, ...], dtype: str, rows: int) -> np.ndarray:
    if dtype == "bool":
        return np.zeros((rows, *shape), np.bool_)
    return np.full((rows, *shape), np.nan, np.float32)


def _episode_columns(meta: dict, columns: dict[str, np.ndarray] | None = None) -> dict[str, object]:
    """The `meta/episodes` `r4r/*` values of one converted episode (a camera fixed in the scene,
    link `world`: its pose in the episode frame, as output-spec.md says)."""
    out: dict[str, object] = {
        "r4r/error": None,
        **({"r4r/hands/scale_factor": [float(x) for x in meta["notes"]["hand_scale_factor"]]}
           if "hand_scale_factor" in meta.get("notes", {}) else {}),
        **({"r4r/hands/mano_fit_mm": float(meta["hands"]["mano_fit_mm"]["median"])}
           if columns and f"{HAND_PREFIX}.mano.valid" in columns else {}),
        "r4r/base/tracked_fraction": float(meta["base"]["tracked_fraction"]),
        "r4r/hands/valid_fraction": [float(x) for x in meta["hands"]["valid_fraction"]],
        "r4r/record": dumps(meta),
    }
    for cam, c in meta["cameras"].items():
        link = c.get("link_from_camera")
        world = columns.get(f"observation.camera.{cam}.pose") if columns else None
        if c.get("link") == "world" and world is not None and np.isfinite(world).all(1).any():
            pose = world[np.isfinite(world).all(1)][0].astype(np.float64).tolist()
        elif isinstance(link, list):
            pose = to_pose7(np.asarray(link, np.float64)).tolist()
        else:  # None (not rigid on the head) or per frame (the record says)
            pose = [math.nan] * 7
        out |= {
            f"r4r/camera/{cam}/source": c["calibration"]["source"],
            f"r4r/camera/{cam}/link": c.get("link"),
            f"r4r/camera/{cam}/link_from_camera": pose,
            f"r4r/camera/{cam}/fit_residual_px": float(c["calibration"]["fit_residual_px"]),
        }
    return out


# Roots whose delivered `observation.camera.<cam>.intrinsics` (the publisher's double-sphere
# fx fy cx cy, scaled) are replaced by the spec KB4 fit (coordinator 2026-12-02)
REPLACE_INTRINSICS = {
    "finerobotics/human-1m-100k:datasets/22310db8-stereo-1200p",
    "finerobotics/human-1m-100k-part2:datasets/22310db8-stereo-wrist-1200p",
    "finerobotics/human-1m-100k-part2:datasets/22310db8-stereo-wrist-1200p-b",
}
# Roots whose delivered statistics of these publisher features were not NaN-aware (NaN in
# meta/stats.json and meta/episodes wherever a row lacks the value): recomputed NaN-aware from the
# delivered data (values unchanged) by `write_file` and `finalize` (coordinator 2026-12-03)
_GENEGO_RESTAT = tuple(f"publisher.observation.{n}" for n in (
    "hand_left.bone_global_xyz_xyzw", "hand_right.bone_global_xyz_xyzw", "raw_hand_left.bone_global_xyz_xyzw",
    "raw_hand_right.bone_global_xyz_xyzw", "vio_world.pose_xyz_xyzw", "vio_relative.pose_xyz_xyzw"))  # fmt: skip
RESTAT = {
    "finerobotics/gen-humanego:datasets/recordings-part1": _GENEGO_RESTAT,
    "finerobotics/gen-humanego-part2:datasets/recordings-part2": _GENEGO_RESTAT,
}
REPLACED_NOTE = ("replaced by the r4r-ego export: was the publisher's double-sphere fx fy cx cy scaled to the "
                 "delivered raster; now the spec KB4 fit (pairs with observation.camera.<cam>.distortion); the "
                 "double-sphere model and parameters are in the video feature's camera.calibration")


def finite(value: object) -> object:
    """`value` with every NaN/±Infinity float (also inside numpy values, lists, dicts) as None:
    strict JSON (the viewer's parser refuses NaN; 2026-12-02)."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value


def dumps(value: object, **kwargs) -> str:
    """Strict JSON: NaN/Infinity as null (`finite`), refused if any remains."""
    return json.dumps(finite(json.loads(json.dumps(value, default=_json, allow_nan=True))), allow_nan=False, **kwargs)


def _json(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def file_episodes(root: Root, relative: str) -> dict[int, tuple[int, int]]:
    """The episodes of a data file and their row spans; refuses a file already converted or
    whose frames are not 0..length-1 in file order."""
    source = pq.read_table(root.path(relative), columns=["episode_index", "frame_index"])
    from r4r.ego.source import info as root_info

    # an earlier ego export's columns are replaced by a redo (`write_file`)
    earlier = previous_ego(root_info(root))
    # the SOMA-X pass's columns (`publisher.observation.hand_unified.somax.*`) are kept by a redo, not ours
    names = [n for n in pq.read_schema(root.path(relative)).names if n not in earlier and not n.startswith(SOMAX_PREFIX)]
    # a delivered `observation.camera.<cam>.intrinsics` (TouchScale, RoboCap) is allowed: kept when
    # it equals the export's (`write_file`)
    if any(c.startswith(("observation.base.", "observation.ee.", HAND_PREFIX))
           or (c.startswith("observation.camera.") and c.endswith((".pose", ".distortion"))) for c in names):  # fmt: skip
        raise ValueError(f"{relative}: already holds unified features (export from the source)")
    spans = _spans(source["episode_index"].to_numpy(), relative)
    frames = source["frame_index"].to_numpy()
    for number, (start, stop) in spans.items():
        if not np.array_equal(frames[start:stop], np.arange(stop - start)):
            raise ValueError(f"{relative} episode {number}: frame_index is not 0..length-1")
    return spans


def convert_episode(
    root: Root, family: str, number: int, count: int, mano: ManoModel
) -> tuple[dict[str, np.ndarray] | None, dict]:
    """One episode's columns (None when it failed) and its `meta/episodes` values (`r4r/error`
    with the reason on a failure), plus `_meta`: the conversion metadata."""
    import time

    began = time.time()
    try:
        episode = adapter(family)(root, number)
        if episode.length != count:
            raise ValueError(f"adapter gave {episode.length} frames, the file has {count}")
        columns, meta = convert(episode, mano)
        if mano is None:  # not fitted: no MANO columns (the parametric layer comes later, SOMA-X)
            columns = {k: v for k, v in columns.items() if not k.startswith(f"{HAND_PREFIX}.mano.")}
        return columns, _episode_columns(meta, columns) | {"_meta": meta, "_s": time.time() - began}
    except Exception as error:  # one episode must not stop its file: NaN, with why
        return None, {"r4r/error": f"{type(error).__name__}: {error}"[:300], "_s": time.time() - began}


def convert_file(
    root: Root, family: str, relative: str, mano: ManoModel, dest: Path, log: Callable = print
) -> dict:
    """One data file with the unified features (module doc, 1.), its episodes one after the
    other; returns its summary."""
    import time

    began = time.time()
    results = {}
    for number, (start, stop) in file_episodes(root, relative).items():
        results[number] = convert_episode(root, family, number, stop - start, mano)
        log(_line(relative, number, stop - start, results[number][1]))
    return write_file(root, relative, results, dest, time.time() - began)


def _line(relative: str, number: int, count: int, row: dict) -> str:
    if row.get("r4r/error"):
        return f"{relative} ep {number}: FAILED {row['r4r/error']}"
    return f"{relative} ep {number}: {count} frames, {row['_s']:.1f} s"


def write_file(
    root: Root, relative: str, results: dict[int, tuple[dict | None, dict]], dest: Path,
    seconds: float,
) -> dict:  # fmt: skip
    """The data file with its episodes' columns (`results`: `convert_episode` per episode; a
    failed one NaN, bool false), its `.parts` rows and summary; returns the summary."""
    source = pq.read_table(root.path(relative))
    from r4r.ego.source import info as root_info

    # a redo over an earlier ego export: its columns go, the delivered ones stay
    source = source.drop_columns(sorted(previous_ego(root_info(root)) & set(source.column_names)))
    spans = _spans(source["episode_index"].to_numpy(), relative)
    if set(results) != set(spans):
        raise ValueError(f"{relative}: results for {len(results)} of {len(spans)} episodes")
    done = {n: c for n, (c, _) in results.items() if c is not None}
    infos = {n: r["_meta"] for n, (_, r) in results.items() if "_meta" in r}
    rows = {n: {k: v for k, v in r.items() if not k.startswith("_")} for n, (_, r) in results.items()}
    features: dict[str, tuple[tuple[int, ...], str]] = {}
    for columns in done.values():
        for name, value in columns.items():
            features.setdefault(name, (value.shape[1:], "bool" if value.dtype == np.bool_ else "float32"))
    kept, filled = [], []
    for name in [n for n in features if n in source.column_names]:
        # a delivered column of the same name (TouchScale's, RoboCap's camera intrinsics): kept
        # as delivered when the export's values equal it, else the file is refused
        shape, dtype = features[name]
        ours = np.concatenate([
            done[n][name] if n in done else _empty(shape, dtype, b - a)
            for n, (a, b) in spans.items()
        ]).reshape(source.num_rows, -1).astype(np.float32)  # fmt: skip
        theirs = _flat_column(source[name], source.num_rows).astype(np.float32)
        if name.endswith(".intrinsics") and f"{root.repo}:{root.root}" in REPLACE_INTRINSICS:
            # delivered publisher double-sphere fx fy cx cy: replaced by the spec KB4 fit that pairs
            # with the new distortion column (coordinator 2026-12-02, these roots only)
            source = source.drop_columns([name])
            filled.append(name)
            continue
        if name.endswith(".intrinsics") and not np.isfinite(theirs).any() and np.isfinite(ours).any():
            # delivered unknown (NaN in every row): filled with the export's (coordinator
            # 2026-12-02: human-1m self-calibrated K); finalize refuses a root filled only in part
            source = source.drop_columns([name])
            filled.append(name)
            continue
        both = np.isfinite(theirs) & np.isfinite(ours) if ours.shape == theirs.shape else None
        if (name.endswith(".intrinsics") and both is not None and both.any()
                and np.array_equal(ours[both], theirs[both])):  # fmt: skip
            # equal wherever both have a value (a failed episode is NaN in ours; a delivered gap
            # stays a gap): kept as delivered (coordinator 2026-12-02: partial stays untouched)
            kept.append(name)
            features.pop(name)
            continue
        if ours.shape != theirs.shape or not np.array_equal(ours, theirs, equal_nan=True):
            diff = np.nanmax(np.abs(ours - theirs)) if ours.shape == theirs.shape else "shape"
            raise ValueError(f"{relative}: delivered {name} differs from the export's ({diff})")
        kept.append(name)
        features.pop(name)
    table = source
    stats: dict[int, dict[str, object]] = {n: {} for n in spans}
    for name, (shape, dtype) in features.items():
        parts = []
        for number, (start, stop) in spans.items():
            value = done.get(number, {}).get(name)
            value = _empty(shape, dtype, stop - start) if value is None else value
            parts.append(value)
            stats[number] |= {f"stats/{name}/{k}": v for k, v in episode_stats(value).items()}
        table = table.append_column(name, column(np.concatenate(parts)))
    restat = [n for n in RESTAT.get(f"{root.repo}:{root.root}", ()) if n in source.column_names]
    for name in restat:  # delivered values, statistics recomputed NaN-aware (RESTAT)
        value = _flat_column(source[name], source.num_rows).astype(np.float64)
        for number, (start, stop) in spans.items():
            stats[number] |= {f"stats/{name}/{k}": v for k, v in episode_stats(value[start:stop]).items()}
    limit = _limit_bytes(root)
    pieces = _write_pieces(table, list(spans.values()), dest, relative, limit)
    _check_delivered(source, [dest / p["path"] for p in pieces], relative)
    name = part_name(relative)
    (dest / PARTS).mkdir(parents=True, exist_ok=True)
    episode_rows = [{"episode_index": n} | stats[n] | rows[n] for n in spans]
    pq.write_table(pa.Table.from_pylist(episode_rows), dest / PARTS / f"{name}.parquet")
    summary = {
        "file": relative,
        "pieces": pieces,
        "kept_delivered": kept,
        "filled_delivered": filled,
        "restat_delivered": restat,
        "rows": table.num_rows,
        "episodes": len(spans),
        "failed": sorted(n for n in spans if n not in done),
        "features": {n: [list(s), d] for n, (s, d) in features.items()},
        "seconds": round(seconds, 1),
        "episode_seconds": round(sum(r.get("_s", 0.0) for _, r in results.values()), 1),
        "infos": {str(n): _shared(m) for n, m in list(infos.items())[:1]},
        "calibrations": {
            str(n): {c: v["calibration"] for c, v in m["cameras"].items()}
            for n, m in infos.items()
        },
        "base": {str(n): m["base"] for n, m in infos.items()},
        "hands": {str(n): {k: m["hands"][k] for k in ("camera", "source")} for n, m in infos.items()},
        "notes": {str(n): m.get("notes", {}) for n, m in list(infos.items())[:1]},
    }
    (dest / PARTS / f"{name}.json").write_text(dumps(summary) + "\n")
    return summary


PIECES = ".pieces"


def _limit_bytes(root: Root) -> int:
    """A written data file's size limit: the root's `data_files_size_in_mb` (LeRobot's MiB), with
    a 3 % margin for the footer."""
    info = json.loads(Path(root.path("meta/info.json")).read_text())
    return int(float(info.get("data_files_size_in_mb", 100)) * 2**20 * 0.97)


def _stream_pieces(
    table: pa.Table, spans: list[tuple[int, int]], dest: Path, relative: str, limit: int
) -> list[dict] | None:
    """`_write_pieces` in one pass: episodes streamed into the current piece, a new piece begun
    when the next episode would pass `limit` at the bytes per row written so far (the file size
    grows by a row group per episode). None (two-pass fallback) when a piece ends over `limit`."""
    (dest / PIECES).mkdir(parents=True, exist_ok=True)
    episodes = table["episode_index"]
    out, k, writer, path, rows, first = [], 0, None, "", 0, 0

    def close() -> None:
        writer.close()
        out.append({"path": path, "rows": rows, "bytes": (dest / path).stat().st_size,
                    "first_episode": int(episodes[first].as_py()), "last_episode": int(episodes[first + rows - 1].as_py())})  # fmt: skip

    for start, stop in spans:
        if writer is not None:
            written = (dest / path).stat().st_size
            if written + (written / rows) * (stop - start) * 1.05 > limit:
                close()
                writer, k = None, k + 1
        if writer is None:
            path = f"{PIECES}/{part_name(relative)}-{k:03d}.parquet"
            writer = pq.ParquetWriter(dest / path, table.schema, compression="zstd")
            rows, first = 0, start
        writer.write_table(table.slice(start, stop - start), row_group_size=stop - start)
        rows += stop - start
    close()
    if any(piece["bytes"] > limit for piece in out) and not (len(out) == 1 and len(spans) == 1):
        for piece in out:
            (dest / piece["path"]).unlink()
        return None
    return out


def _write_pieces(
    table: pa.Table, spans: list[tuple[int, int]], dest: Path, relative: str, limit: int
) -> list[dict]:
    """The converted file as one or more pieces (`.pieces/<chunk>-<file>-<k>.parquet`), cut at
    episode boundaries so that each stays within `limit` bytes (one row group per episode);
    `finalize` names them. Returns each piece's path, rows and first/last episode."""
    streamed = _stream_pieces(table, spans, dest, relative, limit)
    if streamed is not None:
        return streamed
    whole = dest / PIECES / f".{part_name(relative)}.whole.parquet"
    whole.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(whole, table.schema, compression="zstd") as writer:
        for start, stop in spans:
            writer.write_table(table.slice(start, stop - start), row_group_size=stop - start)
    handle = pq.ParquetFile(whole)
    meta = handle.metadata
    sizes = [
        sum(meta.row_group(i).column(c).total_compressed_size for c in range(meta.num_columns))
        for i in range(meta.num_row_groups)
    ]
    if len(sizes) != len(spans):
        raise ValueError(f"{relative}: {len(sizes)} row groups for {len(spans)} episodes")
    groups, current, size = [], [], 0
    for i, weight in enumerate(sizes):
        if current and size + weight > limit:
            groups.append(current)
            current, size = [], 0
        current.append(i)
        size += weight
    groups.append(current)
    episodes = table["episode_index"]
    out = []
    if len(groups) == 1:  # the whole file is the one piece: no second write
        path = f"{PIECES}/{part_name(relative)}-000.parquet"
        whole.rename(dest / path)
        return [{"path": path, "rows": table.num_rows, "bytes": (dest / path).stat().st_size,
                 "first_episode": int(episodes[0].as_py()), "last_episode": int(episodes[-1].as_py())}]  # fmt: skip
    for k, group in enumerate(groups):
        path = f"{PIECES}/{part_name(relative)}-{k:03d}.parquet"
        with pq.ParquetWriter(dest / path, table.schema, compression="zstd") as writer:
            for i in group:
                start, stop = spans[i]
                writer.write_table(table.slice(start, stop - start), row_group_size=stop - start)
        first, last = spans[group[0]][0], spans[group[-1]][1] - 1
        out.append({"path": path, "rows": sum(meta.row_group(i).num_rows for i in group), "bytes": (dest / path).stat().st_size,
                    "first_episode": int(episodes[first].as_py()),
                    "last_episode": int(episodes[last].as_py())})  # fmt: skip
    whole.unlink()
    return out


def _flat_column(column: pa.ChunkedArray, rows: int) -> np.ndarray:
    flat = column.combine_chunks()
    while pa.types.is_fixed_size_list(flat.type) or pa.types.is_list(flat.type):
        flat = flat.flatten()
    return np.asarray(flat.to_numpy(zero_copy_only=False), np.float64).reshape(rows, -1)


def same(a: pa.ChunkedArray | pa.Array, b: pa.ChunkedArray | pa.Array) -> bool:
    """Equal values, nulls and types, NaN equal to NaN (Arrow's `equals` says NaN != NaN)."""
    if a.type != b.type or len(a) != len(b):
        return False
    if a.equals(b):
        return True
    x = a.combine_chunks() if isinstance(a, pa.ChunkedArray) else a
    y = b.combine_chunks() if isinstance(b, pa.ChunkedArray) else b
    while pa.types.is_list(x.type) or pa.types.is_fixed_size_list(x.type) or pa.types.is_large_list(x.type):
        if x.null_count != y.null_count or not x.is_null().equals(y.is_null()):
            return False
        if not pa.types.is_fixed_size_list(x.type) and not pc.list_value_length(x).equals(pc.list_value_length(y)):
            return False
        x, y = x.flatten(), y.flatten()
    if not x.is_null().equals(y.is_null()):
        return False
    if pa.types.is_floating(x.type):
        u, v = x.to_numpy(zero_copy_only=False), y.to_numpy(zero_copy_only=False)
        return bool(np.array_equal(u.view(np.uint8), v.view(np.uint8)) or np.array_equal(u, v, equal_nan=True))
    return x.equals(y)


def _check_delivered(source: pa.Table, pieces: list[Path], relative: str) -> None:
    """The written pieces hold the delivered file's rows and every delivered column unchanged."""
    written = pa.concat_tables([pq.read_table(p, columns=source.column_names) for p in pieces])
    if written.num_rows != source.num_rows:
        raise ValueError(f"{relative}: {written.num_rows} rows written of {source.num_rows}")
    for name in source.column_names:
        if not same(written[name], source[name]):
            raise ValueError(f"{relative}: delivered column {name} changed")


def _shared(meta: dict) -> dict:
    """The parts of an episode's metadata that describe the root (feature info)."""
    return {
        "cameras": {
            c: {k: v[k] for k in ("lens", "link", "role", "mount") if k in v}
            for c, v in meta["cameras"].items()
        },
        "base": {k: meta["base"][k] for k in ("link", "gravity_aligned", "metric")}
        | ({"position": False, "orientation": {k: v for k, v in meta["base"]["orientation"].items()
                                               if k in ORIENTATION_SHARED}
                                            | {"lag_s": LAG_S_INFO}}
           if meta["base"].get("position") is False else {})
        | ({"qa": meta["notes"]["base_qa"]} if meta.get("notes", {}).get("base_qa") else {}),
        "hands": {k: meta["hands"][k] for k in ("camera", "source", "qa") if k in meta["hands"]},
        **({"body": {k: v for k, v in meta["body"].items() if k != "valid_fraction"}}
           if "body" in meta else {}),
    }


def part_name(relative: str) -> str:
    """`data/chunk-000/file-012.parquet` -> `chunk-000-file-012`."""
    p = Path(relative)
    return f"{p.parent.name}-{p.stem}"


# -- 2. finalize ---------------------------------------------------------------------------


class _Stats:
    """Root statistics from the episodes' (count-weighted mean and pooled variance, min, max,
    count-weighted quantiles: LeRobot's aggregation, as `r4r.export._Stats`), per component: a
    component NaN in an episode leaves that episode out of that component only."""

    def __init__(self) -> None:
        self.count = 0.0
        self.weights: np.ndarray | float = 0.0
        self.sums: dict[str, np.ndarray] = {}
        self.low: np.ndarray | None = None
        self.high: np.ndarray | None = None

    def add(self, stats: dict[str, object]) -> None:
        count = float((stats.get("count") or [0])[0])
        if count <= 0:
            return
        mean = np.array(stats["mean"], np.float64)
        std = np.array(stats["std"], np.float64)
        ok = np.isfinite(mean) & np.isfinite(std)
        if not ok.any():
            return
        w = np.where(ok, count, 0.0)
        self.count += count
        self.weights = self.weights + w
        add = {"mean": mean, "square": std**2 + mean**2}
        for q in QUANTILES:
            key = f"q{round(q * 100):02d}"
            add[key] = np.array(stats[key], np.float64)
        for k, v in add.items():
            self.sums[k] = self.sums.get(k, 0.0) + np.where(ok & np.isfinite(v), v * w, 0.0)
        low, high = np.array(stats["min"], np.float64), np.array(stats["max"], np.float64)
        self.low = low if self.low is None else np.fmin(self.low, low)
        self.high = high if self.high is None else np.fmax(self.high, high)

    def result(self) -> dict[str, list] | None:
        if not self.count:
            return None
        with np.errstate(invalid="ignore", divide="ignore"):
            w = np.where(np.asarray(self.weights) > 0, self.weights, np.nan)
            mean = self.sums["mean"] / w
            std = np.sqrt(np.maximum(self.sums["square"] / w - mean**2, 0.0))
            out = {"min": self.low, "max": self.high, "mean": mean, "std": std}
            for q in QUANTILES:
                key = f"q{round(q * 100):02d}"
                out[key] = self.sums[key] / w
        result = {k: _nulls(np.asarray(v, np.float64)) for k, v in out.items()}
        result["count"] = [int(self.count)]
        return result


def _names(name: str, shape: list[int]) -> list[str] | dict | None:
    leaf = name.rsplit(".", 1)[-1]
    if leaf == "pose" and shape == [7]:
        return POSE_NAMES
    if leaf == "intrinsics":
        return ["fx", "fy", "cx", "cy"]
    if leaf == "distortion":
        return ["k1", "k2", "k3", "k4"]
    if name == "observation.base.pose":
        return POSE_NAMES
    return None


def feature_info(
    name: str, shape: list[int], summaries: list[dict], video: dict, mano_fitted: bool = True
) -> dict:
    """The info block of one new feature (docs/ego-spec.md, docs/output-spec.md)."""
    shared = next((i for p in summaries for i in p["infos"].values()), {})
    bases = [b for s in summaries for b in s["base"].values()]
    hands = shared.get("hands", {})
    if name == "observation.base.pose":
        return {
            "frame": "episode",
            "base.link": "head",
            "available": any(b["available"] for b in bases),
            "gravity_aligned": all(b["gravity_aligned"] for b in bases),
            "metric": all(b["metric"] for b in bases),
            **({"position": False, "orientation": shared["base"]["orientation"]}
               if shared.get("base", {}).get("position") is False else {}),
            **({"qa": shared["base"]["qa"]} if shared.get("base", {}).get("qa") else {}),
        }
    if name.startswith("observation.camera."):
        cam = name.split(".")[2]
        lens = shared.get("cameras", {}).get(cam, {}).get("lens")
        out = {"frame": "episode", "camera": f"observation.images.{cam}", "lens": lens}
        if name.endswith(".pose") and shared.get("base", {}).get("position") is False:
            out["position"] = False  # orientation-only head: x y z NaN, the quaternion finite
        return out
    if name.startswith("observation.ee."):
        side = name.split(".")[2]
        out = {"frame": "episode", "ee.type": "hand", "ee.side": side, "source": hands.get("source")}
        leaf = name.split(".", 3)[3]
        out["content"] = {
            "pose": "wrist position + palm frame orientation (hand_unified.wrist_pose)",
            "fingertips": "thumb, index, middle, ring, pinky tips",
            "aperture": "thumb-index tip distance (m)",
        }.get(leaf, leaf)
        return out
    if name.startswith(HAND_PREFIX):
        out = {
            "layout": "shared with observation.hands.* (ViDiHand2, planned); somax.* planned (docs/ego-spec.md)",
            "frame": "camera",
            "camera": hands.get("camera"),
            "axes": "opencv",
            "units": "m",
            "hands": ["left", "right"],
            "source": hands.get("source"),
            **({"qa": hands["qa"]} if hands.get("qa") else {}),
        }
        leaf = name[len(HAND_PREFIX) + 1 :]
        if leaf in ("joints", "joint_valid"):
            out["joints"] = list(OPENPOSE)
            out["order"] = "openpose21"
        if leaf == "wrist_pose":
            out["format"] = "x y z qx qy qz qw"
            out["orientation"] = WRIST_FRAME
        if leaf.startswith("mano.") and not mano_fitted:
            out["mano"] = MANO_NOT_FITTED
        elif leaf.startswith("mano."):
            out |= {
                "mano": MANO_SOURCE,
                "convention": "left hand = right model mirrored in x; hand_pose includes the "
                "MANO mean pose; transl is smplx's translation (not the wrist)",
            }
        return out
    if name.startswith("publisher.observation.body_unified"):
        return {"frame": "episode", "units": "m"} | shared.get("body", {})
    del video
    return {}


# episode errors that are our bugs, not missing data: a root with any of them is refused whatever
# the MAX_FAILED share (coordinator 2026-12-03: robocap's 7662 NaN episodes were the adapter
# globbing the job's /work/mirror path on HfFileSystem, 1ec1bfb3)
CODE_BUG_ERRORS = {
    "Hub filesystem given a job-local path": re.compile(r"/work/\S* \(repository not found\)"),
}


def code_bugs(errors: list[str | None]) -> dict[str, int]:
    """Per CODE_BUG_ERRORS label, how many of `errors` (episode `r4r/error` values) match it."""
    found: dict[str, int] = {}
    for error in errors:
        for label, pattern in CODE_BUG_ERRORS.items():
            if error and pattern.search(error):
                found[label] = found.get(label, 0) + 1
    return found


MAX_FAILED = 0.01  # failed episodes a root may have and still be pushed (more: held, reported)


class MetaStore(Protocol):
    """Where finalize's meta/episodes files go as they are written (`finalize(store=...)`)."""

    def done(self, relative: str, source: Path) -> pa.Table | None:
        """The stored file of `relative` (its episode_index and stats columns at least) when an
        earlier attempt stored it from the same inputs, else None."""

    def put(self, local: Path, relative: str, source: Path) -> None:
        """Store the written file `local` (and delete it locally if wanted)."""


FETCH_BATCH = 2000  # part parquets fetched at once by finalize's first pass (robocap: ~1.4 MB each)


def finalize(root: Root, out: Path, family: str, provenance: dict, mano_fitted: bool = True,
             allow_failed: bool = False, drop_parts: bool = False,
             fetch: Callable[[list[str]], None] | None = None, store: MetaStore | None = None) -> dict:  # fmt: skip
    """`meta/` of the export from every data file's part (module doc, 2.). `drop_parts`: each part
    parquet deleted once every meta/episodes file that needs it is written (local copies in a job).
    `fetch(files)`: brings those data files' part parquets into the parts directory, called in
    batches just before they are read (a job downloads them; with `drop_parts` at most a batch and
    a meta file's parts are on disk at once, not every part: robocap's 30.9 GB, 2026-12-03).
    `store`: each meta/episodes file handed to `store.put` as soon as it is written (a job uploads
    and deletes it), and skipped when `store.done` returns its stored table (a retry, same inputs)."""
    from r4r import episodes_parquet

    exported = json.loads(Path(root.path("meta/info.json")).read_text())
    info = delivered_info(exported)  # a redo replaces an earlier ego export's features
    parts = out / PARTS
    sources = sorted(Path(root.path("meta/episodes")).glob("chunk-*/file-*.parquet"))

    def read_episodes(path: Path) -> pa.Table:
        table = pq.read_table(path)
        return table.drop_columns(previous_episode_columns(table.column_names, exported))

    episodes = pa.concat_tables([read_episodes(p) for p in sources])
    files = sorted(
        {
            info["data_path"].format(chunk_index=int(c), file_index=int(f))
            for c, f in zip(
                episodes["data/chunk_index"].to_pylist(),
                episodes["data/file_index"].to_pylist(),
                strict=True,
            )
        }
    )
    missing = [f for f in files if not (parts / f"{part_name(f)}.json").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(files)} data files not converted: {missing[:5]}")
    # every part read 32 at a time: they are symlinks into the bucket mount (0.42 s per serial read,
    # 0.025 s at 32 threads; h1m 22310db8's 38k files serially would outlast the 12 h finalize, 2026-12-02)
    import concurrent.futures as cf

    pool = cf.ThreadPoolExecutor(32)
    summaries = list(pool.map(lambda f: json.loads((parts / f"{part_name(f)}.json").read_text()), files))
    features: dict[str, list] = {}
    for s in summaries:
        for name, spec in s["features"].items():
            if features.setdefault(name, spec) != spec:
                raise SystemExit(f"{name}: {spec} in {s['file']}, {features[name]} elsewhere")
    lacking = [s["file"] for s in summaries if set(s["features"]) != set(features)]
    if lacking:
        raise SystemExit(f"{len(lacking)} files lack some features (all episodes failed?): {lacking[:5]}")
    for name in {n for x in summaries for n in x.get("filled_delivered", [])}:
        partial = [x["file"] for x in summaries if name not in x.get("filled_delivered", [])]
        if partial:
            raise SystemExit(f"{name}: delivered all-NaN filled in some files, not in {partial[:3]}: held")
    restat = sorted({n for x in summaries for n in x.get("restat_delivered", [])})
    if partial := [x["file"] for x in summaries if sorted(x.get("restat_delivered", [])) != restat]:
        raise SystemExit(f"delivered statistics recomputed in some files, not in {partial[:3]}: held")
    episodes_total = sum(x["episodes"] for x in summaries)
    failed_total = sum(len(x["failed"]) for x in summaries)
    if not features:
        raise SystemExit(f"no ego feature: every episode failed ({failed_total} of {episodes_total})")
    if failed_total > max(1, MAX_FAILED * episodes_total) and not allow_failed:
        raise SystemExit(f"{failed_total} of {episodes_total} episodes failed (> {MAX_FAILED:.0%}): held")
    # the parts are read per meta/episodes file, not all at once: human-1m's 12-14 GB of parts
    # OOM-killed 32 GB finalize jobs (part3, part4, 2026-12-02); one schema for all (permissive)
    part_of = {f: parts / f"{part_name(f)}.parquet" for f in files}

    def ensure(group: list[str]) -> None:  # the parts of `group` on disk (fetched when absent)
        if fetch is not None and (absent := [f for f in group if not part_of[f].exists()]):
            fetch(absent)

    schemas, part_episodes, bugs = [], [], {}

    def ids_errors(f: str) -> pa.Table:
        names = pq.read_schema(part_of[f]).names
        return pq.read_table(part_of[f], columns=[c for c in ("episode_index", "r4r/error") if c in names])

    for k in range(0, len(files), FETCH_BATCH):  # schemas and episodes: a batch of parts at a time
        batch = files[k : k + FETCH_BATCH]
        ensure(batch)
        schemas += pool.map(lambda f: pq.read_schema(part_of[f]), batch)
        for t in pool.map(ids_errors, batch):
            part_episodes += t["episode_index"].to_pylist()
            if "r4r/error" in t.column_names:
                for label, n in code_bugs(t["r4r/error"].to_pylist()).items():
                    bugs[label] = bugs.get(label, 0) + n
        if drop_parts and fetch is not None:  # fetched again when their meta file is written
            for f in batch:
                part_of[f].unlink()
    if bugs:
        raise SystemExit(f"episodes failed on code bugs, not missing data: {bugs}: convert those files again")
    schema = pa.unify_schemas(schemas, promote_options="permissive")
    part_episodes.sort()
    if part_episodes != sorted(episodes["episode_index"].to_pylist()):
        raise SystemExit("the parts' episodes differ from meta/episodes")
    converted_total = len(part_episodes)
    file_of = {int(e): info["data_path"].format(chunk_index=int(c), file_index=int(f)) for e, c, f in zip(
        episodes["episode_index"].to_pylist(), episodes["data/chunk_index"].to_pylist(),
        episodes["data/file_index"].to_pylist(), strict=True)}  # fmt: skip
    del episodes

    def added_for(numbers: list[int]) -> pa.Table:
        """The parts' rows of these episodes, in the unified schema, sorted by episode."""
        tables = []
        group = sorted({file_of[e] for e in numbers})
        ensure(group)
        for t in pool.map(lambda f: pq.read_table(part_of[f]), group):
            # only differing columns cast: a whole-table cast fails validation on the list<null>
            # stats columns parquet hands back (egosuite egopro-fps30-schemaA, 2026-12-02)
            columns = [pa.nulls(t.num_rows, field.type) if field.name not in t.column_names
                       else t[field.name] if t.schema.field(field.name).type == field.type
                       else t[field.name].cast(field.type) for field in schema]  # fmt: skip
            tables.append(pa.Table.from_arrays(columns, schema=schema))
        return pa.concat_tables(tables).sort_by("episode_index")

    layout, located = _layout(info, summaries, files)
    if sorted(located) != part_episodes:
        raise SystemExit("the pieces' episode ranges differ from meta/episodes")
    (parts / "layout.json").write_text(json.dumps(layout, indent=1) + "\n")
    stats = {n: _Stats() for n in [*features, *restat]}
    # parts still needed, per data file (a data file's episodes can span two meta/episodes files):
    # robocap's 30.9 GB of parts plus the ~20 GB meta written from them got the finalize evicted at
    # the 50 GB pod disk (6b10d3d2, 2026-12-03)
    pending: dict[str, int] = {}
    if drop_parts:
        for source in sources:
            for f in {file_of[int(e)] for e in pq.read_table(source, columns=["episode_index"])["episode_index"].to_pylist()}:
                pending[f] = pending.get(f, 0) + 1
    def drop_used(numbers: list[int]) -> None:  # parts no other meta file needs: deleted
        if drop_parts:
            for f in {file_of[e] for e in numbers}:
                pending[f] -= 1
                if not pending[f]:
                    part_of[f].unlink(missing_ok=True)

    def add_stats(table: pa.Table) -> None:
        for name, s in stats.items():
            columns = [c for c in table.column_names if c.startswith(f"stats/{name}/")]
            for row in table.select(columns).to_pylist():
                s.add({c.split("/")[-1]: v for c, v in row.items()})

    # a root whose earlier export failed every episode (openaoe 2026-12-01: no feature, only the
    # r4r_ego block and these two columns) is exported again over them
    redo = "r4r_ego" in info and not any(n.startswith(("observation.base.", "observation.camera.", "observation.ee.",
                                                       "publisher.observation.hand_unified")) for n in info["features"])  # fmt: skip
    for source in sources:
        table = read_episodes(source)
        if redo:
            table = table.drop_columns([c for c in ("r4r/error", "r4r/source_episode_index") if c in table.column_names])
        refilled = {n for x in summaries for n in x.get("filled_delivered", [])} | set(restat)
        table = table.drop_columns([c for c in table.column_names if any(c.startswith(f"stats/{n}/") for n in refilled)])
        clash = [c for c in schema.names if c != "episode_index" and c in table.column_names]
        if clash:
            raise SystemExit(f"{source.name} already has {clash[:3]}")
        numbers = [int(e) for e in table["episode_index"].to_pylist()]
        relative = source.relative_to(Path(root.path("")))
        kept = store.done(str(relative), source) if store is not None else None
        if kept is not None:  # written and stored by an earlier attempt (same inputs): its stats only
            drop_used(numbers)
            add_stats(kept)
            continue
        added = added_for(numbers)
        where = {int(e): k for k, e in enumerate(added["episode_index"].to_pylist())}
        take = pa.array([where[e] for e in numbers], pa.int64())
        extra = added.take(take)
        del added
        extra = extra.append_column(
            "r4r/source_episode_index", table["episode_index"].cast(pa.int64())
        )
        for c in extra.column_names:
            if c != "episode_index":
                table = table.append_column(c, extra[c])
        for c, k in (("data/chunk_index", 0), ("data/file_index", 1)):
            values = [located[int(e)][k] for e in table["episode_index"].to_pylist()]
            table = table.set_column(table.column_names.index(c), c,
                                     pa.array(values, table.schema.field(c).type))  # fmt: skip
        (out / relative).parent.mkdir(parents=True, exist_ok=True)
        episodes_parquet.write(table, out / relative)
        drop_used(numbers)
        add_stats(table)
        if store is not None:  # stored (and its local copy deleted) as soon as it is written
            store.put(out / relative, str(relative), source)

    new_info = json.loads(json.dumps(info))
    feats = new_info["features"]
    replaced: dict[str, dict] = {}
    cameras = sorted({n.split(".")[2] for n in features if n.startswith("observation.camera.")})
    from r4r.ego import verdicts

    for cam in cameras:
        key = f"observation.images.{cam}"
        if key not in feats:
            raise SystemExit(f"{key}: no such video feature")
        calib = [c[cam] for p in summaries for c in p["calibrations"].values() if cam in c]
        shared = next((i["cameras"].get(cam, {}) for p in summaries for i in p["infos"].values()), {})
        cal_block = _calibration(calib)
        if cal_block is not None and "verification" not in cal_block:
            # Preserve lens audit verdicts across re-exports (e.g. stera-10m fixE wiped them when
            # delivered_info stripped camera.calibration and finalize rebuilt it without verdicts).
            found_verdict = verdicts.verdict(root.repo, root.root, cam)
            if found_verdict is not None:
                cal_block = {**cal_block, **found_verdict}
        ours = {
            "camera.lens": shared.get("lens"),
            # a camera whose every episode has source "none" (no intrinsics anywhere) is not calibrated
            "camera.calibrated": any(c["source"] != "none" for c in calib),
            "camera.calibration": cal_block,
            "camera.pose_key": f"observation.camera.{cam}.pose",
            "camera.intrinsics_key": f"observation.camera.{cam}.intrinsics",
            "camera.distortion_key": f"observation.camera.{cam}.distortion",
            "camera.extrinsics_frame": "episode",
            "camera.link": shared.get("link"),
            **({"camera.role": shared["role"]} if shared.get("role") else {}),
            **({"camera.mount": shared["mount"]} if shared.get("mount") else {}),
        }
        old = feats[key].get("info") or {}
        replaced[key] = {k: old[k] for k in ours if k in old and old[k] != ours[k]}
        feats[key]["info"] = {**old, **ours}
    replaced_features = {}
    for name, (shape, dtype) in features.items():
        before = info["features"].get(name)
        feats[name] = {
            "dtype": dtype,
            "shape": shape,
            "names": _names(name, shape),
            "info": feature_info(name, shape, summaries, feats, mano_fitted),
        }
        if before is not None and f"{root.repo}:{root.root}" in REPLACE_INTRINSICS and name.endswith(".intrinsics"):
            feats[name]["info"] = {**(feats[name]["info"] or {}), "note": REPLACED_NOTE}
            replaced_features[name] = before
    total = sum(s["rows"] for s in summaries)
    if total != int(info["total_frames"]):
        raise SystemExit(f"{total} rows written, info says {info['total_frames']}")
    failed = sorted(e for s in summaries for e in s["failed"])
    new_info["r4r_ego"] = {
        "format": FORMAT,
        "spec": "docs/ego-spec.md",
        "family": family,
        "date": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "episodes": {"converted": converted_total - len(failed), "failed": len(failed)},
        "failed_episodes": failed[:200],
        "source_frame": (next(iter(summaries[0]["notes"].values()), {}) or {}).get("source_frame"),
        "replaced_video_info": {k: v for k, v in replaced.items() if v},
        **({"replaced_features": replaced_features} if replaced_features else {}),
        **({"restated_statistics": {"features": restat, "why": "delivered statistics were not NaN-aware "
            "(NaN wherever a row lacks the value); recomputed NaN-aware from the delivered data, values unchanged"}}
           if restat else {}),
    } | provenance
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "meta" / "info.json").write_text(dumps(new_info, indent=2) + "\n")
    old_stats = Path(root.path("meta/stats.json"))
    out_stats = json.loads(old_stats.read_text()) if old_stats.exists() else {}
    out_stats = {k: v for k, v in out_stats.items() if k not in previous_ego(exported)}
    for name, s in stats.items():
        found = s.result()
        if found is None:  # no value anywhere in the root (a hand the source never has): nulls
            shape = features[name][0] if name in features else info["features"][name]["shape"]
            empty = np.full(shape if shape != [1] else [1], np.nan)
            found = {k: _nulls(empty) for k in ("min", "max", "mean", "std",
                                                *(f"q{round(q * 100):02d}" for q in QUANTILES))}  # fmt: skip
            found["count"] = [0]
        out_stats[name] = found
    (out / "meta" / "stats.json").write_text(dumps(out_stats) + "\n")
    summary = {
        "family": family,
        "files": len(files),
        "episodes": converted_total,
        "frames": total,
        "failed": len(failed),
        "data_files": {"before": len(files), "after": layout["files_after"],
                       "largest_mb": round(max(p["bytes"] for x in summaries for p in x["pieces"]) / 2**20, 1)},
        "features": len(features),
        "convert_s": sum(s["seconds"] for s in summaries),
    }
    (parts / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def _layout(info: dict, summaries: list[dict], files: list[str]) -> tuple[dict, dict[int, tuple[int, int]]]:
    """The written pieces' final names, numbered in episode order (`chunks_size` files per
    chunk), the delivered data files no piece replaces (`stale`, deleted by the push), and each
    episode's (chunk, file)."""
    size = int(info.get("chunks_size", 1000))
    names, located, n, last = {}, {}, 0, -1
    for s in summaries:
        for piece in s["pieces"]:
            if piece["first_episode"] <= last or piece["last_episode"] < piece["first_episode"]:
                raise SystemExit(f"{piece['path']}: episodes not in order after {last}")
            last = piece["last_episode"]
            chunk, file = divmod(n, size)
            names[piece["path"]] = info["data_path"].format(chunk_index=chunk, file_index=file)
            for e in range(piece["first_episode"], piece["last_episode"] + 1):
                located[e] = (chunk, file)
            n += 1
    stale = sorted(set(files) - set(names.values()))
    return {"pieces": names, "stale": stale, "files_before": len(files), "files_after": n}, located


def _calibration(calib: list[dict]) -> dict | None:
    """The video feature's `camera.calibration`: the publisher model; its params when every
    episode shares them (else per episode in `meta/episodes` `r4r/record`)."""
    if not calib:
        return None
    first = calib[0]
    same = all(np.allclose(np.asarray(c["params"], float), np.asarray(first["params"], float), equal_nan=True) for c in calib)  # null (strict JSON) as NaN
    return {
        "model": first["model"],
        "params": first["params"] if same else None,
        "params_per_episode": None if same else "meta/episodes r4r/record cameras.<cam>.calibration",
        "width": first["width"],
        "height": first["height"],
        "source": sorted({c["source"] for c in calib}),
        "fit_residual_px": max(float(c["fit_residual_px"]) for c in calib),
    } | {k: v for k, v in first.items() if k not in STANDARD_CALIBRATION}


STANDARD_CALIBRATION = ("model", "params", "width", "height", "source", "fit_residual_px")


def commit() -> str:
    try:
        here = Path(__file__).resolve().parent
        return subprocess.run(["git", "-C", str(here), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
    except Exception:  # an installed wheel
        return "unknown"
