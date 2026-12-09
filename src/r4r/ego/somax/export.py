"""Add the SOMA-X hand columns to a root already exported by `r4r.ego.export` (docs/ego-spec.md,
"SOMA-X hands"): a second pass that reads `publisher.observation.hand_unified.{joints,
joint_valid,valid}` from each data file and appends `publisher.observation.hand_unified.somax.*`.

1. `convert_file`: one data file (a local copy of the root at a pinned revision): every episode
   fitted (`hands.fit_episodes`, all episodes of the file batched), the columns appended (rows,
   order and every delivered column unchanged, checked), the file re-split within the root's
   `data_files_size_in_mb` at episode boundaries (`r4r.ego.export._write_pieces`); writes
   `.parts/<chunk>-<file>.parquet` (the episodes' `meta/episodes` stats and `r4r/somax/*`) and
   `.json` (summary).
2. `finalize`: `meta/episodes` (stats, `r4r/somax/*`, data file indices of the new layout),
   `meta/info.json` (the features with their info, `r4r_somax` provenance), `meta/stats.json`.
"""

from __future__ import annotations

import datetime
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from r4r.ego.export import (PARTS, _check_delivered, _layout, _spans, _Stats, _write_pieces, episode_stats, part_name,
                            variable_lists)

from .calibrate import arrays
from .hands import COLUMNS, FLAGS, Options, definition_for, feature_info, fit_episodes

HAND = "publisher.observation.hand_unified."
PREFIX = HAND + "somax."
FORMAT = "r4r-ego-somax/1"
INPUT_FLAGS = FLAGS["sparse_input"] | FLAGS["default_shape"]  # 65: about the input, not the fit
EPISODE_META_VERSION = 2
EPISODE_META = {  # meta/episodes r4r/somax/* ([left, right]; null when the hand was never fitted)
    1: {"valid_fraction": "fitted frames / frames with the hand valid and any valid joint",
        "fit_rms_mm": "median fit_rms_mm over fitted frames",
        "flagged_fraction": "fitted frames with any flag (input bits sparse_input / default_shape included)"},
    2: {"valid_fraction": "fitted frames / frames with the hand valid and any valid joint",
        "fit_rms_mm": "median fit_rms_mm over fitted frames",
        "flagged_fraction": "fitted frames with a fit-quality flag (flags & ~65: sparse_input and default_shape excluded)",
        "input_flags": "bitwise OR of the input flags (sparse_input 1, default_shape 64) over fitted frames"},
}
INPUTS = [HAND + "joints", HAND + "joint_valid", HAND + "valid"]


def column(values: np.ndarray) -> pa.Array:
    """`[T, *shape]` as LeRobot stores it: nested fixed-size lists for one or two dimensions,
    variable-length nested lists for three or more (hand_pose [2, 24, 3]; as
    `r4r.ego.export.column`: a 3-level fixed-size list segfaults HF datasets' `from_parquet` under
    LeRobot's episode filter over multi-row-group files, 2026-12-01/02)."""
    kind = {np.dtype(bool): pa.bool_(), np.dtype(np.int32): pa.int32()}.get(values.dtype, pa.float32())
    flat = pa.array(values.reshape(-1), kind)
    for size in reversed(values.shape[1:]):
        flat = pa.FixedSizeListArray.from_arrays(flat, size)
    return variable_lists(flat) if values.ndim >= 4 else flat


def _limit(info: dict) -> int:
    return int(float(info.get("data_files_size_in_mb", 100)) * 2**20 * 0.97)


def convert_file(root: Path, relative: str, dest: Path, family: str, options: Options | None = None,
                 replace: bool = False) -> dict:  # fmt: skip
    """Module doc, 1. `root`: the local root (its `meta/info.json` and the data file). `replace`: the
    file's somax.* columns (an earlier pass, stale after a pose redo) are dropped and fitted again."""
    began = time.time()
    options = options or Options()
    info = json.loads((root / "meta/info.json").read_text())
    source = pq.read_table(root / relative)
    if missing := [c for c in INPUTS if c not in source.column_names]:
        raise ValueError(f"{relative}: no {missing} (not an ego export)")
    if replace:
        source = source.drop_columns([c for c in source.column_names if c.startswith(PREFIX)])
    if clash := [c for c in source.column_names if c.startswith(PREFIX)]:
        raise ValueError(f"{relative}: already has {clash[:3]}")
    spans = _spans(source["episode_index"].to_numpy(), relative)
    x, jv, hv = arrays(source.select(INPUTS), source.num_rows, HAND)
    definition = definition_for(family, info["features"][HAND + "joints"].get("info", {}).get("source"))
    order = list(spans.items())
    t_fit = time.time()
    outs = fit_episodes([(x[a:b], jv[a:b], hv[a:b]) for _, (a, b) in order], definition, options)
    t_fit = time.time() - t_fit
    table = source
    rows = []
    for (number, (a, b)), out in zip(order, outs, strict=True):
        row = {"episode_index": number}
        for name in COLUMNS:
            row |= {f"stats/{PREFIX}{name}/{k}": v for k, v in episode_stats(out[name]).items()}
        has = hv[a:b] & (jv[a:b].sum(-1) > 0)
        fitted = out["valid"]
        with np.errstate(invalid="ignore"):
            row |= {
                "r4r/somax/valid_fraction": [float(fitted[:, s].sum() / max(has[:, s].sum(), 1)) for s in (0, 1)],
                "r4r/somax/fit_rms_mm": [float(np.nanmedian(out["fit_rms_mm"][fitted[:, s], s])) if fitted[:, s].any() else None for s in (0, 1)],
                "r4r/somax/flagged_fraction": [float(((out["flags"][fitted[:, s], s] & ~INPUT_FLAGS) > 0).mean()) if fitted[:, s].any() else None for s in (0, 1)],
                "r4r/somax/input_flags": [int(np.bitwise_or.reduce(out["flags"][fitted[:, s], s] & INPUT_FLAGS)) if fitted[:, s].any() else None for s in (0, 1)],
            }  # fmt: skip
        rows.append(row)
    for name in COLUMNS:
        values = np.concatenate([o[name] for o in outs])
        table = table.append_column(PREFIX + name, column(values))
    pieces = _write_pieces(table, [s for _, s in order], dest, relative, _limit(info))
    _check_delivered(source, [dest / p["path"] for p in pieces], relative)
    name = part_name(relative)
    (dest / PARTS).mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), dest / PARTS / f"{name}.parquet")
    hand_frames = int(sum(o["valid"].sum() for o in outs))
    summary = {
        "file": relative, "pieces": pieces, "rows": table.num_rows, "episodes": len(spans),
        "failed": [], "hand_frames": hand_frames, "definition": definition.name,
        "fit_s": round(t_fit, 2), "seconds": round(time.time() - began, 2), "episode_meta": EPISODE_META_VERSION,
    }  # fmt: skip
    (dest / PARTS / f"{name}.json").write_text(json.dumps(summary) + "\n")
    return summary


def finalize(root: Path, out: Path, family: str, provenance: dict, options: Options | None = None,
             replace: bool = False) -> dict:  # fmt: skip
    """Module doc, 2. `root`: the local root's `meta/` at the pinned revision. `replace`: the root's
    somax features, episode fields and stats from an earlier pass are dropped first."""
    from r4r import episodes_parquet

    options = options or Options()
    info = json.loads((root / "meta/info.json").read_text())
    parts = out / PARTS
    sources = sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet"))
    episodes = pa.concat_tables([pq.read_table(p) for p in sources])
    files = sorted({info["data_path"].format(chunk_index=int(c), file_index=int(f)) for c, f in zip(
        episodes["data/chunk_index"].to_pylist(), episodes["data/file_index"].to_pylist(), strict=True)})  # fmt: skip
    if missing := [f for f in files if not (parts / f"{part_name(f)}.json").exists()]:
        raise SystemExit(f"{len(missing)} of {len(files)} data files not converted: {missing[:5]}")
    summaries = [json.loads((parts / f"{part_name(f)}.json").read_text()) for f in files]
    added = pa.concat_tables([pq.read_table(parts / f"{part_name(f)}.parquet") for f in files],
                             promote_options="permissive").sort_by("episode_index")  # fmt: skip
    if added["episode_index"].to_pylist() != sorted(episodes["episode_index"].to_pylist()):
        raise SystemExit("the parts' episodes differ from meta/episodes")
    where = {int(e): k for k, e in enumerate(added["episode_index"].to_pylist())}
    layout, located = _layout(info, summaries, files)
    (parts / "layout.json").write_text(json.dumps(layout, indent=1) + "\n")
    stats = {PREFIX + n: _Stats() for n in COLUMNS}
    for src in sources:
        table = pq.read_table(src)
        if replace:
            table = table.drop_columns([c for c in table.column_names if is_somax_meta(c)])
        if clash := [c for c in added.column_names if c != "episode_index" and c in table.column_names]:
            raise SystemExit(f"{src.name} already has {clash[:3]}")
        extra = added.take(pa.array([where[int(e)] for e in table["episode_index"].to_pylist()], pa.int64()))
        for c in extra.column_names:
            if c != "episode_index":
                table = table.append_column(c, extra[c])
        for c, k in (("data/chunk_index", 0), ("data/file_index", 1)):
            values = [located[int(e)][k] for e in table["episode_index"].to_pylist()]
            table = table.set_column(table.column_names.index(c), c, pa.array(values, table.schema.field(c).type))
        relative = src.relative_to(root)
        (out / relative).parent.mkdir(parents=True, exist_ok=True)
        episodes_parquet.write(table, out / relative)
        for name, s in stats.items():
            cols = [c for c in table.column_names if c.startswith(f"stats/{name}/")]
            for row in table.select(cols).to_pylist():
                s.add({c.split("/")[-1]: v for c, v in row.items()})
    versions = {s.get("episode_meta", 1) for s in summaries}
    if len(versions) != 1:  # parts converted by different bundles: one meaning per root
        raise SystemExit(f"parts mix episode-meta versions {sorted(versions)}: reconvert the old ones")
    definition = definition_for(family, info["features"][HAND + "joints"].get("info", {}).get("source"))
    shared = feature_info(definition, options) | {"episode_meta": EPISODE_META[versions.pop()]}
    new_info = json.loads(json.dumps(info))
    if replace:
        new_info["features"] = {k: v for k, v in new_info["features"].items() if not k.startswith(PREFIX)}
    for name, (shape, dtype) in COLUMNS.items():
        if PREFIX + name in new_info["features"]:
            raise SystemExit(f"{PREFIX + name} already in info.json")
        new_info["features"][PREFIX + name] = {"dtype": dtype, "shape": shape, "names": None,
                                               "info": shared | {"content": CONTENT[name]}}  # fmt: skip
    total = sum(s["rows"] for s in summaries)
    if total != int(info["total_frames"]):
        raise SystemExit(f"{total} rows written, info says {info['total_frames']}")
    new_info["r4r_somax"] = {"format": FORMAT, "spec": "docs/ego-spec.md", "family": family,
                             "date": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                             "definition": definition.name} | provenance  # fmt: skip
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "meta/info.json").write_text(json.dumps(new_info, indent=2) + "\n")
    old = root / "meta/stats.json"
    out_stats = json.loads(old.read_text()) if old.exists() else {}
    for name, s in stats.items():
        if (found := s.result()) is not None:
            out_stats[name] = found
    (out / "meta/stats.json").write_text(json.dumps(out_stats) + "\n")
    summary = {"family": family, "files": len(files), "episodes": len(added), "frames": total,
               "hand_frames": sum(s["hand_frames"] for s in summaries),
               "data_files": {"before": len(files), "after": layout["files_after"]},
               "fit_s": round(sum(s["fit_s"] for s in summaries), 1),
               "convert_s": round(sum(s["seconds"] for s in summaries), 1)}  # fmt: skip
    (parts / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def is_somax_meta(column: str) -> bool:
    """A meta/episodes column this pass writes (r4r/somax/*, stats/<somax feature>/*)."""
    return column.startswith(("r4r/somax/", f"stats/{PREFIX}"))


CONTENT = {
    "global_orient": "SOMAHandLayer.pose poses[:, 0]: wrist rotation, axis-angle (rad), camera frame",
    "hand_pose": "SOMAHandLayer.pose poses[:, 1:]: joints 1-24 (Thumb1..PinkyEnd), T-pose-relative axis-angle; "
    "End joints 0",
    "shape": "SOMA native identity coefficients (20, SD units), one value per episode and hand",
    "scale": "SOMAHandLayer global_scale, one value per episode and hand",
    "transl": "SOMAHandLayer.pose global_translation (m): the wrist joint position, camera frame",
    "valid": "the hand was fitted (hand valid, ≥ 4 valid keypoints); all other somax values NaN when false",
    "fit_rms_mm": "RMS distance (mm) of the fitted keypoints (SOMA joints + the source's joint-definition "
    "offsets) to the valid unified joints",
    "fit_max_mm": "largest such distance (mm)",
    "flags": "bitmask (info.flags): sparse_input 1, high_residual 2, implausible_pose 4, bone_outlier 8, "
    "temporal_jump 16, not_converged 32, default_shape 64, chirality 128; 0 when not valid",
}
