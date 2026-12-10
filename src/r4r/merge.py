"""Export a dataset with r4r's outputs as a LeRobot v3 dataset (docs/output-spec.md, `r4r/1`).

`<dest>/<dataset>` is the delivered dataset with, in LeRobot's own places:

- per frame, r4r's features as new columns of the data parquet (the delivered columns are
  copied untouched), declared in `meta/info.json`;
- per episode, `r4r/*` columns (quality, QA verdicts, replay parameters) and
  `stats/<feature>/*` in `meta/episodes`;
- per dataset, the `r4r` provenance block of `meta/info.json`, `meta/stats.json`, and
  `meta/robot.json` + `meta/robot/` (the URDF r4r compiles, its meshes, the replayer).

Intrinsics are published in pixels of the delivered video: a camera r4r reads through its
priors' `crop` and `size` (one eye of a stereo video, a resized wrist) has its values mapped
back (`video_intrinsics`), and every camera's are checked against its video feature's `shape`
(`check_intrinsics`): a principal point off the centre of the camera's part of the video by
more than `PRINCIPAL_TOLERANCE` stops the export. Shards keep r4r's own pixels.

Every kinematic value is written by the published replayer (`r4r.replay`) from the published
inputs, after checking it against the reconstruction (`check_m` / `check_rad`), so the dataset
replays exactly. Episodes the reconstruction covers in full are exported with every delivered
episode (failed ones NaN); a sample is renumbered from 0 (`r4r/source_episode_index`). Videos are
linked file by file. A dataset whose priors groups bring their own descriptions stays one
dataset: one URDF per group (`robot.json` `groups`, `r4r/group` per episode). Joint features the
delivery lacks (an `r4r ik` or upstream side table) are published as `observation.joints.*`;
features r4r computes on load (`r4r.gripper_recovery`: `r4r/gripper.state`, `r4r/gripper.action`)
under their own names, next to the delivered columns they are computed from.
"""

from __future__ import annotations

import datetime
import functools
import hashlib
import json
import re
import logging
import math
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from r4r import episodes_parquet, replay
from r4r.checks.gripper_sample import is_sample, summary_of
from r4r.output import LAYOUT_KEY
from r4r.reconstruction import EPISODES_KEY

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from r4r.data.priors import CameraPrior, JsonObject
    from r4r.rago.robot import Robot

FORMAT = "r4r/1"
CHUNKS_SIZE = 1000
QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)
STATS_ROWS = 1_000_000  # rows sampled for `meta/stats.json` (evenly spread)
INTERNAL = ("observation.state_aligned", "action_aligned")  # shard columns not published
KINEMATIC = (".pose", ".gripper", ".aperture", ".fingertips")
# A published principal point lies within this share of the image's width and height of the
# centre of the camera's part of the video (`video_intrinsics`): real lenses are within ~6 %
# (every priors and episodes table value, 2026-11-19); values at another resolution are not
PRINCIPAL_TOLERANCE = 0.1

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MergeConfig:
    # A replayed value further than this from the reconstruction stops the export (m, rad)
    check_m: float = 1e-4
    check_rad: float = 1e-4


def merge(root: Path, reconstruction: Path, dest: Path, config: MergeConfig) -> Path:
    """Write `<dest>/<root.name>` (module doc) from the shards under `reconstruction` (the
    `r4r reconstruct` / `r4r produce` output: `<family>/<dataset>/` or that directory, with
    `group-<name>/` parts for priors groups that bring their own description)."""

    from r4r.describe import Assets

    parts = [_Part(g, shards, *_summaries(shards)) for g, shards in _parts(root, reconstruction)]
    parts = _split_parts(root, parts)
    records = {e: r for p in parts for e, r in p.records.items()}
    part_of = {e: p for p in parts for e in p.records}
    info = json.loads((root / "meta" / "info.json").read_text())
    every = info["total_episodes"]
    selection = list(range(every)) if len(records) == every else sorted(records)
    target = dest / root.name
    if target.exists():
        raise FileExistsError(f"{target}: exists")
    partial = target.with_name(f".{target.name}.{os.getpid()}.partial")
    (partial / "meta" / "robot").mkdir(parents=True)
    assets = Assets()
    models = {
        p.group: _model(root, p.layout, p.records, assets)
        for p in parts
        if any("error" not in r for r in p.records.values())
    }
    robot_json = _write_robot(partial, root, models, assets)
    layout = _union(parts, models)
    checks: dict[int, JsonObject] = {}
    verdicts: dict[int, JsonObject] = {}
    views: dict[int, dict[str, str]] | None = None
    widths = _video_widths(info)
    for directory in dict.fromkeys(part.shards[0].parent for part in parts):
        checks |= _checks(directory, widths)
        verdicts |= _verdicts(directory)
        found = _gripper_views(directory)
        if found is not None:
            views = (views or {}) | found
    episodes, sample, checked = _write_data(
        root, info, parts, part_of, selection, layout, models, robot_json, partial,
        checks, verdicts, config, views,
    )  # fmt: skip
    features = _features(info, layout)
    failed = sum(1 for e in selection if "error" in records.get(e, {"error": 1}))
    provenance = _provenance(root, len(selection), failed, checked)
    if (gripper := summary_of([p.shards[0].parent for p in parts])) is not None:
        provenance["gripper_view"] = gripper
    _write_info(partial, info, features, len(selection), episodes, provenance)
    _write_stats(partial, root, features, sample, layout)
    shutil.copyfile(root / "meta" / "tasks.parquet", partial / "meta" / "tasks.parquet")
    for name in ("provenance.json",):
        if (root / "meta" / name).exists():
            shutil.copyfile(root / "meta" / name, partial / "meta" / name)
    _link_videos(root, info, episodes, partial)
    _write_card(partial, provenance, robot_json)
    partial.rename(target)
    return target


@dataclass(frozen=True, slots=True)
class _Part:
    """One part of a reconstruction: a priors group with its own description (`group`), or the
    rest (None), with its shards, layout and per-episode records."""

    group: str | None
    shards: list[Path]
    layout: JsonObject
    records: dict[int, JsonObject]


def _parts(root: Path, reconstruction: Path) -> list[tuple[str | None, list[Path]]]:
    """The reconstruction's parts (`r4r.produce.output_parts`): the main shards, then each
    `group-<name>` part's."""

    nested = Path(root.parent.parent.name) / root.name
    base = reconstruction / nested if (reconstruction / nested).is_dir() else reconstruction
    found: list[tuple[str | None, list[Path]]] = []
    main = sorted(base.glob("shard-*.parquet"))
    if main:
        found.append((None, main))
    for directory in sorted(reconstruction.glob("group-*")):
        shards = sorted((directory / nested).glob("shard-*.parquet"))
        if shards:
            found.append((directory.name.removeprefix("group-"), shards))
    if not found:
        raise FileNotFoundError(f"{reconstruction}: no shard-*.parquet for {root.name}")
    return found


def group_mapping(
    root: Path, layout: JsonObject, group: str | None, station: str | None = None
) -> list[JsonObject]:
    """The layout's `state_mapping` (its joints, in its order) with the joint maps of priors
    group `group` (None: the dataset level) and station `station` (None: none): columns, signs,
    ranges, clips and offsets."""

    from r4r.data.lerobot import _episode_priors, _joints, _root
    from r4r.output import state_mapping

    priors = _episode_priors(root, group, station)
    joints = priors.joint_map(_joints(_root(root).robot, priors.replaced))
    names = tuple(m["joint"] for m in layout["state_mapping"])
    offsets = {} if priors.kinematics is None else dict(priors.kinematics.offsets)
    return json.loads(json.dumps(list(state_mapping(names, joints, offsets))))


# Station blocks that change what the published replayer must know: the joint map, the end
# effectors, the description, or a camera lens (ABC-130k's linear-gripper and fisheye stations,
# `r4r.data.priors`)
STATION_ROBOT_KEYS = ("joints", "ee", "description")


def _station_has_lens(block: Mapping[str, object]) -> bool:
    cameras = block.get("cameras")
    return isinstance(cameras, dict) and any(
        isinstance(c, dict) and c.get("lens") is not None for c in cameras.values()
    )


def _station_key(root: Path, episode: int) -> str | None:
    """The episode's station when its block sets `STATION_ROBOT_KEYS` or a camera lens
    (else None)."""

    from r4r.data.lerobot import _root
    from r4r.data.priors import load_episode_record

    stations = _root(root).priors.stations
    if not stations:
        return None
    record = load_episode_record(root, episode)
    station = None if record is None else record.station
    block = stations.get(station) if station is not None else None
    return (
        station
        if block and (any(k in block for k in STATION_ROBOT_KEYS) or _station_has_lens(block))
        else None
    )


def _robot_signature(root: Path, layout: JsonObject, group: str | None, station: str | None) -> str:
    """What the published description of (group, station) episodes depends on: the joint map
    (without offsets), the end effectors, the description file and each camera's lens."""

    from r4r.data.lerobot import _episode_priors

    priors = _episode_priors(root, group, station)
    ee = {k: repr(v) for k, v in sorted(priors.ee.items())}
    lenses = {
        cam: priors.cameras[cam].lens if cam in priors.cameras else "pinhole"
        for key in sorted(layout["cameras"])
        for cam in (key.removeprefix("observation.images.").removeprefix("observation."),)
    }
    mapping = _published_map(group_mapping(root, layout, group, station))
    return json.dumps([mapping, ee, priors.description, lenses], default=str)


def _station_group_name(
    root: Path, group: str | None, station: str, existing: set[str | None]
) -> str:
    """Published `robot.json` group name for a station block, disambiguated by lens if needed."""

    from r4r.data.lerobot import _episode_priors

    priors = _episode_priors(root, group, station)
    stem = Path(priors.description).stem if priors.description else f"station-{station}"
    name = stem if group is None else f"{group}.{stem}"
    if name in existing:
        tag = "-".join(sorted({c.lens for c in priors.cameras.values()}))
        if tag and f"{name}-{tag}" not in existing:
            return f"{name}-{tag}"
    while name in existing:
        name += "_"
    return name


def mapping_groups(
    root: Path, layout: JsonObject, episodes: list[int]
) -> list[tuple[str | None, JsonObject, list[int]]] | None:
    """A part without a description of its own split by the joint maps of its episodes' priors
    groups, when they differ: (group, layout with that group's `state_mapping`, episodes) per
    group whose map is not the dataset level's, the dataset level's map under None. None when
    every episode shares one map (the part stays whole, its layout as written).

    A shard's layout is that of its last episode, so one written `state_mapping` cannot hold
    for episodes of groups that map the state differently (robomind agilex-real
    `gripper-small-units`: the gripper column in other units); each such group is then
    published as a `robot.json` group of its own, chosen by `r4r/group`.

    Stations whose block sets a joint map, end effectors or a description (ABC-130k's
    linear-gripper stations) are split the same way: stations with the same published
    description share one `robot.json` group, named `<description stem>` (or `station-<s>`,
    prefixed by the priors group if any); its layout names the station (`robot_station`) so
    the published end effectors are the station's."""

    from r4r.data.lerobot import episode_group

    by_key: dict[tuple[str | None, str | None], list[int]] = {}
    for episode in episodes:
        key = (episode_group(root, episode), _station_key(root, episode))
        by_key.setdefault(key, []).append(episode)
    if len(by_key) == 1 and next(iter(by_key))[1] is None:  # every shard's layout is this group's
        return None
    # The published map leaves the offsets out (per episode, `r4r/joint_offsets`)
    try:
        level = _robot_signature(root, layout, None, None)
        signs = {k: _robot_signature(root, layout, *k) for k in by_key}
    except KeyError as error:  # a group without one of the layout's joints: left whole
        log.warning("%s: joint maps by group not compared (%s)", root.name, error)
        return None
    if all(v == level for v in signs.values()):
        return None
    names: dict[str, str | None] = {}  # signature -> published group name
    keys: dict[str | None, tuple[str | None, str | None]] = {}
    out: dict[str | None, list[int]] = {}
    for key, members in sorted(by_key.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        group, station = key
        sign = signs[key]
        if sign == level:
            name = None
        elif sign in names:
            name = names[sign]
        elif station is None:
            name = group
        else:
            name = _station_group_name(root, group, station, set(names.values()))
        names.setdefault(sign, name)
        keys.setdefault(name, key)
        out.setdefault(name, []).extend(members)

    def own(name: str | None) -> JsonObject:
        group, station = keys.get(name, (None, None))
        mapped = layout | {"state_mapping": group_mapping(root, layout, group, station)}
        return mapped | ({"robot_station": station} if station is not None else {})

    return [
        (g, own(g), sorted(members))
        for g, members in sorted(out.items(), key=lambda kv: (kv[0] is not None, kv[0] or ""))
    ]


def _published_map(mapping: list[JsonObject]) -> list[JsonObject]:
    return [{k: v for k, v in m.items() if k != "offset"} for m in mapping]


def _split_parts(root: Path, parts: list[_Part]) -> list[_Part]:
    """`parts` with the part of no own description split by joint map (`mapping_groups`)."""

    out = []
    for part in parts:
        episodes = list(part.records)
        split = None if part.group is not None else mapping_groups(root, part.layout, episodes)
        if split is None:
            out.append(part)
            continue
        out += [
            _Part(g, part.shards, layout, {e: part.records[e] for e in members})
            for g, layout, members in split
        ]
    return out


def _summaries(shards: list[Path]) -> tuple[JsonObject, dict[int, JsonObject]]:
    """The dataset's layout and each episode's record (the last shard holding it wins)."""

    layout, records = None, {}
    for path in shards:
        metadata = pq.read_schema(path).metadata or {}
        if LAYOUT_KEY in metadata:
            layout = json.loads(metadata[LAYOUT_KEY])
        for record in json.loads(metadata.get(EPISODES_KEY, b"[]")):
            records[int(record["episode"])] = record
    if layout is None:
        raise ValueError("no shard carries a layout (every episode failed?)")
    if not any("replay" in r for r in records.values()):
        raise ValueError("shards without replay records: reconstruct again with this r4r")
    return layout, records


def _video_widths(info: JsonObject) -> dict[str, float]:
    """Camera -> video width (px) from a LeRobot root's `meta/info.json`."""

    from r4r.data.lerobot import camera_name

    out: dict[str, float] = {}
    for key, feature in (info.get("features") or {}).items():
        if feature.get("dtype") != "video":
            continue
        width = (feature.get("info") or {}).get("video.width")
        names = feature.get("names") or []
        if width is None and "width" in names:
            width = feature["shape"][names.index("width")]
        if width is None and len(feature.get("shape") or []) >= 2:
            width = feature["shape"][1]
        if width:
            out[camera_name(key)] = float(width)
    return out


def _checks(directory: Path, widths: Mapping[str, float] | None = None) -> dict[int, JsonObject]:
    """Per source episode, the `r4r check` results in `directory/checks.parquet` (none when
    the checks were not run): the mean sync ρ and its flag, the frozen arm state (None when not
    checked), and per camera its sync ρ and estimated pixel error (`r4r.checks.episode`,
    normalised to 512 px wide when `widths` is given)."""

    path = directory / "checks.parquet"
    found = checks_of(pq.read_table(path).to_pylist(), widths) if path.exists() else {}
    integrity = directory / "integrity.parquet"
    if integrity.exists():
        with_integrity(found, pq.read_table(integrity).to_pylist())
    return found


def with_integrity(checks: dict[int, JsonObject], table_rows: list[dict]) -> None:
    """Add each episode's integrity result (`r4r.checks.integrity`, `integrity.parquet` rows)
    to its checks as `integrity`: severity, reasons, per-check flags, gripper faults."""

    from r4r.checks.integrity import CHECKS, severity

    for row in table_rows:
        episode = int(row["episode"])
        flags = {c: row.get(c) for c in CHECKS}
        checks.setdefault(episode, {})["integrity"] = {
            # from the flags with the current severities (a scan table written before a
            # severity changed, e.g. duplicate_copy invalid -> flag, follows the current one)
            "severity": severity({c: bool(v) for c, v in flags.items()}),
            "reasons": list(row.get("reasons") or []),
            "checks": flags,
            "gripper_faults": dict(
                f.split("=", 1) for f in (row.get("gripper_faults") or []) if "=" in f
            ),
        }


def checks_of(
    table_rows: list[dict], widths: Mapping[str, float] | None = None
) -> dict[int, JsonObject]:
    """`_checks` from the check table's rows (normalising `error_px` to 512 px wide per
    `docs/output-spec.md` when `widths` maps camera -> video width)."""

    from r4r.checks.episode import CheckConfig, episode_frozen, episode_sync, episode_video_black

    rows: dict[int, list[dict]] = {}
    for row in table_rows:
        rows.setdefault(int(row["episode"]), []).append(row)

    def value(x: float | None) -> float | None:
        return None if x is None or not np.isfinite(x) else round(float(x), 3)

    out: dict[int, JsonObject] = {}
    for episode, found in rows.items():
        rho, flagged = episode_sync(found, CheckConfig())
        cameras: dict[str, dict[str, float | None]] = {}
        for r in found:
            if r["method"] == "sync":
                cameras.setdefault(r["camera"], {})["sync_rho"] = value(1.0 - r["score"])
            elif r["method"] == "camera":
                px = r["estimate_px"]
                width = None if widths is None else widths.get(str(r["camera"]))
                if px is not None and width and np.isfinite(px):
                    px = float(px) * 512.0 / float(width)
                cameras.setdefault(r["camera"], {})["error_px"] = value(px)
        out[episode] = {
            "sync_rho": value(rho),
            "sync_flagged": flagged,
            "frozen": episode_frozen(found),
            "video_black": episode_video_black(found),
            "cameras": cameras,
        }
    return out


def _verdicts(directory: Path) -> dict[int, JsonObject]:
    """Per source episode, the per-camera QA verdicts of `r4r produce` (`verdicts.parquet`),
    none when the reconstruction did not come from `r4r produce`."""

    path = directory / "verdicts.parquet"
    if not path.exists():
        return {}
    return verdicts_of(pq.read_table(path).to_pylist())


def _gripper_views(directory: Path) -> dict[int, dict[str, str]] | None:
    """Per source episode, per arm, the wrist-view gripper check's verdict
    (`directory/gripper_view*.parquet`, `r4r.checks.gripper_view.view_files`); None without
    one."""

    from r4r.checks.gripper_view import view_files, views_of

    paths = view_files(directory)
    if not paths or is_sample(directory):  # a sample: `meta/info.json` only
        return None
    return views_of([r for p in paths for r in pq.read_table(p).to_pylist()])


def verdicts_of(table_rows: list[dict]) -> dict[int, JsonObject]:
    """`_verdicts` from the verdict table's rows."""

    out: dict[int, JsonObject] = {}
    for row in table_rows:
        cameras = out.setdefault(int(row["episode"]), {})
        cameras[row["camera"]] = {
            "verdict": row["verdict"],
            "reasons": [r for r in str(row.get("reasons") or "").split(",") if r],
            "qa_px": row.get("qa_px"),
        } | {k: row[k] for k in ("risk", "tip_px", "check_px") if k in row}
    return out


def check_limits_fail(record: JsonObject, verdicts: JsonObject | None) -> str | None:
    """Why the episode is not valid by its record's `check_limits` (camera → px at 512, from the
    episodes table: `r4r.data.priors.EpisodeRecord.check_limits`): the first camera whose
    `r4r produce` pixel check (`check_px` of its verdict) is over its limit or missing; None when
    every limit is met (or there is none)."""

    for camera, limit in (record.get("check_limits") or {}).items():
        px = ((verdicts or {}).get(camera) or {}).get("check_px")
        if px is None or not math.isfinite(float(px)):
            return f"{camera} check not measured (limit {limit:g} px)"
        if float(px) > float(limit):
            return f"{camera} check {float(px):.1f} px > {limit:g} px"
    return None


def valid(checks: JsonObject | None) -> bool | None:
    """An episode's verdict from its `r4r check` results: False when its state does not drive
    its video (`sync_flagged`), its arm state is frozen or its integrity scan found a fault of
    severity `invalid` (`r4r.checks.integrity`), True when both checks ran and
    passed, None otherwise (not checked; no calibrated camera to measure sync on)."""

    if checks is None:
        return None
    if checks.get("sync_flagged") or checks.get("frozen") or checks.get("video_black"):
        return False
    if (checks.get("integrity") or {}).get("severity") == "invalid":
        return False
    ran = checks.get("frozen") is not None and checks.get("sync_rho") is not None
    return True if ran else None


@dataclass(frozen=True, slots=True)
class _Model:
    """One published description: the compiled robot, its URDF and its `robot.json` entries."""

    robot: Robot[int, int, int]
    description: Path
    urdf_text: str
    joints: list[JsonObject]  # robot.json `joints`
    effectors: dict[str, JsonObject]
    cameras: dict[str, JsonObject]  # name → {video, lens, mount}
    origins: dict[str, tuple[int, str]]  # free body → (body index, URDF joint)
    base_link: str | None
    devices: list[JsonObject]
    lag: JsonObject
    joint_offsets: dict[str, float]
    # Joint features r4r adds (a side table the delivery lacks): published name → its name there
    side: dict[str, str]
    # Cameras whose mount turns within some episode (`r4r/camera/<cam>/link_turns`)
    turned: tuple[str, ...] = ()
    # Cameras whose link pose shifts by integer frames (`r4r/camera/<cam>/pose_shift`)
    pose_shifted: tuple[str, ...] = ()
    # Features r4r computes on load (`r4r.gripper_recovery`), published under their own names:
    # name → their `info.json` declaration
    derived: dict[str, JsonObject] = field(default_factory=dict)
    # A side table feature's full width (published name → columns): its columns past the last
    # mapped joint are published too, not cut off (tienkung-sim's upstream.state, 38 of 37)
    side_widths: dict[str, int] = field(default_factory=dict)

    @property
    def parsed(self) -> list[replay.Joint]:
        return replay.parse_urdf(self.urdf_text)

    def content(self, urdf: str) -> JsonObject:
        """This description's `robot.json` entries, its URDF at `urdf`."""

        return {
            "urdf": urdf,
            "source_description": self.description.name,
            "joints": self.joints,
            "lag": self.lag,
            "joint_offsets": self.joint_offsets,
            "bases": [{"name": "base", "feature": "observation.base.pose", "link": self.base_link}]
            + [{k: d[k] for k in ("name", "feature", "link")} for d in self.devices],
            "cameras": self.cameras,
            "effectors": self.effectors,
        }


def _write_robot(
    target: Path, root: Path, models: dict[str | None, _Model], assets: object
) -> JsonObject:
    """`meta/robot.json` and `meta/robot/` (each description's URDF, the shared meshes, the
    replayer, the delivered robot.json and any MJCF source under `source/`); a dataset mixing
    robots has one description per priors group (`groups`, chosen by `r4r/group`). Returns the
    robot.json content."""

    meta = target / "meta"
    for source, asset in assets.files.items():  # type: ignore[attr-defined]
        out = meta / "robot" / "assets" / asset
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            if out.read_bytes() != source.read_bytes():
                raise ValueError(f"URDF asset filename collision at {out} from {source}")
            continue
        shutil.copyfile(source, out)
    shutil.copyfile(Path(replay.__file__), meta / "robot" / "replay.py")
    shutil.copyfile(Path(replay.__file__).with_name("schema.json"), meta / "robot" / "schema.json")
    (meta / "robot" / "source").mkdir()
    delivered = root / "meta" / "robot.json"
    old: JsonObject = {}
    if delivered.exists():
        shutil.copyfile(delivered, meta / "robot" / "source" / "robot.json")
        old = json.loads(delivered.read_text())
    entries: dict[str | None, JsonObject] = {}
    for group, model in models.items():
        name = model.description.stem + ("" if group is None else f".{group}")
        (meta / "robot" / f"{name}.urdf").write_text(model.urdf_text)
        if model.description.suffix.lower() != ".urdf":
            shutil.copyfile(model.description, meta / "robot" / "source" / model.description.name)
        entries[group] = model.content(f"robot/{name}.urdf")
    top = None if None in entries else next(iter(entries))
    content = {
        "format": FORMAT,
        "embodiment": old.get("embodiment"),
        "up_axis": old.get("up_axis", "z"),
        **entries[top],
        "groups": {str(g): e for g, e in entries.items() if g != top},
    }
    (meta / "robot.json").write_text(json.dumps(content, indent=1) + "\n")
    return content


def _union(parts: list[_Part], models: dict[str | None, _Model]) -> JsonObject:
    """One layout for every part: their features (the side tables' joint features too) and
    cameras."""

    features: dict[str, JsonObject] = {}
    cameras: dict[str, JsonObject] = {}
    for part in parts:
        features |= {n: f for n, f in part.layout["features"].items() if n not in features}
        cameras |= {k: v for k, v in part.layout["cameras"].items() if k not in cameras}
    for model in models.values():
        for name, width in _side_widths(model).items():
            features[name] = {
                "dtype": "float32",
                "shape": [width],
                "names": None,
                "info": {"source": "r4r: joint states the delivery lacks (IK, upstream records)"},
            }
        features |= {n: dict(f) for n, f in model.derived.items()}
    return {"features": features, "cameras": cameras}


def _side_widths(model: _Model) -> dict[str, int]:
    return {
        j["feature"]: max(
            model.side_widths.get(j["feature"], 0),
            max(k["index"] for k in model.joints if k["feature"] == j["feature"]) + 1,
        )
        for j in model.joints
        if j["feature"] in model.side
    }


def record_keys(records: dict[int, JsonObject]) -> JsonObject:
    """What a part's description takes from its episodes' records: the first reconstructed
    episode, the joints with replay offsets, the bodies with per-episode origins and the
    cameras with keyframed turns (a sharded
    export computes them once over every record, `r4r.export`)."""

    return {
        "first": min(e for e, r in records.items() if "error" not in r),
        "offsets": sorted(
            {j for r in records.values() for j in r.get("replay", {}).get("joint_offsets", {})}
        ),
        "bodies": sorted(
            {b for r in records.values() for b in r.get("replay", {}).get("bodies", {})}
        ),
        # Cameras whose mount turns within some episode: from the records too, since the
        # episodes table holding the turns (a setup stage's output, deco50's head mount) may
        # not be where the merge or export runs
        "turned": sorted(
            {c for r in records.values() for c in r.get("replay", {}).get("camera_turns", {})}
        ),
        "pose_shifted": sorted(
            {
                c
                for r in records.values()
                for c in r.get("replay", {}).get("camera_pose_shifts", {})
            }
        ),
    }


def _model(
    root: Path, layout: JsonObject, records: dict[int, JsonObject], assets: object
) -> _Model:
    """A part's description as published (module doc of `r4r.describe`): the dataset's
    priors, or its group's for a group with its own description."""

    return model_from_keys(root, layout, record_keys(records), assets)


def model_from_keys(root: Path, layout: JsonObject, keys: JsonObject, assets: object) -> _Model:
    """`_model` from `record_keys` (the records themselves not needed)."""

    from r4r.data.lerobot import load_episode, state_feature
    from r4r.data.priors import load_priors, pose_shifted_cameras, turned_cameras
    from r4r.describe import first_joint_name, urdf
    from r4r.effectors import effectors
    from r4r.rago.robot import body_mounts, load_robot

    first = int(keys["first"])
    episode = load_episode(root, first, decode=())
    priors = load_priors(root) if episode.priors.group is None else episode.priors
    if layout.get("robot_station") is not None:  # a station-level robot (`mapping_groups`)
        from r4r.data.lerobot import _episode_priors

        ee_priors = _episode_priors(root, episode.priors.group, layout["robot_station"])
    else:
        ee_priors = priors
    robot = load_robot(episode.robot, bodies=body_mounts(priors))
    devices = [b for b in layout["bases"] if b["name"] != "base"]
    base_link = layout["bases"][0]["link"]
    bases = {d["link"]: tuple(d["chain"]) for d in devices}
    if base_link is not None:
        bases[base_link] = ()
    text, _ = urdf(robot, root.name, episode.robot, bases, assets)  # type: ignore[arg-type]

    chain = {j for d in devices for j in d["chain"]}
    from r4r.data.lerobot import _root

    info = json.loads((root / "meta" / "info.json").read_text())
    feature = state_feature(root)
    tables = _root(root).tables
    spans: list[tuple[str, int]] = []
    side: dict[str, str] = {}
    side_widths: dict[str, int] = {}
    for name in (feature,) if isinstance(feature, str) else feature:
        name = tables.resolve(name)  # the root's own name (a Hub copy's `publisher.<name>`)
        if name in info["features"]:
            width = int(np.prod(info["features"][name]["shape"]))
        elif name in tables.derived:  # computed on load (`r4r.gripper_recovery`): own name
            width = int(np.prod(tables.features[name]["shape"]))
            side[name] = name
        else:  # a side table's feature (`r4r ik`, upstream records): published by the export
            table = tables.side
            if table is None or name not in table.features:
                raise ValueError(f"{root}: state feature {name} is in no table")
            width = int(np.prod(table.features[name]["shape"]))
            side[f"observation.joints.{name}"] = name
            name = f"observation.joints.{name}"
            side_widths[name] = width
        spans += [(name, k) for k in range(width)]
    joints: list[JsonObject] = []
    for m in layout["state_mapping"]:
        if m["joint"] in chain:
            continue
        feature_name, column = spans[int(m["column"])]
        entry = {"joint": m["joint"], "feature": feature_name, "index": column}
        entry |= {"sign": float(m["sign"]), "from": m["from"], "to": m["to"]}
        entry |= {"clip": m.get("clip"), "play": m.get("play"), "period": m.get("period")}
        if m.get("squeeze"):
            squeeze = m["squeeze"]
            command_feature, command_index = spans[int(squeeze["column"])]
            entry["squeeze"] = {
                "feature": command_feature,
                "index": command_index,
                "gap": float(squeeze["gap"]),
                "offset": float(squeeze["offset"]),
            }
        if m.get("knots"):
            entry["knots"] = [[float(x), float(q)] for x, q in m["knots"]]
        joints.append(entry)
    listed = {j["joint"] for j in joints}
    extra = sorted(set(keys["offsets"]) - listed - chain)
    joints += [{"joint": j, "feature": None, "index": None, "sign": 1.0} for j in extra]

    def point(body: int, offset: object) -> JsonObject:
        return {"link": robot.body_names[body], "offset": [float(v) for v in offset]}

    from r4r.describe import origin_vector

    found = {}
    for e in effectors(robot, ee_priors):
        tips = {
            n: point(b, o)
            for n, b, o in zip(
                e.fingertip_names, e.fingertip_bodies, e.fingertip_offsets.tolist(), strict=True
            )
        }
        parallel = e.type == "parallel" and len(e.pads) == 2
        found[e.arm] = {
            "type": e.type,
            "preset": e.preset,
            "link": e.body_name,
            "link_from_ee": origin_vector(e.body_from_ee.double().numpy()),
            "pads": [point(b, o) for b, o in e.pads] if parallel else [],
            "closed": float(e.closed),
            "fingertips": tips,
            "aperture": "gripper"
            if parallel
            else ("thumb-index" if {"thumb", "index"} <= set(tips) else None),
            "opening_source": ee_priors.gripper_source if parallel else None,
            "actuation": None
            if e.actuation is None
            else {"feature": tables.resolve(e.actuation.feature), "index": e.actuation.index},
        }
    cameras = {}
    for key, facts in layout["cameras"].items():
        cam = key.removeprefix("observation.images.").removeprefix("observation.")
        lens = ee_priors.cameras[cam].lens if cam in ee_priors.cameras else facts["camera.lens"]
        cameras[cam] = {"video": key, "lens": lens, "mount": facts["camera.mount"]}
    free = set(keys["bodies"])
    origins = {b: (robot.body(b), first_joint_name(robot, robot.body(b))) for b in sorted(free)}
    fitted = priors.kinematics
    lag = layout.get("lag_frames", {})
    return _Model(
        robot=robot,
        description=episode.robot,
        urdf_text=text,
        joints=joints,
        effectors=found,
        cameras=cameras,
        origins=origins,
        base_link=base_link,
        devices=devices,
        lag={
            "state_shift": int(lag.get("state_shift", 0)),
            "time_offset": float(lag.get("time_offset", 0.0)),
            "joint_time_offsets": dict(lag.get("joint_time_offsets", {})),
        },
        joint_offsets={} if fitted is None else {k: float(v) for k, v in fitted.offsets.items()},
        side=side | {n: n for n in tables.derived if n not in side},
        turned=tuple(sorted(set(turned_cameras(root)) | set(keys.get("turned", [])))),
        pose_shifted=tuple(
            sorted(set(pose_shifted_cameras(root)) | set(keys.get("pose_shifted", [])))
        ),
        derived={n: dict(tables.features[n]) for n in sorted(tables.derived)},
        side_widths=side_widths,
    )


def _camera_links(root: Path, episode: int, cameras: list[str]) -> dict[str, str]:
    """Each camera's link in this episode (`world` for a static one; ignored cameras too)."""

    from r4r.data.lerobot import load_episode

    loaded = load_episode(root, episode, decode=())
    links = {
        c.name: (c.prior.link or c.mount or replay.WORLD) if c.moving else replay.WORLD
        for c in loaded.cameras
    }
    return {c: links.get(c, replay.WORLD) for c in cameras}


def _main_rows(root: Path, info: dict, row: dict) -> pa.Table:
    """One episode's rows of the delivered data file (every column)."""

    from r4r.source_view import data_file

    path = data_file(
        root,
        info["data_path"].format(
            chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
        ),
    )
    handle = pq.ParquetFile(path)
    from r4r.data.tables import _row_group_episodes

    spans = _row_group_episodes(handle)
    episode = row["episode_index"]
    groups = np.flatnonzero((spans[:, 0] <= episode) & (spans[:, 1] >= episode)).tolist()
    table = handle.read_row_groups(groups)
    return table.filter(pa.array(table["episode_index"].to_numpy() == episode))


def _main_episodes(root: Path, episodes: list[int]) -> dict[int, dict]:
    wanted = np.asarray(episodes, dtype=np.int64)
    out = {}
    for path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        span = pq.read_table(path, columns=["episode_index"])["episode_index"].to_numpy()
        inside = np.isin(span, wanted)
        if inside.any():
            for r in pq.read_table(path).filter(pa.array(inside)).to_pylist():
                out[int(r["episode_index"])] = r
    return out


def _r4r_rows(shards: list[Path]) -> Iterator[tuple[int, pa.Table]]:
    """Each episode's r4r rows, shard by shard."""

    for path in shards:
        table = pq.read_table(path)
        if not table.num_rows:
            continue
        table = table.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
        episode = table["episode_index"].to_numpy()
        cuts = np.flatnonzero(np.diff(episode)) + 1
        for start, stop in zip([0, *cuts.tolist()], [*cuts.tolist(), len(episode)], strict=True):
            yield int(episode[start]), table.slice(start, stop - start)


def _array(column: pa.ChunkedArray | pa.Array, rows: int) -> np.ndarray:
    flat = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    while pa.types.is_fixed_size_list(flat.type) or pa.types.is_list(flat.type):
        flat = flat.flatten()
    return np.asarray(flat.to_numpy(zero_copy_only=False), np.float64).reshape(rows, -1)


def _column(values: np.ndarray, shape: list[int]) -> pa.Array:
    """`[T, *shape]` float values as LeRobot stores a feature: a float32 scalar for `[1]`, a
    fixed-size list for `[n]`, a list of fixed-size lists for `[n, m]`."""

    count = len(values)
    flat = pa.array(np.asarray(values, np.float32).reshape(-1))
    if shape == [1]:
        return flat
    for size in reversed(shape):
        flat = pa.FixedSizeListArray.from_arrays(flat, size)
    assert len(flat) == count
    return flat


def _mount(
    link: np.ndarray | None, pose: np.ndarray, turns: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """`link_from_x` from an entity's poses `[T, 7]` and its link's `[T, 4, 4]` (None: the
    entity is the mount itself), at the middle finite frame, and its spread over the episode
    (m + rad: a correction that is not rigid on the link shows here); `turns` `[T, 4, 4]`: the
    camera's keyframed turns about the link's origin, taken out first."""

    at = replay.pose_matrix(pose)
    if link is None:
        relative = at
    else:  # frames where the link has no pose (a hand's lost tracking: NaN) are left out
        relative = np.full_like(at, np.nan)
        posed = np.isfinite(link).all((1, 2)) & np.isfinite(at).all((1, 2))
        posed[posed] = np.abs(np.linalg.det(link[posed, :3, :3])) > 1e-6
        relative[posed] = np.linalg.inv(link[posed]) @ at[posed]
    if turns is not None:
        relative = np.swapaxes(turns, -1, -2) @ relative
    finite = np.flatnonzero(np.isfinite(relative).all((1, 2)))
    if not len(finite):
        return np.full((4, 4), np.nan), 0.0
    mount = relative[finite[len(finite) // 2]]
    diff = np.linalg.inv(mount) @ relative[finite]
    angle = np.arccos(np.clip((np.trace(diff[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1))
    return mount, float(np.abs(diff[:, :3, 3]).max() + angle.max())


def _params(
    model: _Model, robot_json: JsonObject, record: JsonObject, links: dict[str, str]
) -> JsonObject:
    """The episode's replay parameters (spec 'Per-episode columns'), mounts still unknown."""

    from r4r.describe import joint_origin

    rp = record["replay"]
    offsets = rp["joint_offsets"]
    out: JsonObject = {
        "r4r/state_shift": int(rp["state_shift"]),
        "r4r/time_offset": float(rp["time_offset"]),
        "r4r/time_offset_solve": float(rp.get("time_offset_solve", 0.0)),
        "r4r/joint_offsets": [float(offsets.get(j["joint"], 0.0)) for j in robot_json["joints"]],
    }
    pfb = model.robot.parent_from_body.double().numpy()
    for body, (b, joint) in model.origins.items():
        value = rp["bodies"].get(body)
        offset = pfb[b] if value is None else replay.pose_matrix(np.asarray(value))
        out[f"r4r/joint/{joint}/origin"] = replay.pose_vector(
            joint_origin(model.robot, b, offset)
        ).tolist()
    for cam, link in links.items():
        out[f"r4r/camera/{cam}/link"] = link
    turns = rp.get("camera_turns", {})
    for cam in model.turned:
        out[f"r4r/camera/{cam}/link_turns"] = [list(map(float, k)) for k in turns.get(cam, [])]
    pose_shifts = rp.get("camera_pose_shifts", {})
    for cam in model.pose_shifted:
        out[f"r4r/camera/{cam}/pose_shift"] = int(pose_shifts.get(cam, 0))
    return out


def _nan_params(model: _Model, robot_json: JsonObject) -> JsonObject:
    nan7 = [math.nan] * 7
    out: JsonObject = {
        "r4r/state_shift": 0,
        "r4r/time_offset": math.nan,
        "r4r/time_offset_solve": math.nan,
        "r4r/joint_offsets": [math.nan] * len(robot_json["joints"]),
    }
    out |= {f"r4r/joint/{j}/origin": nan7 for _, j in model.origins.values()}
    out |= {f"r4r/camera/{c}/link": None for c in model.cameras}
    out |= {f"r4r/camera/{c}/link_from_camera": nan7 for c in model.cameras}
    out |= {f"r4r/camera/{c}/link_turns": [] for c in model.turned}
    out |= {f"r4r/camera/{c}/pose_shift": 0 for c in model.pose_shifted}
    out |= {f"r4r/ee/{a}/link_from_ee": nan7 for a in model.effectors}
    out |= {f"r4r/ee/{a}/shift": [math.nan] * 3 for a in model.effectors}
    return out


def _shifts(record: JsonObject, arms: list[str]) -> dict[str, np.ndarray]:
    """Per end effector, the episode-frame translation `r4r correct --arm-mode shift` applied
    (`corrections`, `<camera>:<arm>` entries with `shift_m`), zero when none."""

    out = {arm: np.zeros(3) for arm in arms}
    for entry in (record.get("corrections") or {}).values():
        if isinstance(entry, dict) and entry.get("applied") and entry.get("shift_m") is not None:
            out[entry["arm"]] = out[entry["arm"]] + np.asarray(entry["shift_m"], np.float64)
    return out


@dataclass(frozen=True, slots=True)
class CameraView:
    """How a camera's frames come from its video: the part of the video (`region`: x, y,
    width, height in the video's pixels; the priors' `crop`, else the whole frame) resized to
    `size` (width, height; the priors' `size`, else the region's), and the video's own (width,
    height) from its feature's `shape` in `meta/info.json`."""

    region: tuple[int, int, int, int]
    size: tuple[int, int]
    video: tuple[int, int]


@functools.cache
def camera_views(root: Path) -> dict[str, CameraView]:
    """Every video camera of the root (`CameraView`), by camera name."""

    from r4r.data.priors import load_priors

    features = json.loads((root / "meta" / "info.json").read_text())["features"]
    return views_of(features, load_priors(root).cameras)


def views_of(features: JsonObject, cameras: Mapping[str, CameraPrior]) -> dict[str, CameraView]:
    """`CameraView`s of the video `features` of `meta/info.json` with the priors' `cameras`."""

    from r4r.data.lerobot import camera_name

    out = {}
    for key, feature in features.items():
        if feature.get("dtype") != "video":
            continue
        name = camera_name(key)
        video = (int(feature["shape"][1]), int(feature["shape"][0]))  # [height, width, channels]
        prior = cameras.get(name)
        crop = None if prior is None else prior.crop
        region = (0, 0, video[0], video[1]) if crop is None else crop
        size = None if prior is None else prior.size
        out[name] = CameraView(region, (region[2], region[3]) if size is None else size, video)
    return out


def video_intrinsics(values: np.ndarray, view: CameraView) -> np.ndarray:
    """`fx fy cx cy` rows `[T, 4]` at the camera's frames (r4r's own pixels: the priors' crop
    and size) in pixels of the delivered video (docs/output-spec.md), OpenCV pixel centres:
    `f · s` and `(c + ½) · s − ½ + offset`, `s` the region's size over the frames'. Distortion
    coefficients act on normalised coordinates and do not change."""

    x, y, width, height = view.region
    sx, sy = width / view.size[0], height / view.size[1]
    out = np.array(values, dtype=np.float64, copy=True)
    out[:, 0] *= sx
    out[:, 1] *= sy
    out[:, 2] = (out[:, 2] + 0.5) * sx - 0.5 + x
    out[:, 3] = (out[:, 3] + 0.5) * sy - 0.5 + y
    return out


def check_intrinsics(name: str, values: np.ndarray, view: CameraView) -> None:
    """Raise unless the published `fx fy cx cy` rows (NaN rows: not calibrated) belong to the
    video feature's `shape`: positive focals and the principal point within
    `PRINCIPAL_TOLERANCE` of the centre of the camera's part of the video, which lies inside
    the video. Values left at another resolution (a resize not undone, a copy of the dataset
    at another size without the priors' `resolution`) fail it."""

    x, y, width, height = view.region
    if x < 0 or y < 0 or x + width > view.video[0] or y + height > view.video[1]:
        raise ValueError(f"camera {name}: part {view.region} outside a {view.video} video")
    rows = values[np.isfinite(values).all(1)]
    if not len(rows):
        return
    centre = np.array([x + (width - 1) / 2, y + (height - 1) / 2])
    off = np.abs(rows[:, 2:] - centre) / np.array([width, height])
    if (rows[:, :2] <= 0).any() or (off > PRINCIPAL_TOLERANCE).any():
        worst = rows[np.argmax(off.max(1))]
        raise ValueError(
            f"camera {name}: published intrinsics {worst.round(2).tolist()} do not match its"
            f" {view.video[0]}x{view.video[1]} video (part {view.region}): principal point"
            f" {off.max():.1%} of the image from its centre, over {PRINCIPAL_TOLERANCE:.0%}"
        )


def _video_pixels(root: Path, stored: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """`stored` with every camera's intrinsics in pixels of its delivered video
    (`video_intrinsics`), each checked (`check_intrinsics`)."""

    out = dict(stored)
    for cam, view in camera_views(root).items():
        key = f"observation.camera.{cam}.intrinsics"
        if key in out:
            out[key] = video_intrinsics(out[key], view)
            check_intrinsics(cam, out[key], view)
    return out


def _published(
    root: Path,
    model: _Model,
    robot_json: JsonObject,
    record: JsonObject,
    source: pa.Table,
    ours: pa.Table,
    layout: JsonObject,
    side: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], JsonObject, tuple[float, float]]:
    """One reconstructed episode's published values (r4r features, `[T, ...]`), its replay
    parameters, and the largest replay-vs-reconstruction difference (m, rad)."""

    count = source.num_rows
    features = layout["features"]
    stored = {
        n: _array(ours[n], count) for n in features if n not in INTERNAL and n in ours.column_names
    }
    stored = _video_pixels(root, stored)
    links = _camera_links(root, int(record["episode"]), list(model.cameras))
    params = _params(model, robot_json, record, links)
    read = {j["feature"] for j in robot_json["joints"] if j.get("feature")}
    read |= {j["squeeze"]["feature"] for j in robot_json["joints"] if j.get("squeeze")}
    columns = dict(side) | {f: _array(source[f], count) for f in sorted(read) if f not in side}
    columns |= {b["feature"]: stored[b["feature"]] for b in robot_json["bases"]}
    episode = params | {"length": count}
    urdf = model.parsed
    q = replay.joint_positions(robot_json, episode, columns, urdf)
    bases = {
        b["link"]: replay.base_matrix(b, columns[b["feature"]])
        for b in robot_json["bases"]
        if b.get("link")
    }
    origins = {
        k.split("/")[2]: replay.pose_matrix(np.asarray(v))
        for k, v in params.items()
        if k.startswith("r4r/joint/")
    }
    poses = replay.link_poses(urdf, q, bases, origins, count)
    spread: dict[str, float] = {}
    for cam, link in links.items():
        pose = stored[f"observation.camera.{cam}.pose"]
        keys = params.get(f"r4r/camera/{cam}/link_turns")
        turns = replay.turn_matrices(keys, count) if keys and link != replay.WORLD else None
        link_poses = None if link == replay.WORLD else poses[link]
        shift = int(params.get(f"r4r/camera/{cam}/pose_shift") or 0)
        if link_poses is not None and shift:
            link_poses = link_poses[np.clip(np.arange(count) + shift, 0, count - 1)]
        mount, spread[cam] = _mount(link_poses, pose, turns)
        params[f"r4r/camera/{cam}/link_from_camera"] = replay.pose_vector(mount).tolist()
    shifts = _shifts(record, list(model.effectors))
    for arm, e in model.effectors.items():
        pose = stored[f"observation.ee.{arm}.pose"].copy()
        pose[:, :3] -= shifts[arm]
        mount, spread[arm] = _mount(poses[e["link"]], pose)
        params[f"r4r/ee/{arm}/link_from_ee"] = replay.pose_vector(mount).tolist()
        params[f"r4r/ee/{arm}/shift"] = shifts[arm].tolist()
    # A hand whose recorded jaw opening is a fault (`r4r.checks.gripper`): its finger joints are
    # unknown, so its gripper, aperture and fingertips are NaN, in the replay as in the record
    faults = gripper_faults(root, robot_json, layout, columns, record.get("integrity_gripper"))
    if faults:
        record["gripper_faults"] = {arm: kind for arm, (kind, _) in faults.items()}
        offsets = list(params["r4r/joint_offsets"])
        for _, joints in faults.values():
            for k in joints:
                offsets[k] = math.nan
        params["r4r/joint_offsets"] = offsets
        for arm in faults:
            for name in ("gripper", "aperture", "fingertips"):
                key = f"observation.ee.{arm}.{name}"
                if key in stored:
                    stored[key] = np.full_like(stored[key], np.nan)
    values = replay.episode_values(robot_json, params | {"length": count}, columns, urdf)
    worst = replay.errors(values, stored)
    check = (
        max((d for d, _ in worst.values()), default=0.0),
        max((r for _, r in worst.values()), default=0.0),
    )
    record["export"] = {
        "mount_spread": {k: round(v, 9) for k, v in spread.items()},
        "check_m": check[0],
        "check_rad": check[1],
    }
    return side | stored | values, params, check


def _write_data(
    root: Path,
    info: dict,
    parts: list[_Part],
    part_of: dict[int, _Part],
    selection: list[int],
    layout: JsonObject,
    models: dict[str | None, _Model],
    robot_json: JsonObject,
    target: Path,
    checks: dict[int, JsonObject],
    verdicts: dict[int, JsonObject],
    config: MergeConfig,
    views: dict[int, dict[str, str]] | None = None,
) -> tuple[pa.Table, dict[str, list[np.ndarray]], tuple[float, float]]:
    """Data files and `meta/episodes` (module doc); also a sample of r4r's values for the
    statistics and the largest replay-vs-reconstruction difference (m, rad)."""

    main = _main_episodes(root, selection)
    features = {n: f for n, f in layout["features"].items() if n not in INTERNAL}
    shards = list(dict.fromkeys(s for p in parts for s in p.shards))  # parts may share shards
    ours = dict(_r4r_rows(shards))
    limit = float(info.get("data_files_size_in_mb", 100)) * 2**20
    writer, size, chunk, file, total = None, 0.0, 0, 0, 0
    meta: list[dict[str, object]] = []
    samples: dict[str, list[np.ndarray]] = {n: [] for n in features}
    every = max(1, sum(main[e]["length"] for e in selection) // STATS_ROWS)
    worst = (0.0, 0.0)
    default = next(iter(models.values()))
    gripper_check = gripper_checked(root)
    for new, source in enumerate(selection):
        row = main[source]
        base = _main_rows(root, info, row)
        count = base.num_rows
        part = part_of.get(source)
        group = None if part is None else part.group
        model = models.get(group, default)
        # The top-level robot (or a group whose every episode failed) is named by null
        group = group if group in robot_json["groups"] else None
        robot = replay.description(robot_json, group)
        record = dict(records_of(part, source))
        record |= integrity_gripper(checks.get(source))
        values: dict[str, np.ndarray] = {}
        if "error" not in record and source in ours:
            frames = ours[source]["frame_index"].to_numpy()
            if not np.array_equal(frames, np.arange(count)):
                raise ValueError(f"episode {source}: frames {len(frames)} of {count} (--stride 1)")
            side = _side_values(root, model, source, count)
            assert part is not None
            values, params, check = _published(
                root, model, robot, record, base, ours[source], part.layout, side
            )
            if check[0] > config.check_m or check[1] > config.check_rad:
                raise ValueError(f"episode {source}: replay differs from r4r by {check}")
            worst = (max(worst[0], check[0]), max(worst[1], check[1]))
        else:
            params = _nan_params(model, robot)
        table = base
        if new != source:
            table = _set(table, "episode_index", pa.array(np.full(count, new, dtype=np.int64)))
        table = _set(table, "index", pa.array(np.arange(total, total + count, dtype=np.int64)))
        stats: dict[str, object] = {}
        for name, f in features.items():
            value = values.get(name)
            if value is None:  # failed, or a feature of another group's robot
                value = np.full((count, *f["shape"]), np.nan)
            value = np.asarray(value, np.float64).reshape(count, *f["shape"])
            table = _set(table, name, _column(value, list(f["shape"])))
            stats |= {f"stats/{name}/{k}": v for k, v in _stats(value).items()}
            if new % every == 0:
                samples[name].append(value)
        if writer is None or size >= limit:
            if writer is not None:
                writer.close()
                file += 1
                if file == CHUNKS_SIZE:
                    chunk, file = chunk + 1, 0
            path = target / info["data_path"].format(chunk_index=chunk, file_index=file)
            path.parent.mkdir(parents=True, exist_ok=True)
            writer, size = pq.ParquetWriter(path, table.schema), 0.0
        writer.write_table(table, row_group_size=max(count, 1))
        size += table.nbytes / 4  # parquet compresses these tables about 4×
        meta.append(
            row
            | stats
            | {
                "episode_index": new,
                "dataset_from_index": total,
                "dataset_to_index": total + count,
                "data/chunk_index": chunk,
                "data/file_index": file,
                "r4r/group": group,
            }
            | _quality(
                record,
                source,
                checks.get(source),
                verdicts.get(source),
                model,
                gripper_check,
                None if views is None else views.get(source, {}),
            )  # fmt: skip
            | params
        )
        total += count
    assert writer is not None
    writer.close()
    return _write_episodes(target, meta, limit), samples, worst


# The route of an episode no shard holds: a run stopped before every shard was produced (a
# partial export: `r4r produce --finalize only --partial`), written NaN and not valid
NOT_PRODUCED = "not_produced"


def not_produced(source: int) -> JsonObject:
    return {"episode": source, "error": "not produced", "route": NOT_PRODUCED}


def records_of(part: _Part | None, source: int) -> JsonObject:
    if part is None:
        return not_produced(source)
    return part.records[source]


def _side_values(root: Path, model: _Model, episode: int, count: int) -> dict[str, np.ndarray]:
    """The episode's joint features from the dataset's side table, by published name."""

    if not model.side:
        return {}
    from r4r.data.lerobot import _root

    tables = _root(root).tables
    names = list(model.side.values())
    computed = [n for n in names if n in tables.derived]
    found = tables.rows(episode, computed) if computed else {}
    stored = [n for n in names if n not in tables.derived]
    if stored:
        assert tables.side is not None
        found |= tables.side.rows(episode, stored)
    out = {}
    for published, name in model.side.items():
        value = np.asarray(found[name], np.float32).astype(np.float64).reshape(count, -1)
        out[published] = value
    return out


def _write_episodes(target: Path, rows: list[dict[str, object]], limit: float) -> pa.Table:
    """`meta/episodes/chunk-*/file-*.parquet` in files of about `limit` bytes (LeRobot's
    chunked layout), every file in one schema; returns the episode index columns."""

    keys = list(dict.fromkeys(k for row in rows for k in row))
    rows = [{k: row.get(k) for k in keys} for row in rows]
    files: list[list[dict[str, object]]] = [[]]
    size = 0.0
    for row in rows:
        if files[-1] and size >= limit:
            files.append([])
            size = 0.0
        files[-1].append(row)
        size += len(json.dumps(row, default=str)) / 4  # parquet compresses rows ~4× vs JSON
    tables = []
    for k, part in enumerate(files):
        chunk, file = divmod(k, CHUNKS_SIZE)
        for row in part:
            row |= {"meta/episodes/chunk_index": chunk, "meta/episodes/file_index": file}
        tables.append(pa.Table.from_pylist(part))
    schema = pa.unify_schemas([t.schema for t in tables], promote_options="permissive")
    for k, table in enumerate(tables):
        chunk, file = divmod(k, CHUNKS_SIZE)
        path = target / "meta" / "episodes" / f"chunk-{chunk:03d}" / f"file-{file:03d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        table = table.select(schema.names)
        episodes_parquet.write(table if table.schema.equals(schema) else table.cast(schema), path)
    keep = ["episode_index", "length", *[n for n in schema.names if n.startswith("videos/")]]
    return pa.concat_tables([t.select(keep) for t in tables], promote_options="permissive")


def integrity_gripper(checks: JsonObject | None) -> JsonObject:
    """`{"integrity_gripper": {arm: fault}}` when the episode's integrity scan found gripper
    channel faults (their values are written NaN, `_published`), else `{}`."""

    found = ((checks or {}).get("integrity") or {}).get("gripper_faults") or {}
    return {"integrity_gripper": dict(found)} if found else {}


def gripper_checked(root: Path) -> bool:
    """Whether the dataset's priors ask for the gripper channel check (`r4r.checks.gripper`)."""

    from r4r.data.lerobot import _root

    return _root(root).priors.gripper_faults is not None


def gripper_faults(
    root: Path,
    robot_json: JsonObject,
    layout: JsonObject,
    columns: dict[str, np.ndarray],
    found: dict[str, str] | None = None,
) -> dict[str, tuple[str, list[int]]]:
    """Per arm with a faulty recorded jaw opening: the fault and the indices in
    `robot_json["joints"]` of its finger joints. From the priors' rule (`r4r.checks.gripper`,
    only when they ask) and the integrity scan's `found` faults (arm -> fault,
    `r4r.checks.integrity`); empty when neither has one."""

    from r4r.checks.gripper import GripperFaults, channels, episode_faults
    from r4r.data.lerobot import _root

    raw = _root(root).priors.gripper_faults
    if raw is None and not found:
        return {}
    own = {
        name.split(".")[2]: list((f.get("info") or {}).get("ee.state_names", []))
        for name, f in layout["features"].items()
        if name.startswith("observation.ee.") and name.endswith(".pose")
    }
    driven = channels(robot_json, own)
    kinds = {} if raw is None else episode_faults(GripperFaults.parse(raw), driven, columns)
    for arm, kind in (found or {}).items():
        if arm in driven:
            kinds.setdefault(arm, kind)
    return {arm: (kind, driven[arm]["joints"]) for arm, kind in kinds.items()}


def _quality(
    record: JsonObject,
    source: int,
    checks: JsonObject | None,
    verdicts: JsonObject | None,
    model: _Model,
    gripper_check: bool = False,
    gripper_view: dict[str, str] | None = None,
) -> JsonObject:
    """The episode's `r4r/*` quality columns (spec 'Per-episode columns'); `gripper_check`: the
    dataset's priors ask for the gripper channel check (`r4r/ee/<arm>/gripper_fault`);
    `gripper_view`: the wrist-view gripper check's verdict per arm (`r4r.checks.gripper_view`,
    `r4r/ee/<arm>/gripper_view`), None when the reconstruction has none."""

    px = next(
        (record[k] for k in ("median_px", "light_px", "check_after_px", "check_px") if k in record),
        None,
    )
    if (failed := check_limits_fail(record, verdicts)) is not None:
        record = record | {"invalid": record.get("invalid") or failed}
    out: JsonObject = {
        "r4r/source_episode_index": source,
        "r4r/route": (
            NOT_PRODUCED
            if record.get("route") == NOT_PRODUCED
            else "failed"
            if "error" in record
            else record.get("route")
        ),
        "r4r/error": record.get("error"),
        "r4r/valid": (
            False
            if record.get("route") in (NOT_PRODUCED, "failed")
            or "error" in record
            or record.get("invalid")
            else valid(checks)
        ),
        "r4r/sync_rho": None if checks is None else checks.get("sync_rho"),
        "r4r/frozen": None if checks is None else checks.get("frozen"),
        "r4r/fit_flagged": bool(record.get("flagged", False)),
        "r4r/arm_flag": record.get("arm_flag"),
        "r4r/median_px": None if px is None else float(px),
        "r4r/record": json.dumps(record | {"checks": checks, "qa": verdicts}),
    }
    sources = record.get("cameras") or {}
    for cam in model.cameras:
        verdict = (verdicts or {}).get(cam, {})
        camera_checks = ((checks or {}).get("cameras") or {}).get(cam, {})
        out |= {
            f"r4r/camera/{cam}/source": sources.get(cam, None if "error" in record else "ignored"),
            f"r4r/camera/{cam}/verdict": verdict.get("verdict"),
            f"r4r/camera/{cam}/reasons": verdict.get("reasons") or [],
            f"r4r/camera/{cam}/qa_px": _float(verdict.get("qa_px")),
            f"r4r/camera/{cam}/risk": _float(verdict.get("risk")),
            f"r4r/camera/{cam}/error_px": _float(
                verdict["check_px"]
                if verdict.get("check_px") is not None
                else camera_checks.get("error_px")
            ),
        }
    if gripper_check:
        faults = record.get("gripper_faults") or {}
        out |= {f"r4r/ee/{arm}/gripper_fault": faults.get(arm) for arm in model.effectors}
    if gripper_view is not None:
        out |= {f"r4r/ee/{arm}/gripper_view": gripper_view.get(arm) for arm in model.effectors}
        faults = record.get("gripper_faults") or {}
        out |= {
            f"r4r/ee/{arm}/aperture_reliable": aperture_reliable(
                gripper_view.get(arm), faults.get(arm)
            )
            for arm in model.effectors
        }
    return out | _integrity_columns(None if checks is None else checks.get("integrity"))


def _integrity_columns(found: JsonObject | None) -> JsonObject:
    """The `r4r/integrity/*` columns of an episode (spec 'Per-episode columns'): null when the
    integrity scan did not run."""

    from r4r.checks.integrity import CHECKS

    found = found or {}
    flags = found.get("checks") or {}
    reasons = list(found.get("reasons") or [])
    return {
        "r4r/integrity/severity": found.get("severity"),
        "r4r/integrity/reasons": reasons,
        "r4r/integrity/duplicate_of": duplicate_of(reasons),
    } | {f"r4r/integrity/{c}": flags.get(c) for c in CHECKS}


def duplicate_of(reasons: list[str]) -> int | None:
    """The episode a later copy duplicates (the integrity reason `duplicate_copy: copy of episode
    N`), None when the episode is not a copy."""

    for reason in reasons:
        found = re.fullmatch(r"duplicate_copy: copy of episode (\d+)", reason.strip())
        if found:
            return int(found.group(1))
    return None


def aperture_reliable(view: str | None, fault: str | None) -> bool | None:
    """Whether an episode's published opening follows the visible jaws: False with a channel
    fault or a wrist-view `mismatch`, True when the wrist view agrees (`ok`), None unknown."""

    if fault is not None or view == "mismatch":
        return False
    return True if view == "ok" else None


def _float(value: object) -> float | None:
    return None if value is None else float(value)  # type: ignore[arg-type]


def _stats(value: np.ndarray) -> dict[str, list]:
    """LeRobot's per-feature statistics over frames (axis 0), ignoring NaN (NaN → null)."""

    import warnings

    flat = value.reshape(len(value), -1)
    finite = np.isfinite(flat).all(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = {
            "min": np.nanmin(flat, 0),
            "max": np.nanmax(flat, 0),
            "mean": np.nanmean(flat, 0),
            "std": np.nanstd(flat, 0),
            **{f"q{round(q * 100):02d}": np.nanquantile(flat, q, 0) for q in QUANTILES},
        }
    shape = value.shape[1:]
    result: dict[str, list] = {
        k: _nulls(v.reshape(shape) if shape != (1,) else v) for k, v in out.items()
    }
    result["count"] = [int(finite.sum())]
    return result


def _nulls(value: np.ndarray) -> list:
    return (
        [None if not np.isfinite(v) else float(v) for v in value.reshape(-1)]
        if value.ndim <= 1
        else [_nulls(v) for v in value]
    )


def _set(table: pa.Table, name: str, values: pa.Array | pa.ChunkedArray) -> pa.Table:
    if name in table.column_names:
        return table.set_column(table.column_names.index(name), name, values)
    return table.append_column(name, values)


def _features(info: dict, layout: dict) -> dict[str, dict]:
    """The delivered features, the video features' info with r4r's camera facts, then r4r's."""

    from r4r.data.lerobot import camera_name

    features = {k: dict(v) for k, v in info["features"].items()}
    extras = {camera_name(k): v for k, v in layout["cameras"].items()}
    for key, feature in features.items():
        cam = camera_name(key)
        if feature.get("dtype") == "video" and cam in extras:
            prefix = f"observation.camera.{cam}"
            feature["info"] = {
                **feature.get("info", {}),
                **extras[cam],
                "camera.pose_key": f"{prefix}.pose",
                "camera.intrinsics_key": f"{prefix}.intrinsics",
                "camera.distortion_key": f"{prefix}.distortion",
            }
    ours = {n: dict(f) for n, f in layout["features"].items() if n not in INTERNAL}
    for name, feature in ours.items():
        info_ = dict(feature.get("info") or {})
        if "ee.description_body" in info_:
            info_["ee.link"] = info_.pop("ee.description_body")
            info_["ee.joints"] = info_.pop("ee.state_names", [])
            info_.pop("ee.state_indices", None)
        if name.startswith("observation.camera."):
            cam = name.split(".")[2]
            video = next((k for k in layout["cameras"] if camera_name(k) == cam), None)
            info_ |= {"frame": "episode", "camera": video}
        feature["info"] = info_
    return features | ours


def _provenance(root: Path, exported: int, failed: int, checked: tuple[float, float]) -> dict:
    from r4r.data.priors import episode_table_path, priors_path

    hashed = hashlib.sha256()
    for path in (priors_path(root), episode_table_path(root)):
        if path.exists():
            hashed.update(path.read_bytes())
    return {
        "format": FORMAT,
        "version": _version(),
        "commit": _commit(),
        "date": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "priors_sha256": hashed.hexdigest(),
        "source": f"{root.parent.parent.name}/{root.name}",
        "spec": "docs/output-spec.md",
        "episodes": {"exported": exported, "failed": failed},
        "replay_vs_reconstruction": {"m": checked[0], "rad": checked[1]},
    } | ({"limitations": found} if (found := limitations(priors_path(root))) else {})


LIMITS = "Known limitations"


def limitations(path: Path) -> list[str]:
    """The dataset's known limitations, published in `meta/info.json`'s `r4r` block: the priors'
    `limitations` list, else the first sentence after the `Known limitations (...): ` prefix of
    the priors' `notes` (the validation's wording); none when neither is there."""

    if not path.exists():
        return []
    data = json.loads(path.read_text())
    listed = [str(x) for x in data.get("limitations") or []]
    if listed:
        return listed
    notes = str(data.get("notes") or "")
    if not notes.startswith(LIMITS):
        return []
    body = notes.split("): ", 1)[1] if "): " in notes else notes[len(LIMITS) :].lstrip(": ")
    sentence = body.split(". ", 1)[0].strip()
    return [sentence if sentence.endswith(".") else sentence + "."] if sentence else []


def _write_info(
    target: Path, info: dict, features: dict, episodes: int, table: pa.Table, provenance: dict
) -> None:
    out = {k: v for k, v in info.items() if k != "features"}
    out |= {
        "total_episodes": episodes,
        "total_frames": int(sum(table["length"].to_pylist())),
        "splits": {"train": f"0:{episodes}"},
        "chunks_size": CHUNKS_SIZE,
        "features": features,
        "r4r": provenance,
    }
    (target / "meta" / "info.json").write_text(json.dumps(out, indent=2) + "\n")


def _write_stats(
    target: Path, root: Path, features: dict, sample: dict[str, list[np.ndarray]], layout: dict
) -> None:
    """`meta/stats.json`: the delivered entries, and r4r's features from the sampled rows."""

    main = root / "meta" / "stats.json"
    stats = json.loads(main.read_text()) if main.exists() else {}
    stats = {k: v for k, v in stats.items() if k in features}
    for name, parts in sample.items():
        if parts:
            stats[name] = _stats(np.concatenate(parts))
    (target / "meta" / "stats.json").write_text(json.dumps(stats) + "\n")


# The dataset card's replay section (also re-shipped to published cards by
# `jupiter/hf/reship_replay.py`)
REPLAY_HEADING = "## Forward kinematics (r4r)"
REPLAY_SECTION = f"""{REPLAY_HEADING}

Every kinematic value (cameras, end effectors, fingertips, gripper openings) replays exactly from
the joint states and the metadata with `meta/robot/replay.py`, one standalone file (numpy and
pyarrow, a `uv run` script); `meta/robot/schema.json` is the format's JSON Schema.

```bash
uv run meta/robot/replay.py check . --episodes 0     # max error per feature against the stored values
uv run meta/robot/replay.py dump . 0 --out ep0.npz   # every value, joint and URDF link of episode 0
uv run meta/robot/replay.py links .                  # the URDF tree
```

```python
import sys; sys.path.insert(0, "meta/robot")
from replay import Replay                     # numpy + pyarrow only
r = Replay(".")                               # or Replay("<org>/<repo>", "<path of this dataset>")
r.link_pose(0, "<link>")                      # any URDF link per frame, [T, 7] x y z qx qy qz qw
r.project(0, "<camera>", r.point(0, "<link>", [0, 0, 0.1]))   # a tracked point in pixels
```
"""

# The paragraph cards carried before the section (2026-11-19 to 11-24)
_OLD_REPLAY = re.compile(
    r"Replay every kinematic value from the state and the metadata \(numpy only\):\n\n"
    r"```bash\npython meta/robot/replay\.py \. --episodes 0\n```\n*"
)


def upsert_replay_section(card: str) -> str:
    """`card` with its "Forward kinematics (r4r)" section current: replaced up to the next
    heading of the same or a higher level, else put where the old replay paragraph was, else
    appended."""

    section = REPLAY_SECTION.rstrip("\n") + "\n\n"
    pattern = re.compile(
        rf"^{re.escape(REPLAY_HEADING)}[ \t]*\n.*?(?=^#{{1,2}} |\Z)", re.MULTILINE | re.DOTALL
    )
    if pattern.search(card):
        card = _OLD_REPLAY.sub("", card)
        return pattern.sub(lambda _: section, card, count=1).rstrip("\n") + "\n"
    if _OLD_REPLAY.search(card):
        return _OLD_REPLAY.sub(lambda _: section, card, count=1).rstrip("\n") + "\n"
    return card.rstrip("\n") + "\n\n" + section.rstrip("\n") + "\n"


def _write_card(target: Path, provenance: dict, robot_json: JsonObject) -> None:
    """`README.md`: LeRobot's dataset-card front matter (the data files, the LeRobot tag) and
    what r4r added."""

    cameras = ", ".join(f"`{c}`" for c in robot_json["cameras"])
    effectors = ", ".join(f"`{a}`" for a in robot_json["effectors"])
    text = (
        f"""---
task_categories:
- robotics
tags:
- LeRobot
- r4r
configs:
- config_name: default
  data_files: data/*/*.parquet
---

# {provenance["source"]} with r4r outputs

LeRobot v3 dataset `{provenance["source"]}` with r4r's per-frame camera poses, intrinsics and
distortion ({cameras}), end effectors ({effectors}) and base poses in the episode frame, per-episode
quality and QA verdicts (`meta/episodes`, `r4r/*`), and the corrected robot description with its
exact forward kinematics (`meta/robot.json`, `meta/robot/*.urdf`). Format `{provenance["format"]}`
(r4r commit `{provenance["commit"]}`, {provenance["date"]}): units metres and radians, poses
`x y z qx qy qz qw`, OpenCV camera axes.

"""
        + REPLAY_SECTION
    )
    (target / "README.md").write_text(text)


def _link_videos(root: Path, info: dict, episodes: pa.Table, target: Path) -> None:
    """Link the delivered video files the exported episodes use."""

    names = episodes.column_names
    keys = sorted(
        {n.split("/")[1] for n in names if n.startswith("videos/") and n.endswith("/chunk_index")}
    )
    for key in keys:
        pairs = zip(
            episodes[f"videos/{key}/chunk_index"].to_pylist(),
            episodes[f"videos/{key}/file_index"].to_pylist(),
            strict=True,
        )
        for chunk, file in sorted(set(pairs)):
            relative = info["video_path"].format(video_key=key, chunk_index=chunk, file_index=file)
            source = (root / relative).resolve()
            if source.exists():
                (target / relative).parent.mkdir(parents=True, exist_ok=True)
                (target / relative).symlink_to(source)


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("r4r")
    except PackageNotFoundError:
        return "unknown"


def _commit() -> str | None:
    """The r4r checkout's commit (with `+dirty` when it has changes), if known."""

    here = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=here,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ("+dirty" if dirty else "")
