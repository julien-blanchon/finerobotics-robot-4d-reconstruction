"""One episode as it comes out of production (`r4r show`): the episode solved by its route
(`r4r reconstruct`), the robot drawn over every camera in a short, small video.

Also: which episodes of a dataset were used to calibrate or validate it (rigs, fits, picks,
station fits, clicks), so a random episode can be drawn among the others: an episode that got
no tuning shows what the cheap per-episode path gives.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from r4r.viz.overlay import draw, leaves, surfaces

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import mujoco

# Records of tuned episodes beyond the priors: click sets, GPU job commands, onboarding scripts
USED_SOURCES = (
    Path("/e/scratch/reformo/blanchon1/r4r-cache/verify"),
    Path("/e/scratch/reformo/blanchon1/r4r-cache/gpu-slots/jobs"),
    Path("/e/scratch/reformo/blanchon1/r4r-cache/onboarding"),
)
_FLAGS = re.compile(r"--(?:episodes|references|exclude|ep|eps)[ =]+([\d ,]+)")
_LISTS = re.compile(r"episodes?\w*\s*[=:]\s*[\[\(]([\d,\s]+)[\]\)]", re.IGNORECASE)
_PROSE = re.compile(r"\bepisodes?\s+((?:\d+(?:\s*(?:,|and|/)\s*|\s+))*\d+)", re.IGNORECASE)
_TEXT = {".sh", ".py", ".txt", ".md"}  # not logs: they print results, not commands


def _numbers(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"\d+", text)}


def _from_json(value: object, names: tuple[str, ...]) -> set[int]:
    """Episode numbers in a JSON value: every `episode` / `episodes` field (a click set's
    targets, a station's `fitted.episode`), and numbers named in `notes` prose."""

    found: set[int] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("episode", "episodes", "references") and isinstance(item, int | list):
                items = item if isinstance(item, list) else [item]
                found |= {int(i) for i in items if isinstance(i, int)}
            elif key == "notes" and isinstance(item, str):
                found |= _from_text(item, names, prose=True)
            else:
                found |= _from_json(item, names)
    elif isinstance(value, list):
        for item in value:
            found |= _from_json(item, names)
    return found


def _from_text(text: str, names: tuple[str, ...], prose: bool = False) -> set[int]:
    """Episode numbers on the lines (backslash continuations joined) that name the dataset:
    `--episodes` / `--references` / `--exclude` flags, `episodes = [...]` lists and, with
    `prose`, "episodes 12, 40 and 7"."""

    found: set[int] = set()
    for line in text.replace("\\\n", " ").splitlines():
        if names and not any(n in line for n in names):
            continue
        for match in _FLAGS.finditer(line):
            found |= _numbers(match.group(1))
        for match in _LISTS.finditer(line):
            found |= _numbers(match.group(1))
        if prose:
            for match in _PROSE.finditer(line):
                found |= _numbers(match.group(1))
    return found


def used_episodes(
    dataset: str,
    priors: Sequence[Path],
    sources: Sequence[Path] = USED_SOURCES,
) -> set[int]:
    """Episodes of `dataset` (`family/datasets/name`) that a calibration or validation used, as
    far as records say: the priors files `priors` (episode fields, notes), click sets
    (`<family>__<name>*.json`, `dataset` field), and lines naming the dataset in scripts, job
    commands and logs under `sources` (`--episodes`, `--references`, `--exclude`, episode
    lists). Generous on purpose: a wrongly excluded episode costs nothing."""

    family, _, name = dataset.strip("/").partition("/datasets/")
    names = (f"{family}/datasets/{name}", f"{family}__{name}", name)
    used: set[int] = set()
    for path in priors:  # the dataset's own: every field and note counts
        if path.exists():
            used |= _from_json(json.loads(path.read_text()), ())
    for path in _files(sources):
        # A file named after the dataset (a click set or script, an episode list): every line
        own = names[1] in path.name or name in path.name
        if path.suffix == ".json":
            if not path.name.startswith(names[1]):
                continue
            try:
                used |= _from_json(json.loads(path.read_text()), names)
            except (json.JSONDecodeError, UnicodeDecodeError, OSError):
                continue
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        if not own and not any(n in text for n in names):
            continue
        if path.suffix == ".txt" and own and "episode" in path.name:
            used |= _numbers(text)
            continue
        used |= _from_text(text, () if own else names, prose=path.suffix == ".md")
    return used


def _files(sources: Sequence[Path]) -> Iterator[Path]:
    """The JSON and text files (`_TEXT`, job `cmd.sh`) under `sources`, without stat calls
    (GPFS)."""

    import os  # walk: no stat per file

    for source in sources:
        if source.is_file():
            yield source
            continue
        for folder, _, names in os.walk(source):
            for name in names:
                suffix = Path(name).suffix
                if suffix == ".json" or suffix in _TEXT:
                    yield Path(folder) / name


def missing_data(root: Path) -> set[int]:
    """Episodes whose data or video files are not in the delivery (a partial download): a
    random draw skips them. Reads `meta/episodes` (each file's chunk and index) and
    `meta/info.json` (the path templates)."""

    import pyarrow.parquet as pq

    info = json.loads((root / "meta" / "info.json").read_text())
    videos = [k for k, f in info.get("features", {}).items() if f.get("dtype") == "video"]
    # (meta columns prefix, path template, extra template fields)
    files = [("data", info["data_path"], {})]
    files += [(f"videos/{k}", info.get("video_path", ""), {"video_key": k}) for k in videos]
    missing: set[int] = set()
    present: dict[str, bool] = {}
    for path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        names = set(pq.read_schema(path).names)
        columns = ["episode_index"] + [
            f"{prefix}/{c}" for prefix, _, _ in files for c in ("chunk_index", "file_index")
        ]
        table = pq.read_table(path, columns=[c for c in columns if c in names])
        values = {c: table.column(c).to_pylist() for c in table.column_names}
        for i, episode in enumerate(values["episode_index"]):
            for prefix, template, extra in files:
                chunk = values.get(f"{prefix}/chunk_index")
                index = values.get(f"{prefix}/file_index")
                if not template or chunk is None or index is None:
                    continue
                name = template.format(chunk_index=int(chunk[i]), file_index=int(index[i]), **extra)
                if name not in present:
                    present[name] = (root / name).exists()
                if not present[name]:
                    missing.add(int(episode))
                    break
    return missing


def pick_order(count: int, seed: int, used: set[int]) -> list[int]:
    """Every episode not in `used`, in a random order fixed by `seed` (the first is the pick;
    the next ones replace it when it cannot be shown)."""

    order = np.random.default_rng(seed).permutation(count).tolist()
    return [e for e in order if e not in used]


def schedule(steps: int, fps: float, seconds: float, max_fps: float = 30.0) -> tuple[int, float]:
    """Every n-th frame and the playback rate so `steps` frames at `fps` play in at most
    `seconds`: the whole episode, sped up when it is longer."""

    every = max(1, math.ceil(steps / (seconds * min(fps, max_fps))))
    shown = math.ceil(steps / every)
    rate = min(fps, max_fps)
    if shown / rate > seconds:  # fewer frames than the rate allows: slow the rate down
        rate = shown / seconds
    return every, rate


def grid_frames(
    names: Sequence[str],
    videos: dict[str, np.ndarray],
    world_from_body: np.ndarray,
    world_from_camera: np.ndarray,
    intrinsics: np.ndarray,
    lens: Sequence[tuple[np.ndarray, bool] | None],
    model: mujoco.MjModel,
    times: Sequence[int],
    width: int,
    label: str,
    note: dict[str, str],
) -> Iterator[np.ndarray]:
    """One frame per timestep in `times`: each camera's video frame with the robot drawn
    (poses in the world frame, `world_from_body [T, B]`, `world_from_camera [C, T]`) in a grid
    of at most two columns `width` pixels wide; a camera with a NaN pose is shown undrawn with
    its `note`. The video frame of timestep `t` is `videos[name][i]` for the i-th `t`."""

    geoms, frames = surfaces(model), leaves(model)
    columns = 1 if len(names) == 1 else 2
    tile = width // columns // 2 * 2
    sizes = []
    for name in names:
        height, wide = videos[name].shape[1:3]
        sizes.append(max(2, round(height * tile / wide) // 2 * 2))
    rows = [sizes[i : i + columns] for i in range(0, len(sizes), columns)]
    heights = [max(r) for r in rows]
    header = 30
    for i, t in enumerate(times):
        canvas = np.zeros((header + sum(heights), columns * tile, 3), dtype=np.uint8)
        for c, name in enumerate(names):
            image = np.ascontiguousarray(videos[name][i])
            camera = world_from_camera[c, t]
            drawn = np.isfinite(camera).all()
            if drawn:
                image = draw(
                    image, world_from_body[t], camera, intrinsics[c], geoms, frames, lens[c]
                )
            small = cv2.resize(image, (tile, sizes[c]), interpolation=cv2.INTER_AREA)
            text = name if drawn else f"{name}: {note.get(name, 'not drawn')}"
            cv2.putText(small, text, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 3)
            cv2.putText(small, text, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            row, column = divmod(c, columns)
            top = header + sum(heights[:row])
            canvas[top : top + sizes[c], column * tile : (column + 1) * tile] = small
        first, _, second = label.partition("\n")
        cv2.putText(canvas, first, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
        cv2.putText(
            canvas, f"{second}  t {t}", (4, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1
        )
        yield canvas
