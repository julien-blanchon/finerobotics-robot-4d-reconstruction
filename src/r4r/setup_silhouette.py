"""Setup stage `silhouette` of `r4r produce`: a static camera per setup from the robot's
silhouette (`r4r silhouette` with SAM 3 masks), for the setups that have none yet, gated.

A setup is a run of the episodes table's `station.<camera>` (else `station`) key: a video file
on Kai0 (8 episodes), a thumbnail run on openneodata. Per setup never tried (no block for the
camera in `stations`, or a block without a pose and without a `fitted` record):

1. frames are chosen (`silhouette.segment_frames`, never the first or last frame) on `samples +
   held` episodes, and on as many more disjoint ones when `agree_px` asks for a second sample;
2. SAM 3 masks them on a GPU (`r4r segment`, through `r4r produce --gpu-run`);
3. `r4r silhouette` fits the camera on `samples` episodes and scores it on `held` others;
4. the gate (`Gate`): held-out IoU and precision, optionally two arms seen (or one spread over
   the image), the per-episode scatter (pixels when `pass_scatter_px`, else cm), and with
   `agree_px` a second fit on disjoint episodes that passes too and draws the dataset's
   `workspace` box (where its grippers work, in the base frame) within `agree_px` of the first;
5. a passing setup is written held (`stations.<setup>.cameras.<camera>`: ranges 2 cm / 2°,
   `scope: dataset`, the fitted bodies); a failing one is written as tried only (a `fitted`
   record with the reason and the rejected pose, no pose of its own), so its camera stays as
   uncalibrated as before (NaN under `--uncalibrated nan`) and later runs do not try it again.

A setup whose videos are not on disk is skipped and not recorded (it is tried once they are).
`r4r produce --masks DIR` keeps the masks in `DIR/<camera>` and reuses those there (a GPU run
with `--masks-only` masks, a CPU run fits); `--masks-only` stops after masking.
Every attempt is also appended to `<out>/setup-silhouette-<camera>.jsonl`. `scope: selection`
fits the setups of the whole selection once, under a lock (setups that span shards);
`scope: shard` fits those of this worker's episodes (a setup inside one shard, e.g. a file)
and takes the lock only to write.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Iterator

    import numpy as np

    from r4r.produce import SetupContext

type Box = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


@dataclass(frozen=True, slots=True)
class Gate:
    """When a setup's fit is kept (module doc, step 4)."""

    pass_iou: float = 0.5
    pass_precision: float = 0.7
    # Two arms seen, or one spread over `pass_spread` of the image diagonal
    arms: bool = True
    pass_spread: float = 0.25
    # Per-episode scatter: pixels when > 0, else cm
    pass_scatter_px: float = 0.0
    pass_scatter_cm: float = 3.0
    # A second fit on disjoint episodes must pass and draw `workspace` within this (0: none)
    agree_px: float = 0.0
    # Where the grippers work, per dataset: (x, y, z) ranges in the base frame (m), the points
    # `agree_px` compares (`workspace_gap`); required with `agree_px`
    workspace: Box | None = None

    def __post_init__(self) -> None:
        if self.agree_px > 0 and self.workspace is None:
            raise ValueError("gate: agree_px needs the dataset's workspace box")

    def reasons(self, fitted: dict[str, object]) -> list[str]:
        """Why a fit fails the gate (empty: it passes)."""

        f = {k: float(v) for k, v in fitted.items() if isinstance(v, int | float)}
        out = []
        if f["iou"] < self.pass_iou:
            out.append(f"IoU {f['iou']:.2f} < {self.pass_iou}")
        if f["precision"] < self.pass_precision:
            out.append(f"precision {f['precision']:.2f} < {self.pass_precision}")
        if self.arms and f["arms"] < 2 and f["spread"] < self.pass_spread:
            out.append(f"one arm over {f['spread']:.2f} < {self.pass_spread} of the diagonal")
        if self.pass_scatter_px > 0:
            if f["scatter_px"] > self.pass_scatter_px:
                out.append(f"scatter {f['scatter_px']:.1f} px > {self.pass_scatter_px}")
        elif f["scatter_cm"] > self.pass_scatter_cm:
            out.append(f"scatter {f['scatter_cm']:.1f} cm > {self.pass_scatter_cm}")
        return out


@dataclass(frozen=True, slots=True)
class Options:
    """The stage's options in `priors/production.json` (`{"stage": "silhouette", ...}`)."""

    camera: str
    scope: Literal["selection", "shard"] = "selection"
    min_episodes: int = 10
    samples: int = 4
    held: int = 2
    seeds: int = 3
    mirror: bool = False
    free_body: str = ""
    # Bodies (regex on names) that only explain mask pixels (`r4r silhouette --exclude`): parts the
    # camera sees but SAM 3's "robot arm" mask leaves out (a humanoid's torso and legs)
    exclude: str = ""
    # The focal held for the fits when the priors give none (see `r4r silhouette --focal`)
    focal: float = 0.0
    # Seedless starts all around the robot (`r4r silhouette --grid`; 0: the priors' and
    # neighbour setups' cameras): a camera re-placed freely with no calibrated setup (HABIT exo_view)
    grid: int = 0
    # Frames masked per episode (`SilhouetteConfig.kept`; the fit uses every masked frame)
    kept: int = 3
    gate: Gate = Gate()
    # Setups fitted per run at most (0: all)
    limit: int = 0
    # Write a gate-flagged setup's fitted pose anyway (held, `fitted.flagged` kept, the reason
    # in `fitted.accepted`): for datasets where fresh clicks showed the rejected poses beat the
    # fallback (lane02, 2026-11-19); a setup with no fit at all stays tried only
    write_rejected: bool = False
    note: str = ""

    @classmethod
    def parse(cls, raw: dict[str, object]) -> Options:
        raw = dict(raw)
        gate = dict(raw.pop("gate", {}))  # type: ignore[call-overload]
        if gate.get("workspace") is not None:
            gate["workspace"] = tuple(tuple(map(float, r)) for r in gate["workspace"])
        gate = Gate(**gate)  # type: ignore[arg-type]
        return cls(gate=gate, **raw)  # type: ignore[arg-type]


def at_video_resolution(o: Options, root: Path) -> Options:
    """The options' pixel values (`focal`, the gate's `pass_scatter_px` and `agree_px`), given
    at the priors' `resolution` of the camera, at the root's video resolution (a 512 px copy of
    a 640 px dataset: 0.8 times)."""

    from r4r.data.priors import pixel_scales

    scale = pixel_scales(root).get(o.camera, (1.0, 1.0))[0]
    if scale == 1.0:
        return o
    gate = dataclasses.replace(
        o.gate, pass_scatter_px=o.gate.pass_scatter_px * scale, agree_px=o.gate.agree_px * scale
    )
    return dataclasses.replace(o, focal=o.focal * scale, gate=gate)


def produce_stage(context: SetupContext, options: dict[str, object]) -> None:
    """`r4r produce`'s entry (`SETUP_STAGES["silhouette"]`)."""

    o = at_video_resolution(Options.parse(options), context.root)
    lock = context.target / f".setup-silhouette-{o.camera}.lock"
    if o.scope == "selection":
        with _locked(lock):
            run(context, o, set(context.selection), lock=None)
    else:
        run(context, o, set(context.episodes), lock=lock)


def setup_runs(root: Path, camera: str) -> tuple[dict[str, list[int]], str]:
    """Setup → its episodes (sorted), from the episodes table's camera key or `station`."""

    import pyarrow.parquet as pq

    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    column = f"station.{camera}"
    if column not in pq.read_schema(path).names:
        column = "station"
    table = pq.read_table(path, columns=["episode", column])
    runs: dict[str, set[int]] = {}
    for e, name in zip(table["episode"].to_pylist(), table[column].to_pylist(), strict=True):
        if name is not None:
            runs.setdefault(str(name), set()).add(int(e))
    return {n: sorted(v) for n, v in runs.items()}, column


def tried(block: dict[str, object], camera: str) -> bool:
    """Whether a station block already has `camera`: placed, or a recorded attempt."""

    values = block.get("cameras", {}).get(camera, {})  # type: ignore[union-attr]
    return bool(values) and (values.get("position") is not None or "fitted" in values)


def todo(context: SetupContext, o: Options, episodes: set[int]) -> list[str]:
    """The setups of `episodes` with no block or attempt for the camera and enough episodes."""

    from r4r.data.priors import priors_path

    runs, _ = setup_runs(context.root, o.camera)
    stations = json.loads(priors_path(context.root).read_text()).get("stations", {})
    names = [
        n
        for n, eps in runs.items()
        if len(eps) >= o.min_episodes
        and not episodes.isdisjoint(eps)
        and not tried(stations.get(n, {}), o.camera)
    ]
    return sorted(names, key=lambda n: runs[n][0])[: o.limit or None]


def run(context: SetupContext, o: Options, episodes: set[int], lock: Path | None) -> None:
    """Select, mask, fit, gate and write the setups of `episodes` not tried yet."""

    from r4r.cli import Silhouette, _setup_sample
    from r4r.rago import silhouette

    names = todo(context, o, episodes)
    print(f"setup silhouette {o.camera}: {len(names)} setups to fit")
    if not names:
        return
    root, camera = context.root, o.camera
    runs, _ = setup_runs(root, camera)
    # Kept after a failure: a rerun reuses its masks (`r4r segment` skips written setups);
    # `--masks`: a folder kept and shared between runs (masks from a GPU run)
    work = context.target / f".setup-silhouette-{camera}-{names[0]}"
    masks = work / "masks" if context.masks is None else context.masks / camera
    masks.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    config = silhouette.SilhouetteConfig(free_body=o.free_body, kept=o.kept)
    chosen: dict[str, dict[str, list[int]]] = {}
    for name in names:
        numbers = _setup_sample(runs[name], o.samples + o.held, False)
        if o.gate.agree_px > 0:
            numbers += _setup_sample(runs[name], o.samples + o.held, True)
        try:
            chosen[name] = {
                str(e): frames
                for e in numbers
                if (frames := silhouette.segment_frames(root, e, config))
            }
        except (FileNotFoundError, OSError, RuntimeError) as error:
            print(f"{name}: skipped, not on disk ({type(error).__name__}: {error})")
    names = [n for n in names if chosen.get(n)]
    if not names:
        shutil.rmtree(work, ignore_errors=True)
        return
    selection = work / "selection.json"
    selection.write_text(json.dumps(chosen))
    began = time.perf_counter()
    sam3 = os.environ.get("R4R_SAM3_PYTHON", "")
    context.gpu(
        ["segment", context.dataset, camera, str(selection), str(masks)]
        + (["--python", sam3] if sam3 else [])
    )
    gpu_s = time.perf_counter() - began
    if context.masks_only:
        print(f"setup silhouette {camera}: {len(names)} setups masked in {gpu_s:.0f} s")
        shutil.rmtree(work, ignore_errors=True)
        return
    base = Silhouette(
        context.dataset, camera, stations=tuple(names), samples=o.samples, held=o.held,
        seeds=o.seeds, mirror=o.mirror, free_body=o.free_body, focal=o.focal, grid=o.grid,
        exclude=o.exclude,
        scatter_px=o.gate.pass_scatter_px, masks=masks, retry=True,
    )  # fmt: skip
    first = work / "first.jsonl"
    began = time.process_time()
    dataclasses.replace(base, report=first).run()
    rows = _rows(first)
    passing = [n for n in names if n in rows and not o.gate.reasons(_fitted(rows[n], camera))]
    seconds = {}
    if o.gate.agree_px > 0 and passing:
        second = work / "second.jsonl"
        again = dataclasses.replace(
            base, stations=tuple(passing), report=second, second_sample=True
        )
        again.run()
        seconds = _rows(second)
    cpu_s = time.process_time() - began
    with _locked(lock) if lock is not None else contextlib.nullcontext():
        for name in names:
            record = _decide(name, rows.get(name), seconds.get(name), camera, o)
            _write(root, name, camera, record)
            record |= {"setup": name, "cpu_s": round(cpu_s / len(names), 1)}
            record |= {"gpu_wall_s": round(gpu_s / len(names), 1)}
            with (context.target / f"setup-silhouette-{camera}.jsonl").open("a") as log:
                log.write(json.dumps(record) + "\n")
    shutil.rmtree(work, ignore_errors=True)


def _decide(
    name: str,
    row: dict[str, object] | None,
    second: dict[str, object] | None,
    camera: str,
    o: Options,
) -> dict[str, object]:
    """A setup's block (`camera`, `bodies`) and verdict from its first and second fits."""

    gate_text = _gate_text(o)
    if row is None:
        return {"camera": {"fitted": {"from": "r4r produce silhouette", "flagged": True,
                                      "reason": "no usable episode", "gate": gate_text}},
                "accepted": False}  # fmt: skip
    values = dict(row["cameras"][camera])  # type: ignore[index]
    fitted = dict(values.pop("fitted"))
    reasons = o.gate.reasons(fitted)
    if not reasons and o.gate.agree_px > 0:
        if second is None:
            reasons.append("second sample: no fit")
        else:
            other = second["cameras"][camera]  # type: ignore[index]
            gap = workspace_gap(values, other, o.gate.workspace)  # type: ignore[arg-type]
            fitted["second_gap_px"] = None if gap != gap else round(gap, 2)
            fitted["second"] = {
                k: other[k] for k in ("position", "orientation", "focal") if k in other
            }
            reasons += [f"second sample: {r}" for r in o.gate.reasons(other["fitted"])]
            if not gap <= o.gate.agree_px:  # NaN: no workspace point in front of both
                reasons.append(f"second sample {gap:.1f} px apart > {o.gate.agree_px}")
    fitted |= {"from": "r4r produce silhouette", "cli_flagged": fitted.get("flagged"),
               "flagged": bool(reasons), "gate": gate_text}  # fmt: skip
    if reasons:
        fitted["reason"] = "; ".join(reasons)
        fitted["rejected"] = {
            k: values[k] for k in ("position", "orientation", "focal") if k in values
        }
        if not (o.write_rejected and values.get("position") is not None):
            return {"camera": {"fitted": fitted}, "accepted": False}
        fitted["accepted"] = f"gate-flagged ({fitted['reason']}); rejected pose written (write_rejected)"
        values |= {"position_range": 0.02, "orientation_range_deg": 2.0, "scope": "dataset"}
        values["fitted"] = fitted
        return {"camera": values, "bodies": row.get("bodies") or {}, "accepted": True}
    values |= {"position_range": 0.02, "orientation_range_deg": 2.0, "scope": "dataset"}
    values["fitted"] = fitted
    return {"camera": values, "bodies": row.get("bodies") or {}, "accepted": True}


def _write(root: Path, name: str, camera: str, record: dict[str, object]) -> None:
    from r4r.data.priors import write_body, write_camera

    write_camera(root, camera, record["camera"], name)  # type: ignore[arg-type]
    for body, values in (record.get("bodies") or {}).items():  # type: ignore[union-attr]
        write_body(root, body, values, name)
    verdict = "written" if record["accepted"] else "tried, " + record["camera"]["fitted"]["reason"]  # type: ignore[index]
    print(f"{name}: {camera} {verdict}")


def workspace_gap(a: dict[str, object], b: dict[str, object], box: Box) -> float:
    """Median pixel distance between two cameras' images of a grid over the `box` (5 × 7 × 4
    points), over the points at least 5 cm in front of both (NaN when none is)."""

    import numpy as np

    axes = [np.linspace(lo, hi, n) for (lo, hi), n in zip(box, (5, 7, 4), strict=True)]
    grid = np.stack(np.meshgrid(*axes), -1).reshape(-1, 3)
    (ua, za), (ub, zb) = _pixels(a, grid), _pixels(b, grid)
    seen = (za > 0.05) & (zb > 0.05)
    if not seen.any():
        return float("nan")
    return float(np.median(np.linalg.norm(ua[seen] - ub[seen], axis=1)))


def _pixels(camera: dict[str, object], points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centred pixels of `points` and their depths."""

    import numpy as np

    w, x, y, z = np.asarray(camera["orientation"], float) / np.linalg.norm(camera["orientation"])  # type: ignore[arg-type]
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip
    local = (points - np.asarray(camera["position"], float)) @ rotation
    depth = local[:, 2]
    return float(camera["focal"]) * local[:, :2] / depth[:, None], depth  # type: ignore[arg-type]


def _gate_text(o: Options) -> str:
    g = o.gate
    parts = [f"IoU >= {g.pass_iou}", f"precision >= {g.pass_precision}"]
    if g.arms:
        parts.append(f"two arms or spread >= {g.pass_spread}")
    parts.append(
        f"scatter <= {g.pass_scatter_px} px"
        if g.pass_scatter_px > 0
        else f"scatter <= {g.pass_scatter_cm} cm"
    )
    if g.agree_px > 0:
        parts.append(f"second sample passing and within {g.agree_px} px over {g.workspace}")
    return ", ".join(parts) + (f" ({o.note})" if o.note else "")


def _rows(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    return {
        (r := json.loads(line))["setup"]: r
        for line in path.read_text().splitlines()
        if line.strip()
    }


def _fitted(row: dict[str, object], camera: str) -> dict[str, object]:
    return row["cameras"][camera]["fitted"]  # type: ignore[index]


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
