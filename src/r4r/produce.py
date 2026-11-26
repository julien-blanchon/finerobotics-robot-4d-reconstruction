"""`r4r produce`: a dataset's whole production route in one resumable, shardable command.

The route comes from the dataset's priors (cameras, stations, groups, per-episode tables: how
every episode gets its cameras) and from `priors/production.json` (which per-episode steps run
after the reconstruction). Nothing is chosen by hand at run time and nothing asks for input:

0. **setup** (config): stages that fill what the route reads before any episode is
   reconstructed, for the episodes, files or setups that have none yet (`SETUP_STAGES`: a
   per-episode arm offset, a per-file or per-setup static camera). Each stage is gated and
   writes into the dataset's priors (episodes table, `stations`) under a lock in the output
   directory; what fails its gate is recorded as tried and stays NaN or unapplied, so a later
   run does not try it again. A stage whose unit spans shards (a setup) runs once, under the
   lock, for the whole selection. `legged_odometry` only records each walking episode's
   odometry outcome (the reconstruction computes the same odometry itself). `lens_group`
   classifies each camera's lens build from a few frames (`r4r.setup_lens`); `hand_rotation`
   a static camera's rotation per episode from the hands holding tracked devices
   (`r4r.setup_hands`).
1. **reconstruct** (`r4r reconstruct --uncalibrated nan`): every episode by its route (fast,
   light); a camera its setup leaves uncalibrated is written NaN, an episode whose robot is not
   calibrated is recorded as failed with the reason.
2. **nan_cameras** (config): cameras whose per-episode route is not validated are written NaN
   in every episode (they are still solved: the shard is rewritten after the reconstruction).
   **crosshand** (config, CPU): a bimanual handheld record's second hand placed relative to the
   first per episode and over time from the wrist images (`r4r.crosshand`), the shard rewritten.
   **headtags** (config, CPU): a worn head camera posed per frame from the handheld devices'
   marker cubes in its view (`r4r.headtags`), the shard rewritten.
3. **correct** (config, GPU): `r4r correct` per listed camera (a per-episode rotation from the
   robot parts in its images, applied only within its gate). The part classifier is trained
   once (`train` episodes spread over the shards present) or copied from `classifier`, under a
   lock, so sharded workers share it.
4. **check** (real datasets, unless the config says otherwise): `r4r check` per shard, the sync
   flag and per scene camera an error estimate (`sync_windows`: the windowed second stage on
   flagged episodes).
5. **frozen** (real datasets, unless the config says otherwise): the frozen-state row `r4r check`
   adds (`r4r.checks.frozen.check_row`), per shard: an arm state that never moves while the
   video does.
6. **qa** (real datasets, unless the config says otherwise; GPU): per shard, the robot drawn
   from the reconstruction against SAM 3 robot masks of a few frames per camera
   (`r4r.checks.masks`): `qa-<k>.parquet` rows, and per episode `qa_px` (its worst scene
   camera's mask → drawn distance, px at 512) and `qa_flagged` in `flags.parquet`
   (`docs/verification.md`, 'Automatic per-episode error detector'). The masks run in the SAM 3
   environment (`$R4R_SAM3_PYTHON`), through `--gpu-run` or on `--device`. At finalize, every
   camera of every episode gets a verdict, `ok` / `flagged` (with its reasons) / `unchecked` / `nan`
   (`r4r.checks.masks.camera_verdicts`): `verdicts.parquet` and `flags.parquet` `qa_cameras`,
   which `r4r merge` copies into `meta/r4r.json` (`qa`).

Every fit, gate and check leaves out the episode's first and last frame (light bursts,
silhouette frames, frozen moments, sync windows, check moments, part frames).

Output under `<out>/<family>/<dataset>/`: the shards (`shard-<k>.parquet`, docs/output-spec.md),
`checks-<k>.parquet`, `frozen-<k>.parquet` and `qa-<k>.parquet` per shard,
`produce-<i>-of-<n>.json` per worker (steps, CPU and GPU seconds), and after `--finalize`
(automatic when one process covers every shard): `checks.parquet` (sync, camera and frozen
rows, as `r4r check` writes them: `r4r merge` marks sync-flagged and frozen episodes not
valid), `flags.parquet` (one row per episode: route, uncalibrated cameras, failure, sync flag,
frozen, corrections applied, per-camera verdicts), `verdicts.parquet` and
`production.json` (measured cost per episode and the whole dataset's projection).

Resumable: a written shard is skipped, an episode already corrected is skipped, a shard's
check or frozen file is skipped once written. Shardable: `--shard i/n` takes the shards
`k mod n = i` (one per node or process); `--workers N` starts N processes, each with its own part
of this shard, at `--threads` CPU threads each. GPU steps go through `--gpu-run` (a command that
runs a shell string on a free GPU, e.g. the cluster's gpu-slots wrapper) or run in this process
on `--device`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import json
import os
import re
import resource
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import tyro

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from r4r.checks.masks import QaConfig
    from r4r.checks.scene import Scene
    from r4r.crosshand import CrossConfig
    from r4r.headtags import HeadConfig

CONFIG_NAME = "production.json"
STEPS = (
    "setup", "reconstruct", "nan_cameras", "crosshand", "headtags", "correct", "check", "frozen",
    "qa",
)  # fmt: skip
# Setup stages (`setup` in the config): name -> `module:function`, called as
# `function(context, options)` (`SetupContext`), imported only when a dataset uses it
SETUP_STAGES = {
    "arm_offsets": "r4r.arm_offsets:produce_stage",
    "run_arm_offsets": "r4r.run_arm_offsets:produce_stage",
    "silhouette": "r4r.setup_silhouette:produce_stage",
    "lag": "r4r.setup_lag:produce_stage",
    "legged_odometry": "r4r.odometry.setup:produce_stage",
    "lens_group": "r4r.setup_lens:produce_stage",
    "hand_rotation": "r4r.setup_hands:produce_stage",
    "episode_silhouette": "r4r.setup_episode_silhouette:produce_stage",
    "scene_register": "r4r.setup_scene_register:produce_stage",
    "episode_mount": "r4r.setup_mount:produce_stage",
}


@dataclass(frozen=True, slots=True)
class Correction:
    """One `r4r correct` pass: its camera, training episodes, gate and a cached classifier."""

    camera: str
    train: int = 30
    max_rotation: float = 6.0
    # A `parts-<camera>.pt` (path under priors/) copied instead of training: one classifier for
    # every job of a run, not one per job trained on its own shards
    classifier: str | None = None
    # Cameras rigid on the same link moved with the correction (`r4r correct --carry`), in the
    # episodes whose rotation is at least `carry_min` degrees
    carry: tuple[str, ...] = ()
    carry_min: float = 0.0


@dataclass(frozen=True, slots=True)
class Qa:
    """The QA step's options (`qa` in the config: true, false, or these fields)."""

    prompt: str = "robot arm"
    frames: int = 6
    flag_px: float | None = None  # default: `r4r.checks.masks.QaConfig.flag_px`
    check_px: float | None = None  # default: `QaConfig.check_px` (the CPU rule)
    masks: str = "nocam"  # SAM 3 on `none`, `nocam` (cameras without a CPU estimate) or `all`
    tips: int | None = None  # end-effector check frames per camera (default `QaConfig.tips`)
    tip_px: float | None = None  # default: `QaConfig.tip_px`
    risk: bool | None = None  # the per-camera risk (default `QaConfig.risk`)
    risk_p: float | None = None  # its flag threshold (default `QaConfig.risk_p`; 1: report only)

    def config(self) -> QaConfig:
        from r4r.checks.masks import QaConfig

        base = QaConfig(frames=self.frames, masks=self.masks)
        if self.flag_px is not None:
            base = dataclasses.replace(base, flag_px=self.flag_px)
        if self.check_px is not None:
            base = dataclasses.replace(base, check_px=self.check_px)
        if self.tips is not None:
            base = dataclasses.replace(base, tips=self.tips)
        if self.tip_px is not None:
            base = dataclasses.replace(base, tip_px=self.tip_px)
        if self.risk is not None:
            base = dataclasses.replace(base, risk=self.risk)
        if self.risk_p is not None:
            base = dataclasses.replace(base, risk_p=self.risk_p)
        return base

    @classmethod
    def parse(cls, raw: object) -> Qa | None:
        if raw is None or raw is True:
            return cls()
        if raw is False:
            return None
        assert isinstance(raw, dict), f"qa: true, false or an object, not {raw!r}"
        return cls(**raw)


@dataclass(frozen=True, slots=True)
class Setup:
    """One setup stage (`SETUP_STAGES`) and its options, as the config gives them."""

    stage: str
    options: tuple[tuple[str, object], ...] = ()

    @classmethod
    def parse(cls, raw: dict[str, object]) -> Setup:
        stage = str(raw["stage"])
        if stage not in SETUP_STAGES:
            raise ValueError(f"setup stage {stage!r}: known {sorted(SETUP_STAGES)}")
        return cls(stage, tuple(sorted((k, v) for k, v in raw.items() if k != "stage")))


# A setup stage's log name part for this attempt of an HF job (`$JOB`, and `$R4R_ATTEMPT` set
# once per job start by `jupiter/hf/job.py`, else one per process): a retried job's logs sit
# beside the earlier attempt's, never over them (the jobs of a run share one output folder,
# and a retry wrote the same name: dual-franka dfc2 lost 17,752 camera-episodes of setup logs)
_ATTEMPT = f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}-{uuid.uuid4().hex[:6]}"


def stage_log(target: Path, name: str) -> Path:
    """`<target>/<name>[-job<k>-<attempt>].jsonl`: a setup stage's append-only log, one file per
    HF job attempt (`_ATTEMPT`); without `$JOB` (a local run) the plain `<name>.jsonl`."""

    job = os.environ.get("JOB")
    if not job:
        return target / f"{name}.jsonl"
    return target / f"{name}-job{job}-{os.environ.get('R4R_ATTEMPT') or _ATTEMPT}.jsonl"


@dataclass(frozen=True, slots=True)
class SetupContext:
    """What a setup stage gets: the dataset, this worker's episodes (its shards), the whole
    selection (stages whose unit spans shards), the output directory for its records, the
    device and the GPU runner of `r4r produce`."""

    dataset: str
    root: Path
    target: Path
    episodes: tuple[int, ...]
    selection: tuple[int, ...]
    device: str
    threads: int
    gpu: Callable[[list[str]], None]
    # A kept folder of robot masks (`--masks`) and whether the stages stop once masked
    masks: Path | None = None
    masks_only: bool = False


@dataclass(frozen=True, slots=True)
class Steps:
    """A dataset's production steps after `r4r reconstruct` (`priors/production.json`)."""

    key: str | None = None  # the config entry that matched (None: defaults)
    setup: tuple[Setup, ...] = ()
    correct: tuple[Correction, ...] = ()
    check: bool | None = None  # None: real datasets only
    # The windowed second stage on sync-flagged episodes: off, on (`WindowConfig` defaults), or
    # a dict of `WindowConfig` overrides plus `still_px` (a "no motion" episode whose scene
    # cameras' `r4r check` estimates are all at most this, px at 512 wide, is `STILL`, cleared)
    sync_windows: bool | dict = False
    frozen: bool | None = None  # None: real datasets only
    # The frozen check also flags one arm's exactly constant state while its wrist view moves
    # (`r4r.checks.frozen`, stale arm)
    frozen_stale_arm: bool = False
    # The mask QA (`Qa`); `qa_set` False: not in the config (real datasets only, defaults)
    qa: Qa | None = None
    qa_set: bool = False
    nan_cameras: tuple[str, ...] = ()
    # The cross-hand correction of a bimanual handheld record (`r4r.crosshand.CrossConfig`)
    crosshand: CrossConfig | None = None
    # The worn head camera posed from the devices' marker cubes (`r4r.headtags.HeadConfig`)
    headtags: HeadConfig | None = None
    route: str = ""
    # Station keys whose dataset-level values are the setup's own calibration (not a
    # `fallback` in the flags): a list of keys, or "*" for every key
    station_defaults: tuple[str, ...] | str = ()
    # The integrity scan at finalize (`r4r.checks.integrity`, `integrity.parquet`)
    integrity: bool = True
    notes: str = ""


def _crosshand(raw: object) -> CrossConfig | None:
    from r4r.crosshand import CrossConfig

    return None if raw is None else CrossConfig.parse(raw)  # type: ignore[arg-type]


def _headtags(raw: object) -> HeadConfig | None:
    from r4r.headtags import HeadConfig

    return None if raw is None else HeadConfig.parse(raw)  # type: ignore[arg-type]


def config_path() -> Path:
    from r4r.data.priors import PRIORS

    return PRIORS / CONFIG_NAME


def steps_for(name: str, path: Path | None = None) -> Steps:
    """The steps of dataset `name` (`<family>/<dataset>`): the first entry of the config whose
    key (a regular expression) matches the whole name, else the defaults."""

    path = path or config_path()
    raw = json.loads(path.read_text()) if path.exists() else {}
    for key, entry in raw.get("datasets", {}).items():
        if re.fullmatch(key, name):
            allowed = set(Steps.__slots__) - {"key", "qa_set"}
            unknown = set(entry) - allowed
            if unknown:
                raise ValueError(f"{path}: {key}: unknown fields {sorted(unknown)}")
            return Steps(
                key=key,
                setup=tuple(Setup.parse(x) for x in entry.get("setup", ())),
                correct=tuple(Correction(**c) for c in entry.get("correct", ())),
                check=entry.get("check"),
                sync_windows=(
                    dict(entry["sync_windows"])
                    if isinstance(entry.get("sync_windows"), dict)
                    else bool(entry.get("sync_windows", False))
                ),
                frozen=entry.get("frozen"),
                frozen_stale_arm=bool(entry.get("frozen_stale_arm", False)),
                qa=Qa.parse(entry.get("qa")),
                qa_set="qa" in entry,
                nan_cameras=tuple(entry.get("nan_cameras", ())),
                crosshand=_crosshand(entry.get("crosshand")),
                headtags=_headtags(entry.get("headtags")),
                route=entry.get("route", ""),
                integrity=bool(entry.get("integrity", True)),
                notes=entry.get("notes", ""),
                station_defaults=entry.get("station_defaults", ())
                if entry.get("station_defaults") == "*"
                else tuple(entry.get("station_defaults", ())),
            )
    return Steps()


@dataclass(slots=True)
class _Clock:
    """CPU (this process and its children) and wall seconds of one step."""

    wall: float = 0.0
    cpu: float = 0.0
    gpu_wall: float = 0.0
    extra: dict[str, object] = field(default_factory=dict)


@contextlib.contextmanager
def _timed(clock: _Clock) -> Iterator[None]:
    began_wall, began_cpu = time.perf_counter(), _cpu()
    try:
        yield
    finally:
        clock.wall += time.perf_counter() - began_wall
        clock.cpu += _cpu() - began_cpu


def _cpu() -> float:
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@dataclass(frozen=True, slots=True)
class Produce:
    """A dataset's whole production route (module doc `r4r.produce`): reconstruct, the
    per-episode steps of `priors/production.json` (correct, NaN cameras), checks and flags, in
    shards, resumable; `--finalize` gathers the checks, the flags and the measured cost."""

    dataset: tyro.conf.Positional[str]
    out: tyro.conf.Positional[Path] = Path("production")
    # Episodes to process (default: every episode of the dataset)
    episodes: tuple[int, ...] = ()
    # Episodes per shard
    shard_size: int = 1000
    # This process's part `i/n`: the shards k with k mod n = i (one per node)
    shard: str = "0/1"
    # Processes started for this part (each takes its own sub-part)
    workers: int = 1
    # CPU threads per process
    threads: int = 4
    # Command that runs a shell string on a free GPU (empty: GPU steps in this process)
    gpu_run: str = ""
    # Device of in-process GPU steps
    device: str = "cuda"
    # Gather checks, flags and costs when done: `auto` when this process covers every shard,
    # `yes`, `no`, or `only` (gather, without running any step)
    finalize: Literal["auto", "yes", "no", "only"] = "auto"
    # Finalize over the shards there are when some are missing (a run cancelled or cut before
    # every shard): their episodes are left out, and the export writes them `not_produced`
    # (NaN, not valid); without it a finalize with missing shards writes nothing
    partial: bool = False
    # Print the resolved steps and the route counts, without running
    plan: bool = False
    # Steps left out of this run (e.g. `check frozen` to re-score clicks on the cameras alone);
    # a later run without them adds them (resumable)
    skip: tuple[str, ...] = ()
    # Every step of one shard before the next shard (default: each step over all of this
    # process's shards): a shard is finished, and logged, as soon as its steps are; shards
    # already logged finished are skipped; with `R4R_PREFETCH`, each shard's files are copied
    # locally first, the next shard's while this one runs (`r4r.data.prefetch`)
    by_shard: bool = False
    # Run the setup stages only (a calibration pass over files or setups), then stop: no
    # reconstruction, no checks; the stages' priors and records are written as usual
    setup_only: bool = False
    # A folder for the setup stages' robot masks (SAM 3), kept and reused: masks already
    # there are not computed again (masks made by a GPU run, fits on CPU machines)
    masks: Path | None = None
    # Setup stages stop once their masks are written (no fit, nothing written to the priors);
    # with `--setup-only` and `--masks`: a GPU pass that only masks
    masks_only: bool = False
    # Only the windowed sync stage (`sync_windows` of priors/production.json) on a finished
    # run: appended to each existing `checks-<k>.parquet` of this part's shards (k mod n = i)
    # for its sync-flagged episodes (`windows_shard`); nothing else runs. `--finalize only`
    # afterwards regathers `checks.parquet` and the flags for the export
    windows_only: bool = False
    # The run's selection as launched, `TOTAL:SIZE`: the root's episode count and the
    # selection's length (`selection_pin`); refused when the root read now gives others, so a
    # shard always holds the episodes it held at launch (realomni-r2038-gf-p1, 2026-11-25: a
    # retry read a view whose selection was 1,872 shorter and shifted every retried shard)
    pin: str = ""

    def run(self) -> None:
        from r4r.cli import dataset_root

        root = dataset_root(self.dataset)
        name = f"{root.parent.parent.name}/{root.name}"
        steps = steps_for(name)
        if self.plan:
            from r4r.plan import dataset_plan, describe

            print(json.dumps(_steps_json(steps), indent=1))
            print(describe([dataset_plan(root, self.episodes or None)]))
            return
        worker, workers = (int(v) for v in self.shard.split("/"))
        if not 0 <= worker < workers:
            raise SystemExit(f"--shard {self.shard}: expected i/n with 0 <= i < n")
        if self.windows_only:
            self._windows_only(root, name, steps, worker, workers)
            return
        selection = self._selection(root)
        if self.pin:
            check_pin(self.pin, selection_pin(root, selection))
        parts = output_parts(root, selection, self.out)
        if self.finalize == "only":
            pass
        elif self.workers > 1:
            self._spawn(worker, workers)
        else:
            for out, selection in parts:
                self._work(root, name, steps, worker, workers, out, selection)
        if self.setup_only:
            return
        if self.finalize in ("yes", "only") or (self.finalize == "auto" and workers == 1):
            for out, selection in parts:
                finalize(root, _target(out, root), selection, self.shard_size, steps, self.partial)

    def _windows_only(self, root: Path, name: str, steps: Steps, worker: int, workers: int) -> None:
        """`--windows-only`: `windows_shard` on this part's existing shards (k mod n = i)."""

        if not steps.sync_windows:
            raise SystemExit(f"--windows-only: {name} has no `sync_windows` in production.json")
        if self.workers > 1:
            self._spawn(worker, workers)
            return
        _limit_threads(self.threads)
        appended = 0
        for out in [self.out, *sorted(self.out.glob("group-*"))]:  # `output_parts`
            for path in sorted(_target(out, root).glob("shard-[0-9]*.parquet")):
                if int(path.stem.split("-")[1]) % workers == worker:
                    appended += windows_shard(self.dataset, root, path, steps.sync_windows)
        print(f"{name}: windows-only part {worker}/{workers}: {appended} rows appended")

    def selection(self, root: Path) -> list[int]:
        return self._selection(root)

    def _selection(self, root: Path) -> list[int]:
        """The episodes asked for (default: all), without those the priors exclude
        (`r4r.data.lerobot.produce_excluded`: kept when the exclusion is `export_only`)."""

        from r4r.data.lerobot import _removed_already, episode_count, produce_excluded

        # the episodes a published root's export removed keep their places (a view has no rows
        # for them: `r4r.reconstruction.shard_members` leaves them out of their shards), so the
        # shards are the delivery's
        excluded = set(produce_excluded(root)) - set(_removed_already(root))
        chosen = list(self.episodes) or list(range(episode_count(root)))
        kept = [e for e in chosen if e not in excluded]
        if len(kept) < len(chosen):
            print(f"{len(chosen) - len(kept)} episodes excluded by the priors", flush=True)
        return kept

    def _spawn(self, worker: int, workers: int) -> None:
        """`workers` processes, process j taking the part `worker + workers * j` of
        `workers * self.workers` (together: this process's part)."""

        total = workers * self.workers
        procs = []
        for j in range(self.workers):
            args = [
                sys.executable, "-c", "from r4r.cli import main; main()", "produce",
                self.dataset, str(self.out), "--shard", f"{worker + workers * j}/{total}",
                "--shard-size", str(self.shard_size), "--threads", str(self.threads),
                "--device", self.device, "--finalize", "no",
            ]  # fmt: skip
            if self.gpu_run:
                args += ["--gpu-run", self.gpu_run]
            if self.episodes:
                args += ["--episodes", *map(str, self.episodes)]
            if self.skip:
                args += ["--skip", *self.skip]
            if self.by_shard:
                args.append("--by-shard")
            if self.pin:
                args += ["--pin", self.pin]
            if self.setup_only:
                args.append("--setup-only")
            if self.masks is not None:
                args += ["--masks", str(self.masks)]
            if self.masks_only:
                args.append("--masks-only")
            if self.windows_only:
                args.append("--windows-only")
            procs.append(subprocess.Popen(args))
        codes = [p.wait() for p in procs]
        if any(codes):
            raise SystemExit(f"workers exited with {codes}")

    def _work(
        self,
        root: Path,
        name: str,
        steps: Steps,
        worker: int,
        workers: int,
        out: Path,
        selection: list[int],
    ) -> None:
        """This process's shards of one output part (`output_parts`): every step, step by step
        over all of them, or shard by shard (`by_shard`)."""

        from r4r.reconstruction import shard_members, shards

        _limit_threads(self.threads)
        target = _target(out, root)
        target.mkdir(parents=True, exist_ok=True)
        mine = shards(selection, self.shard_size, worker, workers)
        print(f"{name}: {len(selection)} episodes, shards {mine} of worker {worker}/{workers}")
        print(json.dumps(_steps_json(steps)))
        unknown = set(self.skip) - set(STEPS)
        if unknown:
            raise SystemExit(f"--skip {sorted(unknown)}: steps are {STEPS}")
        if not self.by_shard or self.setup_only:
            self._steps(
                root, name, steps, (worker, workers), (worker, workers), out, selection, mine
            )
            return
        from r4r.data.prefetch import VARIABLE, Prefetcher

        if os.environ.get(VARIABLE):  # this worker's own copies: the others evict theirs
            os.environ[VARIABLE] = str(Path(os.environ[VARIABLE]) / f"worker-{worker}")
        count = -(-len(selection) // self.shard_size)
        size = self.shard_size
        todo = [k for k in mine if k not in finished_shards(target)]
        if len(todo) < len(mine):
            print(f"shards {sorted(set(mine) - set(todo))}: finished, skipped")
        fetch = Prefetcher(root)
        for i, k in enumerate(todo):
            began, fetched = time.perf_counter(), fetch.bytes
            fetch.start(k, shard_members(root, selection, k, size))
            fetch.wait(k)
            waited = time.perf_counter() - began
            if i + 1 < len(todo):  # the next shard's files while this one runs
                nxt = todo[i + 1]
                fetch.start(nxt, shard_members(root, selection, nxt, size))
            extra = {
                "prefetch_wait_s": round(waited, 2),
                "prefetch_mb": round((fetch.bytes - fetched) / 2**20, 1),
                "prefetch_skipped": fetch.skipped,
            }
            self._steps(
                root, name, steps, (k, count), (worker, workers), out, selection, [k], extra
            )
            fetch.done(k)

    def _steps(
        self,
        root: Path,
        name: str,
        steps: Steps,
        part: tuple[int, int],
        logged: tuple[int, int],
        out: Path,
        selection: list[int],
        mine: list[int],
        extra: dict[str, object] | None = None,
    ) -> None:
        """Every step on the shards `mine`, which are those k of the selection's shards with
        k mod n = i for `part` (i, n); then their record in the log of worker `logged`."""

        from r4r.cli import Reconstruct
        from r4r.data.lerobot import simulated
        from r4r.reconstruction import shard_path

        worker, workers = part
        target = _target(out, root)
        # Checked unless the dataset says it is simulated (unsaid: checked)
        real = simulated(root) is not True
        clocks = {s: _Clock() for s in STEPS}
        if "setup" not in self.skip:
            self._setup(root, steps, target, mine, selection, clocks["setup"])
        if self.setup_only:
            self._log(name, steps, *logged, target, mine, [], clocks)
            return
        with _timed(clocks["reconstruct"]):
            Reconstruct(
                self.dataset,
                out,
                episodes=tuple(selection),
                shard_size=self.shard_size,
                shard=f"{worker}/{workers}",
                uncalibrated="nan",
            ).run()
        paths = [shard_path(target, k) for k in mine]
        if "reconstruct" in self.skip:
            raise SystemExit("--skip reconstruct: every other step reads its shards")
        steps = dataclasses.replace(
            steps,
            correct=() if "correct" in self.skip else steps.correct,
            check=False if "check" in self.skip else steps.check,
            frozen=False if "frozen" in self.skip else steps.frozen,
            nan_cameras=() if "nan_cameras" in self.skip else steps.nan_cameras,
            crosshand=None if "crosshand" in self.skip else steps.crosshand,
            headtags=None if "headtags" in self.skip else steps.headtags,
        )
        if steps.nan_cameras:
            with _timed(clocks["nan_cameras"]):
                for path in paths:
                    nan_cameras(path, steps.nan_cameras)
        if steps.crosshand is not None:
            self._crosshand(root, paths, steps.crosshand, clocks["crosshand"])
        if steps.headtags is not None:
            self._headtags(root, paths, steps.headtags, clocks["headtags"])
        for correction in steps.correct:
            with _timed(clocks["correct"]):
                self._correct(out, target, correction, worker, workers, clocks["correct"])
        if steps.check if steps.check is not None else real:
            with _timed(clocks["check"]):
                for path in paths:
                    check_shard(self.dataset, root, path, steps.sync_windows)
        if steps.frozen if steps.frozen is not None else real:
            with _timed(clocks["frozen"]):
                for path in paths:
                    frozen_shard(self.dataset, root, path, steps.frozen_stale_arm)
        qa = None if "qa" in self.skip else (steps.qa if steps.qa_set else (Qa() if real else None))
        if qa is not None:
            with _timed(clocks["qa"]):
                for path in paths:
                    self._qa(path, qa, clocks["qa"])
        clocks["setup"].extra |= extra or {}
        self._log(name, steps, *logged, target, mine, paths, clocks)

    def _log(
        self,
        name: str,
        steps: Steps,
        worker: int,
        workers: int,
        target: Path,
        mine: list[int],
        paths: list[Path],
        clocks: dict[str, _Clock],
    ) -> None:
        """Append this worker's record (steps, CPU and GPU seconds) to its
        `produce-<i>-of-<n>.json`."""

        record = {
            "dataset": name,
            "worker": f"{worker}/{workers}",
            "shards": mine,
            "setup_only": self.setup_only,
            "episodes": sum(len(_episodes_of(p)) for p in paths),
            "threads": self.threads,
            "steps": _steps_json(steps),
            "seconds": {
                s: {"wall": round(c.wall, 2), "cpu": round(c.cpu, 2)}
                | {"gpu_wall": round(c.gpu_wall, 2)}
                | c.extra
                for s, c in clocks.items()
            },
            "host": os.uname().nodename,
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        log = target / f"produce-{worker}-of-{workers}.json"
        previous = json.loads(log.read_text()) if log.exists() else []
        log.write_text(json.dumps([*previous, record], indent=1))
        print(json.dumps(record["seconds"]))

    def _setup(
        self,
        root: Path,
        steps: Steps,
        target: Path,
        mine: list[int],
        selection: list[int],
        clock: _Clock,
    ) -> None:
        """The config's setup stages for this worker's shards (`run_setup`)."""

        from r4r.data.lerobot import _removed_already
        from r4r.reconstruction import shard_members

        size = self.shard_size
        context = SetupContext(
            self.dataset,
            root,
            target,
            tuple(e for k in mine for e in shard_members(root, selection, k, size)),
            tuple(e for e in selection if e not in _removed_already(root)),
            self.device,
            self.threads,
            lambda args: self._gpu(args, clock),
            self.masks,
            self.masks_only,
        )
        for stage in steps.setup:
            with _timed(clock):
                run_setup(stage, context)

    def _crosshand(self, root: Path, paths: list[Path], config: CrossConfig, clock: _Clock) -> None:
        """The cross-hand correction of every shard (`r4r.crosshand`), its seconds per part."""

        from r4r.crosshand import correct_shard

        with _timed(clock):
            for path in paths:
                for key, value in correct_shard(
                    self.dataset, root, path, config, self.threads
                ).items():
                    clock.extra[key] = round(float(clock.extra.get(key, 0.0)) + value, 2)  # type: ignore[arg-type]

    def _headtags(self, root: Path, paths: list[Path], config: HeadConfig, clock: _Clock) -> None:
        """The head poses of every shard (`r4r.headtags`), its seconds per part."""

        from r4r.headtags import correct_shard

        with _timed(clock):
            for path in paths:
                for key, value in correct_shard(self.dataset, root, path, config).items():
                    clock.extra[key] = round(float(clock.extra.get(key, 0.0)) + value, 2)  # type: ignore[arg-type]

    def _correct(
        self,
        out: Path,
        target: Path,
        correction: Correction,
        worker: int,
        workers: int,
        clock: _Clock,
    ) -> None:
        cached = target / f"parts-{correction.camera}.pt"
        base = [
            "correct", self.dataset, str(out), "--camera", correction.camera,
            "--max-rotation", str(correction.max_rotation), "--device", self.device,
        ]  # fmt: skip
        if correction.carry:
            base += ["--carry", *correction.carry, "--carry-min", str(correction.carry_min)]
        with _locked(target / f".parts-{correction.camera}.lock"):
            if not cached.exists() and correction.classifier:
                from r4r.data.priors import PRIORS

                held = PRIORS / correction.classifier  # relative to priors/ (absolute: as is)
                shutil.copyfile(held, cached)
                print(f"classifier {held} -> {cached}")
            if not cached.exists():
                train = [*base, "--train", str(correction.train), "--train-only"]
                self._gpu(train, clock, onetime=True)
        self._gpu([*base, "--shard", f"{worker}/{workers}"], clock)

    def _qa(self, path: Path, qa: Qa, clock: _Clock) -> None:
        """The mask QA of one shard (`r4r.checks.masks`): frames chosen here, masks on a GPU in
        the SAM 3 environment, scores here, into `qa-<k>.parquet` (skipped once written)."""

        from r4r.checks.eval import write_rows
        from r4r.checks.masks import score, select
        from r4r.cli import dataset_root

        out = path.with_name(path.name.replace("shard-", "qa-"))
        if out.exists() or not path.exists():
            return
        config = qa.config()
        extra: list[dict] = []
        if config.risk:
            from r4r.checks.tips import reach_rows

            extra = reach_rows(path, self.dataset)
        if config.masks == "none" and not config.tips:
            write_rows(extra, out)
            return
        skip: set[tuple[int, str]] = set()
        checks = path.with_name(path.name.replace("shard-", "checks-"))
        if config.masks == "nocam" and checks.exists():
            import pyarrow.parquet as pq

            from r4r.checks.masks import check_estimates, video_widths

            widths = video_widths(dataset_root(self.dataset))
            skip = set(check_estimates(pq.read_table(checks).to_pylist(), widths))
        named = path.name.replace(".parquet", "")
        chosen = path.with_name(named.replace("shard-", "qa-frames-") + ".json")
        masks = path.with_name(named.replace("shard-", "qa-masks-") + ".npz")
        if config.masks != "none" and not masks.exists():
            selection = select(path, self.dataset, config, skip)
            if selection:  # else every scene camera is judged by the CPU estimate
                chosen.write_text(json.dumps(selection))
                args = ["-m", "r4r.checks.masks", "segment", self.dataset, str(chosen)]
                self._sam3([*args, str(masks), "--prompt", qa.prompt], clock)
        tip_masks = None
        if config.tips:
            from r4r.checks.tips import select_crops

            crops = path.with_name(named.replace("shard-", "tips-crops-") + ".json")
            tip_masks = path.with_name(named.replace("shard-", "tips-masks-") + ".npz")
            if not tip_masks.exists():
                found = select_crops(path, self.dataset, config.tips, config.tip_wrists)
                crops.write_text(json.dumps(found))
                if found:
                    args = ["-m", "r4r.checks.tips", "segment", self.dataset, str(crops)]
                    self._sam3([*args, str(tip_masks), "--size", str(config.tip_size)], clock)
        frames: list[dict] = []
        rows = score(path, masks, self.dataset, config, skip, frames, tip_masks)
        write_rows(rows + extra, out)
        if config.tips:
            import pyarrow.parquet as pq

            from r4r.checks.tips import frame_table

            pq.write_table(
                frame_table(frames), path.with_name(named.replace("shard-", "tips-") + ".parquet")
            )

    def _sam3(self, args: list[str], clock: _Clock) -> None:
        """A command in the SAM 3 environment (`$R4R_SAM3_PYTHON`), through `--gpu-run` when
        set; its wall time counts as GPU time."""

        python = os.environ.get("R4R_SAM3_PYTHON", "")
        if not python:
            raise SystemExit("qa: set R4R_SAM3_PYTHON (the SAM 3 environment) or --skip qa")
        src = str(Path(__file__).resolve().parents[1])
        began = time.perf_counter()
        if self.gpu_run:
            line = f"cd {shlex.quote(str(Path.cwd()))} && env PYTHONPATH={shlex.quote(src)} "
            line += f"HF_HUB_OFFLINE=1 {shlex.join([python, *args])}"
            subprocess.run([*shlex.split(self.gpu_run), line], check=True)
        else:
            env = dict(os.environ, PYTHONPATH=src, HF_HUB_OFFLINE="1")
            subprocess.run([python, *args], env=env, check=True)
        clock.gpu_wall += time.perf_counter() - began

    def _gpu(self, args: list[str], clock: _Clock, onetime: bool = False) -> None:
        """One `r4r` command that uses the GPU: through `--gpu-run`, else in this process. Its
        wall time counts as GPU time (`onetime`: a classifier trained once); the per-episode
        seconds it prints (`episode N: ... (X s)`) are summed apart, without model loading."""

        began = time.perf_counter()
        if self.gpu_run:
            inner = shlex.join([sys.executable, "-c", "from r4r.cli import main; main()", *args])
            exports = " ".join(
                f"{k}={shlex.quote(v)}"
                for k, v in os.environ.items()
                if k in ("PYTHONPATH", "R4R_PRIORS", "OMP_NUM_THREADS", "HF_HOME", "TORCH_HOME")
            )
            line = f"cd {shlex.quote(str(Path.cwd()))} && env {exports} {inner}"
            with subprocess.Popen(
                [*shlex.split(self.gpu_run), line], stdout=subprocess.PIPE, text=True
            ) as proc:
                assert proc.stdout is not None
                for text in proc.stdout:
                    print(text, end="", flush=True)
                    found = EPISODE_SECONDS.match(text.strip())
                    if found:
                        key = "episode_gpu_wall"
                        clock.extra[key] = round(
                            float(clock.extra.get(key, 0.0)) + float(found[1]), 3
                        )
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, line)
        else:
            from r4r.cli import Command

            tyro.cli(Command, args=args).run()
        took = time.perf_counter() - began
        if onetime:
            clock.extra["onetime_gpu_wall"] = round(
                float(clock.extra.get("onetime_gpu_wall", 0.0)) + took, 2
            )
        else:
            clock.gpu_wall += took


def finished_shards(target: Path) -> set[int]:
    """The shards under `target` whose every step is done: listed by a record of a worker's
    log (`produce-<i>-of-<n>.json`, written once a worker's steps on its shards are done),
    their shard file present."""

    from r4r.reconstruction import shard_path

    done: set[int] = set()
    for log in target.glob("produce-*-of-*.json"):
        try:
            records = json.loads(log.read_text())
        except (OSError, ValueError):
            continue
        for record in records:
            if not record.get("setup_only"):
                done.update(int(k) for k in record.get("shards", []))
    return {k for k in done if shard_path(target, k).exists()}


def _limit_threads(threads: int) -> None:
    """This process's (and its children's) CPU threads."""

    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = str(threads)
    import torch

    torch.set_num_threads(threads)


EPISODE_SECONDS = re.compile(r"^episode \d+: .*\((\d+(?:\.\d+)?) s\)$")


def _target(out: Path, root: Path) -> Path:
    return out / root.parent.parent.name / root.name


def selection_pin(root: Path, selection: list[int]) -> str:
    """`TOTAL:SIZE` of a produce selection (`Produce.pin`)."""

    from r4r.data.lerobot import episode_count

    return f"{episode_count(root)}:{len(selection)}"


def check_pin(pinned: str, found: str) -> None:
    """Stop when the root read now does not give the run's selection as launched."""

    if pinned != found:
        raise SystemExit(
            f"selection {found} (episodes:selected) differs from the run's {pinned}: the root "
            "read is not the one the run was launched on (a view of main with other episodes "
            "than the delivery?); its shards would hold other episodes. Not produced."
        )


def output_parts(root: Path, selection: list[int], out: Path) -> list[tuple[Path, list[int]]]:
    """The output parts of a selection: one, unless priors groups bring their own robot
    description (a dataset mixing robots: their columns differ, so they cannot share a shard).
    Then each such group's episodes go to `out/group-<name>` (its own LeRobot twin after
    `r4r merge`), the rest to `out`."""

    from r4r.data.lerobot import _groups, _root

    priors = _root(root).priors
    own = {g for g, block in priors.groups.items() if "description" in block}
    if not own:
        return [(out, selection)]
    episodes, names = _groups(root)
    group = dict(zip(episodes.tolist(), names, strict=True))
    parts: dict[str | None, list[int]] = {}
    for e in selection:
        g = group.get(e)
        parts.setdefault(g if g in own else None, []).append(e)
    return [
        (out if g is None else out / f"group-{g}", eps)
        for g, eps in sorted(parts.items(), key=lambda kv: (kv[0] is not None, kv[0] or ""))
    ]


def run_setup(stage: Setup, context: SetupContext) -> None:
    """One setup stage (`SETUP_STAGES`), imported when used."""

    import importlib

    module, function = SETUP_STAGES[stage.stage].split(":")
    print(f"setup {stage.stage}: {len(context.episodes)} episodes of this worker")
    getattr(importlib.import_module(module), function)(context, dict(stage.options))


def _steps_json(steps: Steps) -> dict[str, object]:
    return {
        "config": steps.key,
        "setup": [s.stage for s in steps.setup],
        "correct": [c.camera for c in steps.correct],
        "check": steps.check,
        "sync_windows": steps.sync_windows,
        "frozen": steps.frozen,
        "qa": None if not steps.qa_set else (dataclasses.asdict(steps.qa) if steps.qa else False),
        "nan_cameras": list(steps.nan_cameras),
        "crosshand": None if steps.crosshand is None else steps.crosshand.model,
        "headtags": None if steps.headtags is None else steps.headtags.calibration,
        "integrity": steps.integrity,
    }


def _episodes_of(path: Path) -> list[dict[str, object]]:
    from r4r.reconstruction import read_summary

    return read_summary(path) if path.exists() else []


SUMMARY_THREADS = 16
# One run's checks and shard summaries merged once (`jupiter/hf/consolidate_run.py`), read by
# a post's finalize instead of every small file through the mount
MERGED_CHECKS = "merged-checks.parquet"
MERGED_SUMMARIES = "merged-summaries.parquet"


def merged_checks(target: Path, parts: list[Path]) -> list | None:
    """The rows of `parts` (`checks-*`, `frozen-*`) from `target/merged-checks.parquet`, when it
    was merged from exactly those files (their names in its metadata); else None."""

    import pyarrow.parquet as pq

    merged = target / MERGED_CHECKS
    if not os.path.lexists(merged):
        return None
    table = pq.read_table(merged)
    covered = json.loads((table.schema.metadata or {}).get(b"r4r_parts", b"null"))
    if covered != [p.name for p in parts]:
        print(f"{MERGED_CHECKS}: merged from other files than there are; read one by one", flush=True)
        return None
    return [table.replace_schema_metadata(None)] if table.num_rows else []


def merged_summaries(paths: list[Path]) -> dict[Path, list[dict[str, object]]]:
    """The shard summaries `merged-summaries.parquet` beside them holds (by shard name)."""

    import pyarrow.parquet as pq

    out: dict[Path, list[dict[str, object]]] = {}
    for folder in dict.fromkeys(p.parent for p in paths):
        merged = folder / MERGED_SUMMARIES
        if not os.path.lexists(merged):
            continue
        table = pq.read_table(merged).to_pydict()
        known = dict(zip(table["shard"], table["records"], strict=True))
        for p in paths:
            if p.parent == folder and p.name in known:
                out[p] = json.loads(known[p.name])
    return out


def read_summaries(paths: list[Path]) -> dict[Path, list[dict[str, object]]]:
    """`_episodes_of` of every shard, their footers read at once, a shard on a mount through
    the API's range reads (`r4r.mountio.open_read`): read one after another through the mount,
    realomni's 8,474 shard footers took an hour in every post part."""

    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq

    from r4r.mountio import open_read, remote, retry
    from r4r.reconstruction import EPISODES_KEY

    def one(path: Path) -> list[dict[str, object]]:
        if remote(path) is None:
            return _episodes_of(path)

        def read(p: Path) -> list[dict[str, object]]:
            with open_read(p) as handle:
                metadata = pq.ParquetFile(handle).schema_arrow.metadata or {}
            return json.loads(metadata.get(EPISODES_KEY, b"[]"))

        return retry(read, path, what=f"summary {path.name}")

    found = merged_summaries(paths)
    rest = [p for p in paths if p not in found]
    if rest:
        print(f"shard summaries: {len(found)} merged, {len(rest)} read from their footers", flush=True)
        with ThreadPoolExecutor(SUMMARY_THREADS) as pool:
            found |= dict(zip(rest, pool.map(one, rest), strict=True))
    return {p: found[p] for p in paths}


def nan_cameras(path: Path, cameras: tuple[str, ...]) -> None:
    """Rewrite a shard with `cameras` NaN in every frame (pose, intrinsics, distortion) and
    marked `not calibrated` in each episode's record (`nan_cameras`); a shard whose records
    are all marked is skipped."""

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from r4r.output import LAYOUT_KEY
    from r4r.reconstruction import write_shard

    records = _episodes_of(path)
    if all(r.get("nan_cameras") == list(cameras) for r in records):
        return
    table = pq.read_table(path)
    for camera in cameras:
        for part in ("pose", "intrinsics", "distortion"):
            column = f"observation.camera.{camera}.{part}"
            if column not in table.column_names:
                continue
            kind = table.schema.field(column).type
            size = kind.list_size
            values = pa.array(np.full(table.num_rows * size, np.nan), kind.value_type)
            nan = pa.FixedSizeListArray.from_arrays(values, size)
            table = table.set_column(table.column_names.index(column), column, nan)
    for r in records:
        r["nan_cameras"] = list(cameras)
        if "cameras" in r:
            r["cameras"] = {
                n: "not calibrated" if n in cameras else v for n, v in r["cameras"].items()
            }
            r["uncalibrated"] = sorted({*r.get("uncalibrated", []), *cameras} & set(r["cameras"]))
    layout = (pq.read_schema(path).metadata or {}).get(LAYOUT_KEY)
    write_shard(path, [table], records, None if layout is None else layout.decode())


def window_row(
    scene: Scene, root: Path, fps: float, found: list[dict], sync_windows: bool | dict
) -> dict:
    """The `sync_windows` row of a flagged episode under the dataset's options (`Steps`)."""

    import dataclasses

    import numpy as np

    from r4r.checks import windows
    from r4r.checks.episode import STILL
    from r4r.setup_episode_silhouette import _width

    options = dict(sync_windows) if isinstance(sync_windows, dict) else {}
    still_px = options.pop("still_px", None)
    config = dataclasses.replace(windows.WindowConfig(), **options)
    row = windows.check(scene, root, fps, config)
    if still_px is not None and row["detail"] == "no motion":
        cameras = [r for r in found if r["method"] == "camera"]
        sizes = [
            r["estimate_px"] * 512.0 / _width(root, r["camera"])
            for r in cameras
            if r["estimate_px"] is not None and np.isfinite(r["estimate_px"])
        ]
        if cameras and len(sizes) == len(cameras) and max(sizes) <= still_px:
            row["detail"] = STILL
    return row


def check_shard(dataset: str, root: Path, path: Path, sync_windows: bool | dict) -> None:
    """`r4r check` on one shard's episodes into `checks-<k>.parquet` beside it (skipped once
    written)."""

    from r4r.checks.episode import CheckConfig, check_episode, episode_sync
    from r4r.checks.eval import write_rows
    from r4r.checks.scene import scenes_from_shard
    from r4r.data.lerobot import frame_rate

    out = path.with_name(path.name.replace("shard-", "checks-"))
    if out.exists() or not path.exists():
        return
    config, fps, rows = CheckConfig(), frame_rate(root), []
    for scene in scenes_from_shard(path, None, dataset):
        try:
            found = check_episode(scene, root, fps, config)
            _, bad = episode_sync(found, config)
            if bad and sync_windows:
                found.append(window_row(scene, root, fps, found, sync_windows))
        except Exception as error:  # one bad episode must not stop the others
            print(f"episode {scene.episode}: check failed: {type(error).__name__}: {error}")
            continue
        rows += found
    write_rows(rows, out)


def windows_shard(dataset: str, root: Path, path: Path, sync_windows: bool | dict) -> int:
    """The windowed second stage (`window_row`) added to a shard whose `checks-<k>.parquet` was
    written without it: one `sync_windows` row for each sync-flagged episode that has none,
    appended to the file. Idempotent: episodes with a row already are skipped, and a shard with
    no such episode (or no checks file) is left untouched. Returns the rows appended."""

    import pyarrow.parquet as pq

    from r4r.checks.episode import CheckConfig, episode_sync
    from r4r.checks.eval import write_rows
    from r4r.checks.scene import scenes_from_shard
    from r4r.data.lerobot import frame_rate

    checks = path.with_name(path.name.replace("shard-", "checks-"))
    if not sync_windows or not checks.exists() or not path.exists():
        return 0
    rows = pq.read_table(checks).to_pylist()
    found: dict[int, list[dict]] = {}
    for row in rows:
        found.setdefault(int(row["episode"]), []).append(row)
    config = CheckConfig()
    todo = {
        e
        for e, rs in found.items()
        if episode_sync(rs, config)[1] and not any(r["method"] == "sync_windows" for r in rs)
    }
    if not todo:
        return 0
    fps, added = frame_rate(root), []
    for scene in scenes_from_shard(path, todo, dataset):
        try:
            added.append(window_row(scene, root, fps, found[scene.episode], sync_windows))
        except Exception as error:  # one bad episode must not stop the others
            print(f"episode {scene.episode}: windows failed: {type(error).__name__}: {error}")
    if added:
        tmp = checks.with_name(f".{checks.name}.{uuid.uuid4().hex}.tmp")
        write_rows(rows + added, tmp)
        tmp.replace(checks)
    return len(added)


def frozen_shard(dataset: str, root: Path, path: Path, stale_arm: bool = False) -> None:
    """The frozen-state check (`r4r.checks.frozen.check_row`, the row `r4r check` adds) of one
    shard's reconstructed episodes into `frozen-<k>.parquet`, in the check table's columns
    (skipped once written); `stale_arm`: the stale-arm rule too."""

    from r4r.checks.eval import write_rows
    from r4r.checks.frozen import FrozenConfig, check_row

    out = path.with_name(path.name.replace("shard-", "frozen-"))
    if out.exists() or not path.exists():
        return
    rows = [
        check_row(root, int(r["episode"]), dataset, FrozenConfig(stale_arm=stale_arm))
        for r in _episodes_of(path)
        if "error" not in r
    ]
    write_rows(rows, out)


def _integrity_counts(target: Path) -> dict[str, int] | None:
    """Episodes per integrity severity (`integrity.parquet`), None when not scanned."""

    import pyarrow.parquet as pq

    path = target / "integrity.parquet"
    if not path.exists():
        return None
    return _count(
        str(v or "ok") for v in pq.read_table(path, columns=["severity"])["severity"].to_pylist()
    )


# A multi-part post (`jupiter/hf/job.py`): "<part>/<parts>:<folder>", the parts share the
# integrity scan through `folder` (`split_scan`)
INTEGRITY_SPLIT = "R4R_INTEGRITY_SPLIT"
# The shared cache of the root's video lengths (`jupiter/hf/video_lengths.py`, a parquet in the
# bucket): read instead of probing every video file through the mount in every part
VIDEO_DURATIONS = "R4R_VIDEO_DURATIONS"


def shared_durations() -> dict:
    """The video lengths of `$R4R_VIDEO_DURATIONS` (none when unset or not there)."""

    import pyarrow.parquet as pq

    from r4r import mountio
    from r4r.checks import integrity

    where = os.environ.get(VIDEO_DURATIONS)
    if not where:
        return {}
    try:
        with mountio.read_copy(Path(where)) as local:
            found = integrity.durations_of(pq.read_table(local))
    except Exception as error:  # noqa: BLE001  # no cache: the parts probe the files
        print(f"video lengths: no shared cache at {where} ({type(error).__name__})", flush=True)
        return {}
    print(f"video lengths: {len(found)} files from {where}", flush=True)
    return found


def integrity_step(root: Path, target: Path, selection: list[int], video_sample: int = 8) -> None:
    """The integrity scan (`r4r.checks.integrity`) of the data files holding the selected
    episodes, into `integrity.parquet` (the selection's rows; the root's baselines from those
    files' episodes). The files are scanned one at a time: a view's data file
    (`r4r.source_view.data_file`) is made just before its scan and deleted after it (made all
    at once and kept, realomni's 2,720 files filled every post part's disk). With
    `$R4R_INTEGRITY_SPLIT` the scan is shared by the post's parts (`split_scan`) and its
    failure stops the part: every part must export the same integrity rows (one part whose
    scan died on a mount error exported none, realomni-r2038-gf3-x1 job 122). Otherwise a
    failure is reported, not raised: the scan is a flag, not a step the export needs."""

    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from r4r.checks import integrity

    split = os.environ.get(INTEGRITY_SPLIT)
    try:
        meta = integrity.episodes_meta(root)
        wanted = pa.array(sorted(selection), pa.int64())
        mine = meta.filter(pc.is_in(meta["episode_index"].cast(pa.int64()), value_set=wanted))
        info = json.loads((root / "meta" / "info.json").read_text())
        pairs = set(
            zip(
                mine["data/chunk_index"].to_pylist(),
                mine["data/file_index"].to_pylist(),
                strict=True,
            )
        )
        files = [info["data_path"].format(chunk_index=c, file_index=f) for c, f in sorted(pairs)]
        lay = integrity.layout(root)
        # the video lengths: the shared cache, the files it lacks probed once (in a split
        # post, each part its share); pass 2 then probes none (realomni-r2038-gf4-x1: every part
        # probed all 72,350 video files through the mount, stalled 2.4 h)
        durations = shared_durations()
        videos = [v for v in integrity.video_files(root, info, meta) if v not in durations]
        if split:
            scanned, probed = split_scan(root, files, lay, split, videos=videos)
        else:
            scanned = scan_one_by_one(root, files, lay)
            probed = dict(integrity.probe_videos(root, info, videos))
        cache = target / "video_files.json"
        integrity.write_duration_cache(cache, durations | probed)
        table, summary = integrity.finalize(
            root,
            scanned.table,
            scanned.errors,
            video_sample,
            ignore=integrity.ignored(root),
            lay=lay,
            cache=cache,
        )
        table = table.filter(pc.is_in(table["episode"], value_set=wanted))
        pq.write_table(table, target / "integrity.parquet")
        (target / "integrity.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    except Exception as error:  # the flags are extra: never stop a single finalize on them
        if split:
            raise SystemExit(f"integrity (shared scan): {type(error).__name__}: {error}") from error
        print(f"integrity: {type(error).__name__}: {error}")


def scan_one_by_one(root: Path, files: list[str], lay):  # noqa: ANN001, ANN201
    """`integrity.scan_files` over `files` (relative to `root`), each made readable just
    before its scan and dropped after it (`r4r.source_view`)."""

    from r4r.checks import integrity
    from r4r.source_view import data_file, drop_made

    return integrity.scan_files(root, files, lay, make=lambda r: data_file(root, r),
                                done=lambda r: drop_made(root, r))  # fmt: skip


def split_scan(root: Path, files: list[str], lay, spec: str, sleep=time.sleep, videos=()):  # noqa: ANN001, ANN201
    """Pass 1 of the integrity scan shared by the `n` parts of a post (`spec`
    "<part>/<n>:<folder>"): part `j` scans `files[j::n]` into `folder/scan-<j>-of-<n>.parquet`
    (its unreadable files in the file's metadata), waits for the others' (listed through the
    API, `r4r.mountio.names`), scans itself those still missing after `$R4R_INTEGRITY_PATIENCE`
    seconds (a part that has not started or was evicted: none waits for ever), and returns
    them all joined in part order: every part finalizes the same rows. Parts already in
    `folder` are not scanned again (a retried post). Part `j` also probes `videos[j::n]` (the
    video files the shared length cache lacks), kept in its file's metadata; returns the scan
    and every part's video lengths."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    from r4r import mountio
    from r4r.checks import integrity

    share, _, where = spec.partition(":")
    part, parts = (int(v) for v in share.split("/"))
    folder = Path(where)

    def name(k: int) -> str:  # shares holding video lengths are named for them
        lengths = f"-l{len(videos)}" if videos else ""
        return f"scan-{k:05d}-of-{parts:05d}-v{integrity.SCAN_VERSION}{lengths}.parquet"

    def scan(k: int) -> None:
        found = scan_one_by_one(root, files[k::parts], lay)
        meta = dict(found.table.schema.metadata or {})
        meta[b"r4r_scan_errors"] = json.dumps(found.errors).encode()
        share = list(videos[k::parts])
        probed = []
        if share:
            info = json.loads((root / "meta" / "info.json").read_text())
            probed = integrity.probe_videos(root, info, share)
        meta[b"r4r_video_durations"] = json.dumps([[*v, *d] for v, d in probed]).encode()
        local = Path(os.environ.get("WORK", "/tmp")) / f"integrity-{uuid.uuid4().hex}" / name(k)
        local.parent.mkdir(parents=True)
        try:
            pq.write_table(found.table.replace_schema_metadata(meta), local)
            mountio.copy(local, folder / name(k))
        finally:
            shutil.rmtree(local.parent, ignore_errors=True)
        print(f"integrity: part {k}/{parts} scanned ({len(files[k::parts])} files)", flush=True)

    patience = float(os.environ.get("R4R_INTEGRITY_PATIENCE", "1200"))
    every = float(os.environ.get("R4R_INTEGRITY_POLL", "120"))
    if name(part) not in mountio.names(folder):
        scan(part)
    began = time.time()
    while True:
        missing = [k for k in range(parts) if name(k) not in mountio.names(folder)]
        if not missing:
            break
        if time.time() - began < patience:
            sleep(every * (0.75 + 0.5 * ((part * 7919) % 100) / 100))  # spread the listings
            continue
        # the next missing part after this one (parts spread over different ones)
        k = min(missing, key=lambda m: (m - part) % parts)
        scan(k)
    # joined one part at a time (each read through the API, `mountio.read_copy`)
    tables, errors, lengths = [], [], {}
    for k in range(parts):
        with mountio.read_copy(folder / name(k)) as local:
            table = pq.read_table(local)
        meta = table.schema.metadata or {}
        errors += json.loads(meta.get(b"r4r_scan_errors", b"[]"))
        for key, c, f, seconds, problem in json.loads(meta.get(b"r4r_video_durations", b"[]")):
            lengths[(key, int(c), int(f))] = (float(seconds), problem)
        tables.append(table.replace_schema_metadata(None))
    joined = pa.concat_tables(tables, promote_options="permissive")
    del tables
    return integrity.ScanResult(joined, errors), lengths


def _missing_files(target: Path, expected: list[Path]) -> list[str]:
    """The expected shard files not in `target`, and the `checks-`/`frozen-` files of present
    shards when other shards have one (an upload that lost them, hiw-500 of2-p1: their
    episodes would be exported with `r4r/valid` None)."""

    # `lexists`: a post's files are links made from the run's own listing (`jupiter/hf/job.py`),
    # checked without a stat through the mount each (realomni: 25,000 of them)
    missing = [p.name for p in expected if not os.path.lexists(p)]
    for kind in ("checks", "frozen"):
        if any(target.glob(f"{kind}-[0-9]*.parquet")):
            names = [p.name.replace("shard-", f"{kind}-") for p in expected if os.path.lexists(p)]
            missing += [n for n in names if not os.path.lexists(target / n)]
    return missing


def finalize(
    root: Path,
    target: Path,
    selection: list[int],
    size: int,
    steps: Steps,
    partial: bool = False,
) -> None:
    """Gather the shards' checks (`checks.parquet`, which `r4r merge` reads), frozen flags,
    one flag row per episode (`flags.parquet`) and the measured cost (`production.json`). Exits
    with an error naming the missing files when the run is not complete (a shard, or a shard's
    `checks-`/`frozen-` file while other shards have one), unless `partial`: then over the
    shards there are (their episodes only)."""

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from r4r.checks.episode import CheckConfig, episode_frozen, episode_sync
    from r4r.data.lerobot import _root
    from r4r.reconstruction import shard_path, shards

    from r4r.data.lerobot import _removed_already

    expected = [shard_path(target, k) for k in shards(selection, size)]
    gone = _removed_already(root)  # placeholders of the shards (`shard_members`): no records
    selection = [e for e in selection if e not in gone]
    missing = _missing_files(target, expected)
    if missing and not partial:
        # an error, so a `post` job stops here instead of exporting without the checks
        raise SystemExit(
            f"finalize: {len(missing)} files of {len(expected)} shards missing ({missing[:8]})"
        )
    if missing:
        absent = sum(not p.exists() for p in expected)
        expected = [p for p in expected if p.exists()]
        selection = [int(r["episode"]) for p in expected for r in read_summaries(expected)[p]]
        print(f"finalize (partial): {len(expected)} shards, {len(selection)} episodes; "
              f"{absent} shards missing, their episodes not produced ({missing[:8]})")  # fmt: skip
        if not expected:
            return
    # One check table, as `r4r check` writes it (sync, camera and frozen rows): `r4r merge`
    # reads it into `meta/r4r.json` and marks sync-flagged and frozen episodes not valid
    parts = sorted([*target.glob("checks-*.parquet"), *target.glob("frozen-*.parquet")])
    tables = merged_checks(target, parts)
    if tables is None:
        tables = [t for t in (pq.read_table(p) for p in parts) if t.num_rows]
    if tables:
        pq.write_table(pa.concat_tables(tables), target / "checks.parquet")
    checks: dict[int, list[dict]] = {}
    if (target / "checks.parquet").exists():
        for row in pq.read_table(target / "checks.parquet").to_pylist():
            checks.setdefault(int(row["episode"]), []).append(row)
    if steps.integrity and not (target / "integrity.parquet").exists():
        integrity_step(root, target, selection)
    from r4r.checks.masks import QaConfig, camera_verdicts, episode_flags

    qa_parts = sorted(target.glob("qa-[0-9]*.parquet"))
    qa_tables = [t for t in (pq.read_table(p) for p in qa_parts) if t.num_rows]
    qa: dict[int, tuple[float, bool]] = {}
    qa_rows: dict[int, list[dict]] = {}
    config = steps.qa.config() if steps.qa else QaConfig()
    from r4r.checks.masks import check_estimates, video_widths

    estimates: dict[int, dict[str, float]] = {}
    found_all = [r for found in checks.values() for r in found]
    for (e, c), v in check_estimates(found_all, video_widths(root)).items():
        estimates.setdefault(e, {})[c] = v
    if qa_tables:
        joined = pa.concat_tables(qa_tables)
        pq.write_table(joined, target / "qa.parquet")
        listed = joined.to_pylist()
        qa = episode_flags(listed, config)
        for row in listed:
            qa_rows.setdefault(int(row["episode"]), []).append(row)
    from r4r.checks.masks import risk_table

    risks = risk_table() if config.risk else None
    keying = _keying(root)
    flags, seconds, verdicts = [], [], []
    summaries = read_summaries(expected)
    for path in expected:
        for r in summaries[path]:
            number = int(r["episode"])
            setup = keying(number)
            found = checks.get(number) or []
            sync = [c for c in found if c["method"] != "frozen"]
            rho, flagged = episode_sync(sync, CheckConfig()) if sync else (float("nan"), None)
            corrections = r.get("corrections") or {}
            cross = r.get("crosshand") or {}
            flags.append(
                {
                    "episode": number,
                    "route": r.get("route", "failed"),
                    "error": r.get("error"),
                    "uncalibrated": ",".join(
                        n for n, v in (r.get("cameras") or {}).items() if v == "not calibrated"
                    ),
                    "fit_flagged": bool(r.get("flagged")),
                    "setup": setup[0],
                    "fallback": setup[1],
                    "sync_rho": None if not np.isfinite(rho) else round(float(rho), 3),
                    "sync_flagged": flagged,
                    "frozen": episode_frozen(found),
                    "qa_px": round(qa[number][0], 2) if number in qa else None,
                    "qa_flagged": qa[number][1] if number in qa else None,
                    "corrected": ",".join(
                        c
                        for c, v in corrections.items()
                        if isinstance(v, dict) and v.get("applied")
                    ),
                    "crosshand_split_px": cross.get("split_px"),
                    "crosshand_flagged": cross.get("flagged") if cross else None,
                }
            )
            seconds.append(float(r.get("seconds", 0.0)))
            # Per camera: ok / flagged (with the reasons) / unchecked / nan (`camera_verdicts`;
            # without the mask QA, only the episode-level rules can flag)
            judged = camera_verdicts(
                r,
                flags[-1],
                qa_rows.get(number, []),
                config,
                estimates.get(number, {}),
                risks,
                f"{root.parent.parent.name}/{root.name}",
            )
            flags[-1]["qa_cameras"] = ";".join(f"{c}={v['verdict']}" for c, v in judged.items())
            verdicts += [{"episode": number, "camera": c} | v for c, v in judged.items()]
    pq.write_table(pa.Table.from_pylist(flags), target / "flags.parquet")
    if verdicts:
        pq.write_table(pa.Table.from_pylist(verdicts), target / "verdicts.parquet")
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(SUMMARY_THREADS) as pool:  # a post's are links into the mount
        texts = list(pool.map(lambda p: p.read_text(), sorted(target.glob("produce-*-of-*.json"))))
    logs = [rec for text in texts for rec in json.loads(text)]
    done = sum(rec["episodes"] for rec in logs) or 1
    cpu = sum(s["cpu"] for rec in logs for s in rec["seconds"].values())
    wall = sum(s["wall"] for rec in logs for s in rec["seconds"].values())
    threads = max((int(rec.get("threads", 1)) for rec in logs), default=1)
    gpu = sum(s["gpu_wall"] for rec in logs for s in rec["seconds"].values())
    gpu_episodes = sum(
        float(s.get("episode_gpu_wall", 0.0)) for rec in logs for s in rec["seconds"].values()
    )
    onetime = sum(
        float(s.get("onetime_gpu_wall", 0.0)) for rec in logs for s in rec["seconds"].values()
    )
    by_step = {
        s: round(sum(rec["seconds"].get(s, {}).get("cpu", 0.0) for rec in logs) / done, 3)
        for s in STEPS
    }
    tables = _root(root).tables
    total = tables.total_episodes
    hours = tables.info.get("total_frames", 0) / tables.fps / 3600
    report = {
        "dataset": f"{root.parent.parent.name}/{root.name}",
        "episodes": len(flags),
        "of": total,
        "hours": round(hours, 4),
        "steps": _steps_json(steps),
        "routes": _count(f["route"] for f in flags),
        "failed": sum(f["error"] is not None for f in flags),
        "with_nan_camera": sum(bool(f["uncalibrated"]) for f in flags),
        "sync_flagged": sum(bool(f["sync_flagged"]) for f in flags),
        "frozen": sum(bool(f["frozen"]) for f in flags),
        "qa_scored": sum(f["qa_px"] is not None for f in flags),
        "qa_flagged": sum(bool(f["qa_flagged"]) for f in flags),
        "verdicts": _count(v["verdict"] for v in verdicts),
        "episodes_with_flagged_camera": sum(
            "=flagged" in str(f.get("qa_cameras", "")) for f in flags
        ),
        "corrected": sum(bool(f["corrected"]) for f in flags),
        "crosshand_flagged": sum(bool(f["crosshand_flagged"]) for f in flags),
        "fallback": sum(bool(f["fallback"]) for f in flags),
        "integrity": _integrity_counts(target),
        "cpu_s_per_episode": round(cpu / done, 3),
        "cpu_s_per_episode_by_step": by_step,
        # GPU steps' wall per episode, model loading included (an upper bound at small samples)
        "gpu_s_per_episode": round(gpu / done, 3),
        # the per-episode seconds the GPU steps print (no model loading)
        "gpu_s_per_episode_marginal": round(gpu_episodes / done, 3),
        "onetime_gpu_s": round(onetime, 1),
        "wall_s_per_episode_reconstruct": round(float(np.mean(seconds)) if seconds else 0.0, 3),
        "projected_cpu_h": round(cpu / done * total / 3600, 2),
        # wall of one process per episode (all steps, GPU waits included), at `threads` threads
        "wall_s_per_episode": round(wall / done, 3),
        "threads": threads,
        "projected_process_h": round(wall / done * total / 3600, 2),
        "projected_gpu_h": round(gpu / done * total / 3600, 3),
        "projected_gpu_h_marginal": round(gpu_episodes / done * total / 3600, 3),
    }
    (target / "production.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


def _keying(root: Path) -> Callable[[int], tuple[str, str]]:
    """Per episode: its setup keys (`station`, `station.<camera>` of the episodes table) and,
    when one of them has no block in the priors' `stations` or the table keys episodes but not
    this one, the fallback it took (dataset-level values: a new or unknown unit, an unassigned
    episode)."""

    import pyarrow.parquet as pq

    from r4r.data.lerobot import _root
    from r4r.data.priors import episode_table_path, load_episode_record

    stations = _root(root).priors.stations
    # Keys whose dataset-level values are the setup's own calibration, not a fallback: every
    # key when the priors hold no station blocks at all (the table's `station` is then a
    # record of the setup, e.g. simulator scenes with per-episode recorded cameras), or the
    # keys `priors/production.json` lists in `station_defaults` ("*": every key)
    defaults = steps_for(f"{root.parent.parent.name}/{root.name}").station_defaults
    path = episode_table_path(root)
    keyed = path.exists() and any(
        c == "station" or c.startswith("station.") for c in pq.read_schema(path).names
    )

    def of(number: int) -> tuple[str, str]:
        if not keyed:
            return "", ""
        record = load_episode_record(root, number)
        keys = {} if record is None else dict(record.camera_stations)
        if record is not None and record.station is not None:
            keys["*"] = record.station
        text = ",".join(f"{c}={k}" for c, k in sorted(keys.items()))
        if not stations or defaults == "*":
            return text, ""
        if not keys:
            return "", "unkeyed: dataset-level values"
        missing = sorted(
            f"{c}={k}" for c, k in keys.items() if k not in stations and k not in defaults
        )
        return text, "" if not missing else "no station block: " + ",".join(missing)

    return of


def _count(values: Iterator[str] | list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return out
