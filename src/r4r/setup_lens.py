"""Setup stage `lens_group` of `r4r produce`: which lens build each camera of an episode has,
from a few of its frames, written as that camera's setup key.

Some datasets mix camera builds without saying which episode has which: RealOmni 10K-H's DAS
grippers carry a wide fisheye (fx ~198 px at 512) or a narrower one (fx ~240 px), per hand,
interleaved over the episodes; the upstream recordings name the calibration of only ~75 % of
them (`priors/onboarding/umi.md`, 'RealOmni lens builds'). A build shows in every frame: where
the image circle cuts the corners, the size and place of the gripper's own fingers and palm.

Per episode and camera, `frames` frames spread over the episode (never the first or last) are
decoded, made grey, and reduced to three 64 × 48 thumbnails: their mean, median and maximum. A
linear classifier (standardised pixels, PCA, L2 logistic regression; `Classifier`) trained once
per dataset on episodes whose build is known gives the probability of the second build. With
`p ≥ gate` or `p ≤ 1 − gate` the camera's key `station.<camera>` is that build's name, else it
stays null (the camera has no focal and is written NaN: `--uncalibrated nan`). `lens_p.<camera>`
records the probability, so a later run does not classify the episode again. The builds' values
(focal, aspect, principal point, lens, mount) are `stations.<build>.cameras.<camera>` in the
priors.

    python -m r4r.setup_lens thumbs DATASET OUT.npz EPISODES.txt [--threads 8]
    python -m r4r.setup_lens train OUT_MODEL.npz LABELS.json THUMBS.npz [THUMBS.npz ...]

`thumbs` saves the thumbnails of the listed episodes (comma-separated) for every camera;
`train` fits the classifier on labelled thumbnails (LABELS.json: `[{"episode", "camera",
"class"}]`, two class names) and stores it with its 5-fold cross-validated errors.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from r4r.produce import SetupContext

SIZE = (64, 48)  # thumbnail width, height
FRAMES = 8
PROBABILITY = "lens_p."
STATION = "station."
BATCH = 500  # episodes classified between two writes of the episodes table


def thumbnails(root: Path, episode: int, cameras: list[str], frames: int = FRAMES) -> np.ndarray:
    """`[camera, 3, 48, 64]` float32: the grey mean, median and maximum of `frames` frames
    spread over the episode (module doc)."""

    import cv2

    from r4r.data.lerobot import _root, keyframes

    count = len(_root(root).tables.rows(episode, ["timestamp"])["timestamp"])
    picks = sorted(
        {min(count - 2, max(1, int(count * (i + 1) / (frames + 1)))) for i in range(frames)}
    )
    decoded = keyframes(root, episode, picks, cameras)
    out = np.zeros((len(cameras), 3, SIZE[1], SIZE[0]), np.float32)
    for c, name in enumerate(cameras):
        grey = decoded[name].float().mean(1).numpy()  # frames, H, W
        for k, image in enumerate((grey.mean(0), np.median(grey, 0), grey.max(0))):
            out[c, k] = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
    return out


@dataclass(slots=True)
class Classifier:
    """Standardise, project on `components` principal axes, logistic regression (module doc)."""

    classes: tuple[str, str]
    mean: np.ndarray
    scale: np.ndarray
    axes: np.ndarray  # pixels × components
    spread: np.ndarray  # per component
    weights: np.ndarray  # components + 1 (bias last)

    @staticmethod
    def features(thumbs: np.ndarray) -> np.ndarray:
        return thumbs.reshape(len(thumbs), -1).astype(np.float64) / 255.0

    @classmethod
    def fit(
        cls,
        thumbs: np.ndarray,
        labels: np.ndarray,
        classes: tuple[str, str],
        components: int = 40,
        strength: float = 10.0,
    ) -> Classifier:
        """Fitted on `thumbs` `[N, 3, 48, 64]` with `labels` 0 / 1 (`strength`: L2 weight)."""

        x = cls.features(thumbs)
        mean, scale = x.mean(0), x.std(0) + 1e-6
        z = (x - mean) / scale
        values, vectors = np.linalg.eigh(z @ z.T)  # N × N: cheaper than the pixels' SVD
        top = np.argsort(values)[::-1][:components]
        axes = z.T @ vectors[:, top] / np.sqrt(values[top])
        p = z @ axes
        spread = p.std(0) + 1e-9
        design = np.c_[p / spread, np.ones(len(p))]
        penalty = strength * np.eye(design.shape[1])
        penalty[-1, -1] = 0.0
        w = np.zeros(design.shape[1])
        for _ in range(50):  # Newton steps (IRLS)
            q = 1.0 / (1.0 + np.exp(-design @ w))
            gradient = design.T @ (q - labels) + penalty @ w
            hessian = design.T @ (design * (q * (1 - q))[:, None]) + penalty
            w -= np.linalg.solve(hessian, gradient)
        return cls(classes, mean, scale, axes, spread, w)

    def probability(self, thumbs: np.ndarray) -> np.ndarray:
        """The probability of `classes[1]` per thumbnail set."""

        p = ((self.features(thumbs) - self.mean) / self.scale) @ self.axes / self.spread
        return 1.0 / (1.0 + np.exp(-(np.c_[p, np.ones(len(p))] @ self.weights)))

    def save(self, path: Path, **extra: object) -> None:
        np.savez_compressed(
            path,
            classes=np.array(self.classes),
            mean=self.mean,
            scale=self.scale,
            axes=self.axes.astype(np.float32),
            spread=self.spread,
            weights=self.weights,
            extra=np.array(json.dumps(extra)),
        )

    @classmethod
    def load(cls, path: Path) -> Classifier:
        z = np.load(path)
        classes = tuple(str(c) for c in z["classes"])
        assert len(classes) == 2
        return cls(
            (classes[0], classes[1]), z["mean"], z["scale"], z["axes"], z["spread"], z["weights"]
        )


@dataclass(frozen=True, slots=True)
class Options:
    """The stage's options in `priors/production.json` (`{"stage": "lens_group", ...}`)."""

    model: str  # the classifier, relative to the priors directory
    cameras: tuple[str, ...] = ()
    gate: float = 0.7
    frames: int = FRAMES
    # Episodes classified per run at most (0: all)
    limit: int = 0
    note: str = ""


def produce_stage(context: SetupContext, options: dict[str, object]) -> None:
    """`r4r produce`'s entry (`SETUP_STAGES["lens_group"]`): this worker's episodes that have
    no recorded attempt."""

    from r4r.data.priors import PRIORS
    from r4r.produce import _locked

    o = Options(**{k: tuple(v) if k == "cameras" else v for k, v in options.items()})  # type: ignore[arg-type]
    model = Classifier.load(PRIORS / o.model)
    todo = untried(context.root, o.cameras, context.episodes)[: o.limit or None]
    print(f"setup lens_group {list(o.cameras)}: {len(todo)} episodes to classify")
    for start in range(0, len(todo), BATCH):
        batch = todo[start : start + BATCH]
        began = time.process_time()
        found = classify(context.root, batch, o, model, context.threads)
        from r4r.produce import stage_log

        with _locked(context.target / ".setup-lens.lock"):
            write(context.root, o, found)
            with stage_log(context.target, "setup-lens").open("a") as log:
                for row in found:
                    log.write(json.dumps(row) + "\n")
        counts: dict[str, int] = {}
        for row in found:
            for c in o.cameras:
                key = str(row["station"].get(c))
                counts[key] = counts.get(key, 0) + 1
        print(
            f"lens_group {start + len(batch)}/{len(todo)}: {counts} "
            f"({time.process_time() - began:.1f} CPU-s here)"
        )


def untried(root: Path, cameras: tuple[str, ...], episodes: tuple[int, ...]) -> list[int]:
    """`episodes` with no `lens_p.<camera>` value yet for some camera."""

    import pyarrow.parquet as pq

    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    if not path.exists():
        return list(episodes)
    table = pq.read_table(path)
    done: set[int] | None = None
    for c in cameras:
        column = PROBABILITY + c
        have = set()
        if column in table.column_names:
            have = {
                int(e)
                for e, cam, p in zip(
                    table["episode"].to_pylist(),
                    table["camera"].to_pylist(),
                    table[column].to_pylist(),
                    strict=True,
                )
                if cam == c and p is not None
            }
        done = have if done is None else done & have
    return [e for e in episodes if e not in (done or set())]


def _pool(threads: int) -> ProcessPoolExecutor:
    """Worker processes started fresh (`spawn`): a forked child of a process whose torch
    thread pool already ran fails ("Invalid thread pool"), as inside `r4r produce`."""

    import multiprocessing

    return ProcessPoolExecutor(max(1, threads), mp_context=multiprocessing.get_context("spawn"))


def _one(args: tuple[Path, int, tuple[str, ...], int]) -> tuple[int, np.ndarray | None, str]:
    import torch

    torch.set_num_threads(1)  # one process per thread of the stage
    root, episode, cameras, frames = args
    try:
        return episode, thumbnails(root, episode, list(cameras), frames), ""
    except Exception as error:  # one unreadable episode must not stop the others
        return episode, None, f"{type(error).__name__}: {error}"


def classify(
    root: Path, episodes: list[int], o: Options, model: Classifier, threads: int
) -> list[dict]:
    """Per episode: each camera's probability and build (None below the gate)."""

    rows = []
    jobs = [(root, e, o.cameras, o.frames) for e in episodes]
    with _pool(threads) as pool:
        for episode, thumbs, error in pool.map(_one, jobs):
            if thumbs is None:
                rows.append({"episode": episode, "error": error, "p": {}, "station": {}})
                continue
            p = model.probability(thumbs)
            station = {
                c: model.classes[1]
                if q >= o.gate
                else model.classes[0]
                if q <= 1 - o.gate
                else None
                for c, q in zip(o.cameras, p.tolist(), strict=True)
            }
            rows.append(
                {
                    "episode": episode,
                    "p": dict(zip(o.cameras, p.round(4).tolist(), strict=True)),
                    "station": station,
                }
            )
    return rows


def write(root: Path, o: Options, found: list[dict]) -> None:
    """The classified episodes into the episodes table: one row per (episode, camera) added
    where missing, `station.<camera>` and `lens_p.<camera>` on every row of the episode. An
    episode that failed to decode is left out (untried: the next run tries it again)."""

    found = [r for r in found if "error" not in r]
    if not found:
        return

    import pyarrow as pa
    import pyarrow.parquet as pq

    from r4r.data.priors import episode_table_path

    path = episode_table_path(root)
    table = pq.read_table(path) if path.exists() else None
    have = set()
    if table is not None:
        have = set(zip(table["episode"].to_pylist(), table["camera"].to_pylist(), strict=True))
    new = [(r["episode"], c) for r in found for c in o.cameras if (r["episode"], c) not in have]
    if new:
        added = pa.table(
            {
                "episode": pa.array([e for e, _ in new], pa.int64()),
                "camera": pa.array([c for _, c in new], pa.string()),
                **{k: pa.array([None] * len(new), pa.float64()) for k in ("fx", "fy", "cx", "cy")},
            }
        )
        table = (
            added if table is None else pa.concat_tables([table, added], promote_options="default")
        )
    assert table is not None
    by_episode = {r["episode"]: r for r in found}
    numbers = table["episode"].to_pylist()
    for c in o.cameras:
        for column, kind, value in (
            (STATION + c, pa.string(), lambda r, c=c: r["station"].get(c)),
            (PROBABILITY + c, pa.float64(), lambda r, c=c: r["p"][c]),
        ):
            old = (
                table[column].to_pylist() if column in table.column_names else [None] * len(numbers)
            )
            values = [
                value(by_episode[e]) if e in by_episode else v
                for e, v in zip(numbers, old, strict=True)
            ]
            array = pa.array(values, kind)
            if column in table.column_names:
                table = table.set_column(table.column_names.index(column), column, array)
            else:
                table = table.append_column(column, array)
    table = table.sort_by([("episode", "ascending"), ("camera", "ascending")])
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)


def _thumbs_main(dataset: str, out: Path, listing: Path, threads: int) -> None:
    from r4r.cli import dataset_root
    from r4r.data.lerobot import _root

    root = dataset_root(dataset)
    cameras = tuple(sorted(_root(root).priors.cameras))
    episodes = [int(x) for x in listing.read_text().replace("\n", ",").split(",") if x.strip()]
    saved, seconds = {}, []
    began = time.perf_counter()
    with _pool(threads) as pool:
        for episode, thumbs, error in pool.map(
            _one, [(root, e, cameras, FRAMES) for e in episodes]
        ):
            if thumbs is None:
                print(f"episode {episode}: {error}")
                continue
            for c, name in enumerate(cameras):
                saved[f"{episode}_{name}"] = thumbs[c]
    seconds = (time.perf_counter() - began) * threads / max(1, len(episodes))
    np.savez_compressed(out, **saved)
    print(
        f"{len(saved)} thumbnails -> {out} (~{seconds:.2f} CPU-s per episode at {threads} threads)"
    )


def _train_main(out: Path, labels_path: Path, thumbs_paths: list[Path]) -> None:
    thumbs: dict[tuple[int, str], np.ndarray] = {}
    for p in thumbs_paths:
        z = np.load(p)
        for k in z.files:
            episode, _, camera = k.partition("_")
            thumbs[int(episode), camera] = z[k]
    labels = json.loads(labels_path.read_text())
    classes = tuple(sorted({str(r["class"]) for r in labels}))
    assert len(classes) == 2, classes
    rows = [r for r in labels if (int(r["episode"]), r["camera"]) in thumbs]
    x = np.stack([thumbs[int(r["episode"]), r["camera"]] for r in rows])
    y = np.array([classes.index(str(r["class"])) for r in rows], float)
    episodes = np.array([int(r["episode"]) for r in rows])
    fold = np.random.default_rng(0).integers(0, 5, episodes.max() + 1)[episodes]
    p = np.zeros(len(rows))
    for k in range(5):
        model = Classifier.fit(x[fold != k], y[fold != k], (classes[0], classes[1]))
        p[fold == k] = model.probability(x[fold == k])
    wrong = (p > 0.5) != (y > 0.5)
    report: dict[str, object] = {
        "labelled": len(rows),
        "classes": classes,
        "share": float(y.mean()),
        "cv_wrong": int(wrong.sum()),
    }
    for gate in (0.6, 0.7, 0.8, 0.9):
        kept = np.maximum(p, 1 - p) >= gate
        report[f"gate_{gate}"] = {
            "kept": round(float(kept.mean()), 4),
            "wrong": int((wrong & kept).sum()),
        }
    Classifier.fit(x, y, (classes[0], classes[1])).save(out, **report)
    print(json.dumps(report))


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "thumbs":
        threads = int(args[args.index("--threads") + 1]) if "--threads" in args else 8
        _thumbs_main(args[0], Path(args[1]), Path(args[2]), threads)
    elif command == "train":
        _train_main(Path(args[0]), Path(args[1]), [Path(a) for a in args[2:]])
    else:
        raise SystemExit(__doc__)
