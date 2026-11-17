"""`r4r correct --workers N`: CPU worker processes with one GPU feature server.

Per episode `r4r correct` decodes ~12 frames, runs DINO and the part classifier on them, then
paints the robot's body maps, aligns them and refines the rotation (`r4r.checks.parts`). Only
the DINO pass needs the GPU, and it is ~1 % of the time: on G1 top_head the body maps alone are
~70 % of the CPU work. Here `N` worker processes load the episodes, decode the frames, send them
to the parent and do everything else; the parent batches the frames of the waiting episodes into
one DINO pass (`parts.batch_probabilities`) and sends back the class probability maps. A worker
decodes its next episode while its current one is on the GPU.
"""

from __future__ import annotations

import queue
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    import multiprocessing as mp

    from r4r.checks.parts import Correction, PartModel, PartsConfig

DONE = "done"


def worker(
    index: int,
    dataset: str,
    camera: str,
    config: PartsConfig,
    model: PartModel,
    names: tuple[str, ...],
    jobs: list[tuple[str, list[int]]],
    requests: mp.Queue,
    replies: mp.Queue,
    results: mp.Queue,
) -> None:
    """Corrections of `jobs` (shard path, episodes), the GPU part sent to the parent."""

    from r4r.checks import parts
    from r4r.checks.scene import scenes_from_shard
    from r4r.cli import dataset_root
    from r4r.data.lerobot import keyframes
    from r4r.reconstruction import limit_threads

    limit_threads()
    root = dataset_root(dataset)
    pending = None

    def finish(item: tuple) -> None:
        shard, scene, steps, began = item
        prob = torch.from_numpy(replies.get())
        result = parts.correct_from_probabilities(
            scene, scene.views[camera], steps, prob, model, names, config
        )
        results.put((shard, scene.episode, result, time.perf_counter() - began))

    for shard, episodes in jobs:
        for scene in scenes_from_shard(Path(shard), set(episodes), dataset):
            began = time.perf_counter()
            view = scene.views.get(camera)
            steps = (
                []
                if view is None or scene.effectors is None
                else parts.view_steps(scene, view, scene.effectors, config)
            )
            if len(steps) < config.min_frames:
                identity = parts.Correction(np.eye(4), 0.0, 0, 0, False, "end effector not in view")
                results.put((shard, scene.episode, identity, time.perf_counter() - began))
                continue
            wanted = [int(scene.frames[t]) for t in steps]
            images = keyframes(root, scene.episode, wanted, [camera])[camera]
            requests.put((index, images.numpy()))
            if pending is not None:
                finish(pending)
            pending = (shard, scene, steps, began)
    if pending is not None:
        finish(pending)
    results.put((DONE, index, None, 0.0))


def run(
    dataset: str,
    camera: str,
    config: PartsConfig,
    model: PartModel,
    names: tuple[str, ...],
    jobs: list[tuple[str, list[int]]],
    workers: int,
    batch: int,
    device: str,
) -> tuple[dict[tuple[str, int], tuple[Correction, float]], dict[str, float]]:
    """Corrections by (shard, episode) with each episode's worker seconds, and the GPU
    figures (`gpu_s`: time the DINO passes kept the GPU busy, CUDA events; `launches`)."""

    import multiprocessing

    from r4r.checks import parts

    context = multiprocessing.get_context("spawn")
    requests, results = context.Queue(), context.Queue()
    replies = [context.Queue() for _ in range(workers)]
    split: list[list[tuple[str, list[int]]]] = [[] for _ in range(workers)]
    for shard, episodes in jobs:
        for w in range(workers):
            if part := episodes[w::workers]:
                split[w].append((shard, part))
    procs = [
        context.Process(
            target=worker,
            args=(
                w,
                dataset,
                camera,
                config,
                model,
                names,
                split[w],
                requests,
                replies[w],
                results,
            ),
        )
        for w in range(workers)
    ]
    for p in procs:
        p.start()
    gpu_model = parts.PartModel(
        model.weight.to(device), model.bias.to(device), model.bodies, model.episodes
    )
    # Load the model and warm the kernels up outside the GPU timing
    parts.batch_probabilities(
        [torch.zeros(2, 3, 384, 512, dtype=torch.uint8)], gpu_model, config, device
    )
    found: dict[tuple[str, int], tuple[Correction, float]] = {}
    stats = {"gpu_s": 0.0, "launches": 0.0, "episodes_per_launch": 0.0}
    alive = workers
    while alive:
        waiting = _waiting(requests, batch)
        if waiting:
            _serve(waiting, replies, gpu_model, config, device, stats)
        alive -= _drained(results, found)
    for p in procs:
        p.join()
    if stats["launches"]:
        stats["episodes_per_launch"] /= stats["launches"]
    return found, stats


def _waiting(requests: mp.Queue, batch: int) -> list[tuple[int, np.ndarray]]:
    """The episodes waiting for the GPU: the first, then more for up to 0.2 s (`batch` at most)."""

    try:
        waiting = [requests.get(timeout=0.05)]
    except queue.Empty:
        return []
    deadline = time.perf_counter() + 0.2
    while len(waiting) < batch and time.perf_counter() < deadline:
        try:
            waiting.append(requests.get(timeout=0.01))
        except queue.Empty:
            continue
    return waiting


def _serve(
    waiting: list[tuple[int, np.ndarray]],
    replies: list[mp.Queue],
    model: PartModel,
    config: PartsConfig,
    device: str,
    stats: dict[str, float],
) -> None:
    """One DINO pass over the waiting episodes' frames; each worker gets its probability maps."""

    from r4r.checks import parts

    cuda = device.startswith("cuda")
    if cuda:
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
    probs = parts.batch_probabilities(
        [torch.from_numpy(images) for _, images in waiting], model, config, device
    )
    if cuda:
        stop.record()
        torch.cuda.synchronize()
        stats["gpu_s"] += start.elapsed_time(stop) / 1000
    stats["launches"] += 1
    stats["episodes_per_launch"] += len(waiting)
    for (w, _), prob in zip(waiting, probs, strict=True):
        replies[w].put(prob.numpy())


def _drained(results: mp.Queue, found: dict) -> int:
    """The finished episodes moved into `found`; returns how many workers are done."""

    done = 0
    while True:
        try:
            shard, episode, result, seconds = results.get_nowait()
        except queue.Empty:
            return done
        if shard == DONE:
            done += 1
        else:
            found[(shard, episode)] = (result, seconds)
