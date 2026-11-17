"""`r4r correct --workers N`: CPU worker processes with one GPU feature server.

Per episode `r4r correct` decodes ~12 frames per view, runs DINO and a part classifier on them,
then paints the robot's body maps, aligns them and solves the correction (`r4r.checks.parts` for
a camera rotation, `r4r.checks.arms` for a shift of the other arm in a wrist view). Only the
DINO pass needs the GPU, and it is ~1 % of the time: on G1 top_head the body maps alone are ~70 %
of the CPU work. Here `N` worker processes load the episodes, decode the frames, send them to the
parent and do everything else; the parent batches the waiting frames of the same camera into one
DINO pass (`parts.batch_probabilities`, with that camera's classifier) and sends back the class
probability maps. A worker decodes its next episode while its current one is on the GPU.
"""

from __future__ import annotations

import queue
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    import multiprocessing as mp

    from r4r.checks.arms import ArmConfig
    from r4r.checks.parts import PartModel, PartsConfig

DONE = "done"


@dataclass(frozen=True, slots=True)
class Task:
    """One correction per episode: a camera rotation (`arm` None) or the shift of `arm` (its
    end effector `effector` in the scene's effectors, its bodies `bodies`) seen by `camera`."""

    camera: str
    arm: str | None = None
    effector: int = 0
    bodies: frozenset[int] = frozenset()
    own: str | None = None  # the camera's own arm (`rotate` mode)

    @property
    def key(self) -> str:
        return self.camera if self.arm is None else f"{self.camera}:{self.arm}"


def worker(
    index: int,
    dataset: str,
    tasks: list[Task],
    config: PartsConfig,
    arms: ArmConfig,
    models: dict[str, PartModel],
    names: tuple[str, ...],
    jobs: list[tuple[str, list[int]]],
    requests: mp.Queue,
    replies: mp.Queue,
    results: mp.Queue,
) -> None:
    """Corrections of `jobs` (shard path, episodes), the GPU part sent to the parent."""

    from r4r.checks.scene import scenes_from_shard
    from r4r.cli import dataset_root
    from r4r.data.lerobot import keyframes
    from r4r.reconstruction import limit_threads

    limit_threads()
    root = dataset_root(dataset)
    pending = None
    received: dict[tuple[int, str], np.ndarray] = {}

    def reply(episode: int, key: str) -> torch.Tensor:
        while (episode, key) not in received:
            e, k, prob = replies.get()
            received[(e, k)] = prob
        return torch.from_numpy(received.pop((episode, key)))

    def finish(item: tuple) -> None:
        shard, scene, sent, done, began = item
        for task, steps in sent:
            prob = reply(scene.episode, task.key)
            done[task.key] = solved(task, scene, steps, prob, config, arms, models, names)
        results.put((shard, scene.episode, done, time.perf_counter() - began))

    for shard, episodes in jobs:
        for scene in scenes_from_shard(Path(shard), set(episodes), dataset):
            began = time.perf_counter()
            sent, done = [], {}
            for task in tasks:
                steps = steps_of(task, scene, config)
                if isinstance(steps, str):
                    done[task.key] = skipped(task, steps)
                    continue
                wanted = [int(scene.frames[t]) for t in steps]
                images = keyframes(root, scene.episode, wanted, [task.camera])[task.camera]
                requests.put((index, scene.episode, task.key, task.camera, images.numpy()))
                sent.append((task, steps))
            if pending is not None:
                finish(pending)
            pending = (shard, scene, sent, done, began)
    if pending is not None:
        finish(pending)
    results.put((DONE, index, None, 0.0))


def steps_of(task: Task, scene: object, config: PartsConfig) -> list[int] | str:
    """The task's timesteps (`parts.view_steps`), or why there are none."""

    from r4r.checks import parts

    view = scene.views.get(task.camera)
    if view is None or scene.effectors is None:
        return "camera or end effector missing"
    points = scene.effectors if task.arm is None else scene.effectors[:, [task.effector]]
    steps = parts.view_steps(scene, view, points, config)
    return steps if len(steps) >= config.min_frames else "end effector not in view"


def skipped(task: Task, why: str) -> object:
    """The identity correction of a task that could not be solved."""

    from r4r.checks import parts
    from r4r.checks.arms import ArmShift

    if task.arm is None:
        return parts.Correction(np.eye(4), 0.0, 0, 0, False, why)
    return ArmShift(task.camera, task.arm, np.zeros(3), 0, 0, 0.0, False, why)


def solved(
    task: Task,
    scene: object,
    steps: list[int],
    prob: torch.Tensor,
    config: PartsConfig,
    arms: ArmConfig,
    models: dict[str, PartModel],
    names: tuple[str, ...],
) -> object:
    """The task's correction from its probability maps."""

    from r4r.checks import parts
    from r4r.checks.arms import arm_rotation, arm_shift

    model = models[task.camera]
    if task.arm is None:
        return parts.correct_from_probabilities(
            scene, scene.views[task.camera], steps, prob, model, names, config
        )
    bodies = set(task.bodies)
    if arms.mode == "rotate":
        return arm_rotation(
            scene, task.camera, task.arm, task.own, steps, prob, model, names, bodies, config, arms
        )
    return arm_shift(scene, task.camera, task.arm, steps, prob, model, names, bodies, config, arms)


def run(
    dataset: str,
    tasks: list[Task],
    config: PartsConfig,
    arms: ArmConfig,
    models: dict[str, PartModel],
    names: tuple[str, ...],
    jobs: list[tuple[str, list[int]]],
    workers: int,
    batch: int,
    device: str,
) -> tuple[dict[tuple[str, int], tuple[dict[str, object], float]], dict[str, float]]:
    """Per (shard, episode) the results by task key with the worker seconds, and the GPU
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
                tasks,
                config,
                arms,
                models,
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
    on_device = {
        c: parts.PartModel(m.weight.to(device), m.bias.to(device), m.bodies, m.episodes)
        for c, m in models.items()
    }
    # Load the model and warm the kernels up outside the GPU timing
    first = next(iter(on_device.values()))
    parts.batch_probabilities(
        [torch.zeros(2, 3, 384, 512, dtype=torch.uint8)], first, config, device
    )
    found: dict[tuple[str, int], tuple[dict[str, object], float]] = {}
    stats = {"gpu_s": 0.0, "launches": 0.0, "episodes_per_launch": 0.0}
    held: list[tuple] = []
    alive = workers
    while alive:
        held += _waiting(requests, batch)
        if held:
            camera = held[0][3]
            group = [r for r in held if r[3] == camera]
            held = [r for r in held if r[3] != camera]
            _serve(group, replies, on_device[camera], config, device, stats)
        alive -= _drained(results, found)
    for p in procs:
        p.join()
    if stats["launches"]:
        stats["episodes_per_launch"] /= stats["launches"]
    return found, stats


def _waiting(requests: mp.Queue, batch: int) -> list[tuple]:
    """The views waiting for the GPU: the first, then more for up to 0.2 s (`batch` at most)."""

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
    waiting: list[tuple],
    replies: list[mp.Queue],
    model: PartModel,
    config: PartsConfig,
    device: str,
    stats: dict[str, float],
) -> None:
    """One DINO pass over waiting views of one camera; each worker gets its probability maps."""

    from r4r.checks import parts

    cuda = device.startswith("cuda")
    if cuda:
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
    probs = parts.batch_probabilities(
        [torch.from_numpy(r[4]) for r in waiting], model, config, device
    )
    if cuda:
        stop.record()
        torch.cuda.synchronize()
        stats["gpu_s"] += start.elapsed_time(stop) / 1000
    stats["launches"] += 1
    stats["episodes_per_launch"] += len(waiting)
    for (w, episode, key, _, _), prob in zip(waiting, probs, strict=True):
        replies[w].put((episode, key, prob.numpy()))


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
