"""Self-calibration of a pinhole K from published 3D camera-frame hands and MediaPipe 2D detections.

For roots whose publisher gives hand joints in the camera frame but no intrinsics (Human-1M
22310db8-mono, dc2746cb, d0d4ed55), or whose intrinsics disagree with the video (ee4c2f1e), the
publisher's own 3D hands and an independent 2D hand detector give the lens: `u = fx · x/z + cx`
is linear in `fx, cx` (and `v` in `fy, cy`).

Steps (`collect`, then `fit`):

1. per episode, inner frames only (`verify.inner_frames`, never the first or last frame): decode,
   detect hands (MediaPipe), keep the published valid hands;
2. pair each published hand with a detection: start from a guess K (`f = W/2`, centred), match
   (nearest median joint distance below a fraction of the width), fit, re-match with the fitted
   K and a tighter gate, three rounds;
3. fit robustly (pairs whose hand error exceeds 3× the median are dropped and the fit repeated):
   `square` (one focal, `cx cy`), `free` (`fx fy cx cy`) and `radial` (`free` + OpenCV `k1`, LM).

`stability` sums up per-episode fits against the pooled one: the spread of each parameter and the
error of the pooled K on each episode (held out: the pooled fit of the other episodes).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from r4r.ego import source, verify
from r4r.ego.lens import Lens, _levenberg_marquardt

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from r4r.ego.episode import EgoEpisode

LOG = logging.getLogger(__name__)
# Matching gates (fraction of the width) of the three rounds: guess K, then fitted K
GATES = (0.25, 0.12, 0.08)
TRIM = 3.0  # drop hands whose median error exceeds TRIM × the median hand error
MIN_JOINTS = 15  # a matched hand needs this many finite joint pairs
MODELS = ("square", "free", "radial")


@dataclass(frozen=True, slots=True)
class Samples:
    """Paired published hands [N, 21, 3] (camera frame) and detected hands [N, 21, 2] (pixels)."""

    points: np.ndarray
    pixels: np.ndarray
    episode: np.ndarray  # [N] episode index of each pair
    frame: np.ndarray  # [N]


def guess(width: int, height: int) -> Lens:
    """The starting pinhole: `f = W / 2`, centred."""
    return Lens(
        model="pinhole",
        fx=width / 2,
        fy=width / 2,
        cx=(width - 1) / 2,
        cy=(height - 1) / 2,
        coeffs=(0.0, 0.0, 0.0),
        width=width,
        height=height,
    )


def pair(
    lens: Lens,
    hands: np.ndarray,
    detections: Sequence[np.ndarray],
    gate: float,
    episodes: np.ndarray,
    frames: np.ndarray,
) -> Samples:
    """Published hands [F, 2, 21, 3] matched to detections under `lens` (gate: share of W)."""
    points, pixels, eps, fs = [], [], [], []
    for f, (h, d) in enumerate(zip(hands, detections, strict=True)):
        if len(d) == 0:
            continue
        projected = verify.project_hands(lens, h)
        distance = np.linalg.norm(projected[:, None] - d[None], axis=-1)  # [2, n, 21]
        median = np.full(distance.shape[:2], np.inf)
        some = np.isfinite(distance).sum(-1) >= MIN_JOINTS
        median[some] = np.nanmedian(distance[some], -1)
        used: set[int] = set()
        for side in np.argsort(median.min(1)):
            best = int(np.argmin(median[side]))
            if median[side, best] < gate * lens.width and best not in used:
                used.add(best)
                points.append(h[side])
                pixels.append(d[best])
                eps.append(episodes[f])
                fs.append(frames[f])
    if not points:
        return Samples(
            np.zeros((0, 21, 3)), np.zeros((0, 21, 2)), np.zeros(0, int), np.zeros(0, int)
        )
    return Samples(np.stack(points), np.stack(pixels), np.array(eps), np.array(fs))


def _linear(points: np.ndarray, pixels: np.ndarray, square: bool) -> np.ndarray:
    """Least-squares pinhole `fx fy cx cy` of joint pairs [M, 3] / [M, 2] (one focal: `square`)."""
    a, b = points[:, 0] / points[:, 2], points[:, 1] / points[:, 2]
    one, zero = np.ones(len(a)), np.zeros(len(a))
    if square:
        design = np.concatenate([np.stack([a, one, zero], 1), np.stack([b, zero, one], 1)], 0)
        solution, *_ = np.linalg.lstsq(
            design, np.concatenate([pixels[:, 0], pixels[:, 1]]), rcond=None
        )
        f, cx, cy = solution
        return np.array([f, f, cx, cy])
    sx, *_ = np.linalg.lstsq(np.stack([a, one], 1), pixels[:, 0], rcond=None)
    sy, *_ = np.linalg.lstsq(np.stack([b, one], 1), pixels[:, 1], rcond=None)
    return np.array([sx[0], sy[0], sx[1], sy[1]])


def _flat(samples: Samples, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Finite joint pairs [M, 3], [M, 2] of the kept hands, in front of the camera."""
    p = samples.points[keep].reshape(-1, 3)
    q = samples.pixels[keep].reshape(-1, 2)
    ok = np.isfinite(p).all(-1) & np.isfinite(q).all(-1) & (p[:, 2] > 0.05)
    return p[ok], q[ok]


def lens_from(vector: np.ndarray, width: int, height: int) -> Lens:
    """A pinhole of `[fx fy cx cy (k1)]`."""
    k1 = float(vector[4]) if len(vector) > 4 else 0.0
    fx, fy, cx, cy = (float(v) for v in vector[:4])
    return Lens(
        model="pinhole",
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        coeffs=(k1, 0.0, 0.0),
        width=width,
        height=height,
    )


def hand_errors(lens: Lens, samples: Samples) -> np.ndarray:
    """Per-joint pixel errors [N, 21] of the paired hands under `lens`."""
    projected = verify.project_hands(lens, samples.points)
    return np.linalg.norm(projected - samples.pixels, axis=-1)


def fit(samples: Samples, model: str, width: int, height: int) -> tuple[Lens, np.ndarray]:
    """Robust `model` fit (`square` | `free` | `radial`) and the kept-hand mask [N]."""
    keep = np.ones(len(samples.points), bool)
    lens = guess(width, height)
    for _ in range(4):
        p, q = _flat(samples, keep)
        vector = _linear(p, q, square=model == "square")
        if model == "radial":
            start = np.append(vector, 0.0)

            def residual(v: np.ndarray, p: np.ndarray = p, q: np.ndarray = q) -> np.ndarray:
                uv, _ = lens_from(v, width, height).project(p)
                return (uv - q).ravel()

            vector = _levenberg_marquardt(residual, start)
        lens = lens_from(vector, width, height)
        per_hand = np.nanmedian(hand_errors(lens, samples), -1)
        new = per_hand < TRIM * np.nanmedian(per_hand)
        if (new == keep).all():
            break
        keep = new
    return lens, keep


def calibrate(
    hands: np.ndarray,
    detections: Sequence[np.ndarray],
    episodes: np.ndarray,
    frames: np.ndarray,
    width: int,
    height: int,
    start: Lens | None = None,
) -> tuple[Samples, dict[str, Lens], np.ndarray]:
    """Pair (three rounds) and fit every model; samples, lenses and the `square` kept mask."""
    lens = start or guess(width, height)
    samples = pair(lens, hands, detections, GATES[0], episodes, frames)
    for gate in GATES[1:]:
        if len(samples.points) < 4:
            break
        lens, _ = fit(samples, "square", width, height)
        samples = pair(lens, hands, detections, gate, episodes, frames)
    lenses = {}
    keep = np.zeros(len(samples.points), bool)
    if len(samples.points) >= 4:
        for model in MODELS:
            lenses[model], kept = fit(samples, model, width, height)
            if model == "square":
                keep = kept
    return samples, lenses, keep


def summary(lens: Lens, samples: Samples) -> dict:
    """K and the per-joint error (median, p95 over every paired joint, delivered pixels)."""
    errors = hand_errors(lens, samples)
    v = errors[np.isfinite(errors)]
    return {
        "K": [round(x, 3) for x in (lens.fx, lens.fy, lens.cx, lens.cy)],
        "k1": round(lens.coeffs[0], 5),
        "hfov_deg": round(lens.fov_deg()["h"], 2),
        "median_px": float(np.median(v)) if len(v) else float("nan"),
        "p95_px": float(np.percentile(v, 95)) if len(v) else float("nan"),
        "hands": len(samples.points),
    }


def stability(
    hands: dict[int, np.ndarray],
    detections: dict[int, list[np.ndarray]],
    frames: dict[int, np.ndarray],
    width: int,
    height: int,
) -> dict:
    """Pooled and per-episode fits, parameter spread, each episode under the others' pooled K."""
    order = sorted(hands)

    def stack(chosen: Sequence[int]) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
        h = np.concatenate([hands[e] for e in chosen])
        d = [x for e in chosen for x in detections[e]]
        eps = np.concatenate([np.full(len(hands[e]), e) for e in chosen])
        fs = np.concatenate([frames[e] for e in chosen])
        return h, d, eps, fs

    pooled_samples, pooled, _ = calibrate(*stack(order), width, height)
    out: dict = {"pooled": {m: summary(lens, pooled_samples) for m, lens in pooled.items()}}
    per_episode, held_out = {}, {}
    for e in order:
        samples, lenses, _ = calibrate(*stack([e]), width, height, start=pooled.get("square"))
        if lenses:
            per_episode[e] = {m: summary(lens, samples) for m, lens in lenses.items()}
        others = [o for o in order if o != e]
        if len(others) >= 2:
            _, rest, _ = calibrate(*stack(others), width, height)
            h, d, eps, fs = stack([e])
            mine = pair(rest["square"], h, d, GATES[-1], eps, fs) if rest else None
            if mine is not None and len(mine.points):
                held_out[e] = {m: summary(lens, mine) for m, lens in rest.items()}
    out["per_episode"] = per_episode
    out["held_out"] = held_out
    for model in MODELS:
        ks = np.array([v[model]["K"] for v in per_episode.values() if model in v])
        if len(ks) >= 2:
            out.setdefault("spread", {})[model] = {
                "std": ks.std(0).round(3).tolist(),
                "min": ks.min(0).round(3).tolist(),
                "max": ks.max(0).round(3).tolist(),
            }
    return out


def collect(
    root: source.Root,
    episodes: Sequence[int],
    load: Callable[[source.Root, int], EgoEpisode],
    detector: Callable[[np.ndarray], np.ndarray],
    count: int,
    cache: Path,
    key: str | None = None,
) -> tuple[dict, dict, dict, tuple[int, int]]:
    """Hands, detections and frames per episode (cached as npz under `cache`), and the raster."""
    hands, detections, frames = {}, {}, {}
    size = (0, 0)
    for e in episodes:
        path = cache / f"{root.root.split('/')[-1]}__ep{e}__{key or 'main'}.npz"
        if path.exists():
            z = np.load(path, allow_pickle=True)
            hands[e], frames[e] = z["hands"], z["frames"]
            detections[e] = list(z["detections"])
            size = tuple(int(v) for v in z["size"])
            continue
        episode = load(root, e)
        camera = (
            episode.cameras[0] if key is None else next(c for c in episode.cameras if c.key == key)
        )
        chosen = np.array(verify.inner_frames(episode.length, count))
        images = source.frames(root, e, camera.key, chosen.tolist())
        joints = episode.hands.joints[chosen]
        if camera.head_from_camera is not None and key is not None:
            from r4r.ego.frames import apply, invert

            joints = apply(invert(camera.head_from_camera), joints)
        hands[e], frames[e] = joints, chosen
        detections[e] = [detector(i) for i in images]
        size = (camera.lens.width, camera.lens.height)
        cache.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            hands=joints,
            frames=chosen,
            detections=_objects(detections[e]),
            size=np.array(size),
        )
        LOG.info(
            "%s ep %d: %d frames, %d detections",
            root.root,
            e,
            len(chosen),
            sum(len(d) for d in detections[e]),
        )
    return hands, detections, frames, size


def _objects(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """A 1-D object array holding `arrays` (ragged)."""
    out = np.empty(len(arrays), object)
    for i, a in enumerate(arrays):
        out[i] = a
    return out


def main(repo: str, root: str, revision: str, count: int, key: str | None = None) -> dict:
    """Self-calibrate a Human-1M root on `count` spread episodes; JSON next to the samples."""
    import json

    from r4r.ego.adapters import human1m
    from r4r.ego.samples import DETECTOR_PATH, EGO

    where = source.Root(repo=repo, root=root, revision=revision)
    total = source.episode_count(where)
    episodes = np.linspace(0, total - 1, count + 2)[1:-1].round().astype(int).tolist()
    detector = verify.HandDetector(DETECTOR_PATH)
    hands, detections, frames, size = collect(
        where, episodes, human1m.load, detector, 40, EGO / "tmp" / "selfcal-cache", key
    )
    detector.close()
    out = stability(hands, detections, frames, *size) | {"episodes": episodes}
    name = root.split("/")[-1] + (f"__{key}" if key else "")
    path = EGO / "samples" / "human-1m-100k-self" / f"selfcal__{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=str))
    return out


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    main(*sys.argv[1:4], int(sys.argv[4]), *(sys.argv[5:6] or [None]))
