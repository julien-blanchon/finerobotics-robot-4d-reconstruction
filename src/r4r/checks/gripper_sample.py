"""The wrist-view gripper check on a sample of a dataset's episodes (decided 2026-11-19: the full
pass costs ~$130-240, `docs/production.md`): which episodes, the sidecar that marks a check's
tables as a sample, and the per-dataset summary the export publishes instead of per-episode
columns.

Sidecar `gripper_view-<job>.json` next to `gripper_view-<job>.parquet` (the HF runner writes
both): `{"sample_rate", "seed", "episodes", "frames", "size", "limit"}`; `sample_rate` 1 (or no
sidecar) is a full pass, whose verdicts are published per episode (`r4r/ee/<arm>/gripper_view`).
A sample's verdicts are published only as `meta/info.json` `r4r.gripper_view` (`summary`).
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

VERDICTS = ("ok", "mismatch", "unreadable")
# Known limits of the check by dataset (prefix of `family/name`), published with the summary
# (mismatch crops judged by eye, 2026-11-19: `docs/production.md`, the gripper check)
EDGE = (
    "jaws at the wrist image's edges, 'robotic claw' fallback segments the gripper body or the"
    " held object: mismatch overstated"
)
LIMITS = {
    "agibot-world/g2-cohort-": "OmniPicker open-end silhouette limit: mismatch overstated",
    "axis/sim-panda-cohort-01": "fingertips only at the wrist image's lower edge, 'robotic claw'"
    " fallback segments the held object: mismatch overstated",
    "molmobot/franka-15.15": "'robotic claw' fallback segments the whole gripper, drawn jaws"
    " offset from the visible ones (wrist mount or jaw model): mismatch overstated",
    "interndata-a1-sim/arx-lift-2": EDGE,
    "interndata-a1-sim/agilex-split-aloha": EDGE,
    "interndata-a1-sim/genie-1": EDGE,
    "interndata-a1-sim/franka-b090d20bcf": EDGE,
}


def sample_episodes(
    numbers: list[int], rate: float, least: int, seed: int, most: int = 0
) -> list[int]:
    """`rate` of `numbers` drawn at random (`seed`), at least `least` (all when fewer) and at
    most `most` (0: no cap); all for `rate` ≥ 1."""

    if rate >= 1:
        return list(numbers)
    count = max(least, math.ceil(rate * len(numbers)))
    count = min(len(numbers), min(count, most) if most else count)
    return sorted(random.Random(seed).sample(list(numbers), count))


def limit_of(dataset: str) -> str | None:
    """The known limit of the check on `dataset` (`family/name` or `family/datasets/name`)."""

    key = dataset.replace("/datasets/", "/")
    return next((text for prefix, text in LIMITS.items() if key.startswith(prefix)), None)


def sidecar(directory: Path) -> dict | None:
    """The sample description of the check's tables in `directory` (None: none written)."""

    found = sorted(directory.glob("gripper_view*.json"))
    return json.loads(found[0].read_text()) if found else None


def is_sample(directory: Path) -> bool:
    meta = sidecar(directory)
    return meta is not None and float(meta.get("sample_rate", 1)) < 1


def summary(rows: list[dict], meta: dict) -> dict:
    """`meta/info.json` `r4r.gripper_view`: verdict counts over the sampled episode-arms, per arm,
    and the sample's description."""

    arms: dict[str, Counter] = {}
    for r in rows:
        arms.setdefault(str(r["arm"]), Counter())[str(r["verdict"])] += 1
    total = sum(arms.values(), Counter())
    out: dict = {"n": len({int(r["episode"]) for r in rows}), "episode_arms": len(rows)}
    out |= {v: total[v] for v in VERDICTS}
    out["arms"] = {a: {v: c[v] for v in VERDICTS} for a, c in sorted(arms.items())}
    out |= {k: meta.get(k) for k in ("sample_rate", "seed", "episodes", "frames", "size")}
    if meta.get("limit"):
        out["limit"] = meta["limit"]
    return out


def summary_of(directories: list[Path]) -> dict | None:
    """The summary (`summary`) of the sampled check's tables in `directories`; None when there is
    no sample (no table, or a full pass)."""

    import pyarrow.parquet as pq

    from r4r.checks.gripper_view import view_files

    sampled = [d for d in directories if is_sample(d)]
    if not sampled:
        return None
    rows = [r for d in sampled for p in view_files(d) for r in pq.read_table(p).to_pylist()]
    return summary(rows, sidecar(sampled[0]) or {})
