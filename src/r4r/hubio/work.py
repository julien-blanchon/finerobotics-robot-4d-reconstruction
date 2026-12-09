"""Work sizing: timeouts that scale with the work, resumable steps, lookups built once.

What went wrong: fixed 2-3 h timeouts cut pushes mid-way (xperience 8/44 commits) and 39 of 100
convert jobs (part4); validate filtered meta/episodes once per episode (O(N^2): 37 min at 100 %
CPU on 1,055,284 episodes, never finished).

- `scaled_timeout(units, per_unit_s)`: overhead + units x per-unit, clamped; `hf_timeout()`
  formats it for HF Jobs (`"5h"`).
- `Steps(path)`: a resumable step log (JSON, rewritten atomically): `done(key)`, `mark(key, value)`;
  a rerun skips what is marked. Keep it on job-local disk and copy it with `BucketWriter`, or on
  the login node.
- `first_index(keys, values)`: {key: first value} in one pass; `episode_files(table, data_path)`:
  meta/episodes -> {episode: data file}, in one pass."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable


def scaled_timeout(units: float, per_unit_s: float, overhead_s: float = 1800.0, floor_s: float = 3600.0,
                   cap_s: float = 12 * 3600.0, margin: float = 1.5) -> float:  # fmt: skip
    """Seconds for `units` of work at `per_unit_s` each (measured), x `margin`, + `overhead_s`
    (install, listings), within [`floor_s`, `cap_s`]. Above the cap: split the work instead."""
    return min(cap_s, max(floor_s, overhead_s + margin * units * per_unit_s))


def hf_timeout(seconds: float) -> str:
    """HF Jobs timeout string, rounded up to the minute (`"95m"`) or the hour (`"5h"`)."""
    minutes = math.ceil(seconds / 60)
    return f"{math.ceil(minutes / 60)}h" if minutes > 120 else f"{minutes}m"


class Steps:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.state: dict[str, Any] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def done(self, key: str) -> bool:
        return key in self.state

    def get(self, key: str, default: Any = None) -> Any:
        return self.state.get(key, default)

    def mark(self, key: str, value: Any = True) -> None:
        self.state[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.partial")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.path)


def first_index(keys: Iterable[Any], values: Iterable[Any]) -> dict[Any, Any]:
    out: dict[Any, Any] = {}
    for k, v in zip(keys, values, strict=True):
        out.setdefault(k, v)
    return out


def episode_files(table: Any, data_path: str, chunk_col: str = "data/chunk_index",
                  file_col: str = "data/file_index") -> dict[int, str]:  # fmt: skip
    """Episode index -> its data file (`data_path` formatted with chunk_index/file_index) from a
    meta/episodes table (pyarrow), in one pass; the first row of an episode wins."""
    names: dict[tuple[int, int], str] = {}

    def name(c: int, f: int) -> str:
        if (c, f) not in names:
            names[(c, f)] = data_path.format(chunk_index=c, file_index=f)
        return names[(c, f)]

    pairs = zip(table[chunk_col].to_pylist(), table[file_col].to_pylist(), strict=True)
    return first_index(
        (int(e) for e in table["episode_index"].to_pylist()), (name(c, f) for c, f in pairs)
    )
