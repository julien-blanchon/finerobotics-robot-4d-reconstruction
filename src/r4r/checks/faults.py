"""Source-fault classes: the episodes whose delivered record does not describe what happened,
to be removed from the published dataset (docs/episode-integrity.md, "Source-fault removal").

The detectors reuse the checks r4r already publishes per episode (`meta/episodes`:
`r4r/integrity/<check>` and `r4r/integrity/reasons` of `r4r.checks.integrity`, `r4r/frozen` of
`r4r.checks.frozen`, `r4r/valid`); `classify_table` turns them into classes with their evidence
(the checks' own reasons). A class is `confirmed` when its rule was validated by eye on contact
sheets across roots (experiments/production/SOURCE-FAULTS.md); the others are candidates, listed
for review or for a check on the delivered video, never removed on the columns alone.

Confirmed:

- `stale_state` (a): `arm_stale`, an arm exactly constant while its own action, gripper or
  camera moves;
- `missing_signal` (b): `nonfinite` (a state column the root does not pad),
  `tracking_lost_most`, `video_missing` / `video_truncated` / `video_undecodable` /
  `video_black`, `data_unreadable`, `index`, `timestamps_order`;
- `joint_jumps` (c): `jump_many`, spikes or teleports on more than 1 % of the interior steps;
- `frozen_video` (d): `video_frozen`, a camera's sampled frames equal while every arm works;
- `misplaced_video` (f): `video_order`, the segment belongs to another episode.

Candidates:

- `stale_candidate`: `state_frozen` (the whole state exactly constant: also an idle robot whose
  views are still) or `r4r/frozen` alone (the arm still while a video changes: also a person
  acting before an idle robot, or a parked arm on a driving base); a stale feed when a camera
  riding the constant arm moves (`experiments/source-faults/tools/stale_verify.py`);
- `jump_candidate`: `jump` alone, one to four spikes or one teleport;
- `sync_candidate` (e): `r4r/integrity/sync`, or `r4r/valid` false with no other fault; idle
  arm wrist views, moving heads and mis-posed scene cameras do the same.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

VERSION = "faults-1"

# class -> (integrity checks, confirmed)
RULES: dict[str, tuple[tuple[str, ...], bool]] = {
    "misplaced_video": (("video_order",), True),
    "frozen_video": (("video_frozen",), True),
    "joint_jumps": (("jump_many",), True),
    "stale_state": (("arm_stale",), True),
    "missing_signal": (
        (
            "nonfinite",
            "tracking_lost_most",
            "video_missing",
            "video_truncated",
            "video_undecodable",
            "video_black",
            "data_unreadable",
            "index",
            "timestamps_order",
        ),
        True,
    ),
    "jump_candidate": (("jump",), False),
    "stale_candidate": (("state_frozen",), False),
}


def _reasons(value: object, checks: tuple[str, ...]) -> str:
    listed = list(value) if value is not None and not isinstance(value, str) else []
    return "; ".join(r for r in listed if str(r).split(":")[0] in checks)


def classify_table(episodes: pd.DataFrame, confirmed: dict[str, bool] | None = None) -> list[dict]:
    """One dict per (episode, class) of a published `meta/episodes` table (`episode_index`,
    `length`, the `r4r/*` columns; `source_episode_index` when the export renumbered): `episode`
    (the source index), `published`, `length`, `fault_class`, `evidence`, `confirmed`, `detector`.
    An episode in a confirmed class is not also listed as a candidate. `confirmed` overrides
    `RULES`' flags per class."""

    import numpy as np

    flags = {name: ok for name, (_, ok) in RULES.items()} | {"sync_candidate": False}
    flags |= confirmed or {}
    columns = set(episodes.columns)
    n = len(episodes)
    source = (
        episodes["source_episode_index"].to_numpy()
        if "source_episode_index" in columns
        else episodes["episode_index"].to_numpy()
    )
    published = episodes["episode_index"].to_numpy()
    lengths = episodes["length"].to_numpy()
    reasons = (
        episodes["r4r/integrity/reasons"].to_numpy()
        if "r4r/integrity/reasons" in columns
        else np.full(n, None)
    )

    def column(name: str) -> np.ndarray:
        if name not in columns:
            return np.zeros(n, bool)
        values = episodes[name].to_numpy()
        return np.array([bool(v) if v is not None and v == v else False for v in values], bool)

    found: list[dict] = []
    hit_confirmed = np.zeros(n, bool)

    def add(mask: np.ndarray, name: str, evidence: list[str]) -> None:
        found.extend(
            {
                "episode": int(source[k]),
                "published": int(published[k]),
                "length": int(lengths[k]),
                "fault_class": name,
                "evidence": evidence[k],
                "confirmed": bool(flags[name]),
                "detector": VERSION,
            }
            for k in np.flatnonzero(mask)
        )

    for name, (checks, _) in RULES.items():
        if not flags[name]:
            continue
        mask = np.zeros(n, bool)
        for check in checks:
            mask |= column(f"r4r/integrity/{check}")
        add(mask, name, [_reasons(r, checks) for r in reasons])
        hit_confirmed |= mask
    candidates = {name: (checks, False) for name, (checks, ok) in RULES.items() if not flags[name]}
    for name, (checks, _) in candidates.items():
        mask = np.zeros(n, bool)
        for check in checks:
            mask |= column(f"r4r/integrity/{check}")
        mask &= ~hit_confirmed
        add(mask, name, [_reasons(r, checks) for r in reasons])
    frozen = column("r4r/frozen") & ~hit_confirmed & ~column("r4r/integrity/state_frozen")
    add(frozen, "stale_candidate", ["r4r/frozen: arm still while the video changes"] * n)
    invalid = (
        (episodes["r4r/valid"] == False).to_numpy()  # noqa: E712
        if "r4r/valid" in columns
        else np.zeros(n, bool)
    )
    route = episodes["r4r/route"].astype(str).to_numpy() if "r4r/route" in columns else None
    other = hit_confirmed | column("r4r/frozen") | column("r4r/arm_flag")
    if route is not None:
        other |= np.isin(route, ["failed", "not_produced"])
    severity = (
        episodes["r4r/integrity/severity"].astype(str).to_numpy()
        if "r4r/integrity/severity" in columns
        else np.full(n, "None")
    )
    sync = column("r4r/integrity/sync") | (invalid & ~other & (severity != "invalid"))
    rho = (
        episodes["r4r/sync_rho"].astype(float).to_numpy()
        if "r4r/sync_rho" in columns
        else np.full(n, np.nan)
    )
    add(sync & ~hit_confirmed, "sync_candidate", [f"sync_rho {r:.3f}" for r in rho])
    return found
