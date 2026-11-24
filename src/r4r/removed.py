"""Removed episodes: the delivered episodes an export leaves out, each with its class.

The priors' `exclude` rule (`r4r.data.priors.DatasetPriors.exclude`) removes episodes from the
published dataset (the others are renumbered, `r4r.export.Renumbering`); its `reasons`
(`{class: [values]}`) names why each one goes (`r4r.data.lerobot.excluded_reasons`). The export
publishes the list as `meta/r4r_removed_episodes.parquet` (one row per removed delivered
episode), the counts per class in `meta/info.json` (`r4r.removed`) and a card section
"Removed episodes (r4r)" (`card_section`, kept current on the Hub by `upsert_section`). The
repo-tracked log of every removal with its evidence is `docs/removed-episodes.csv`
(docs/episode-integrity.md, "Source-fault removal").

Classes (`CLASSES`): the source faults of `r4r.checks.faults`, and the reasons earlier
exclusions used. A class not listed is published as written.
"""

from __future__ import annotations

import re

import pyarrow as pa

FILE = "meta/r4r_removed_episodes.parquet"
HEADING = "## Removed episodes (r4r)"

CLASSES = {
    # source faults (r4r.checks.faults): the delivered record does not describe the episode
    "stale_state": "the recorded state is exactly constant while a camera riding the arm shows "
    "it moving (a stale feed)",
    "missing_signal": "state values non-finite, or a camera's video, data rows, index or "
    "timestamps missing or broken",
    "joint_jumps": "physically impossible joint jumps (spikes or teleports on many steps)",
    "frozen_video": "a camera's video is one still frame while the arms work",
    "sync_mismatch": "the state and the video do not match in time at any consistent offset",
    "misplaced_video": "the video segment belongs to another episode",
    "gripper_fault": "the gripper channel does not follow the jaws (constant, railed or "
    "inverted against its command)",
    "tracker_frozen": "a handheld device's tracked pose stops updating while its camera moves",
    "idle_robot": "the robot's joints, grippers and base hold still for at least 80 % of the "
    "episode and its own views are still (r4r.checks.idle)",
    "cross_hand_unsolved": "the second handheld device could not be placed in the first one's world "
    "frame (its per-episode solve failed the consistency gate)",
    "robot_out_of_view": "the robot's arms are never in view of the camera r4r places it from",
    "robot_idle": "the robot never moves during the episode while a person acts (no robot "
    "action recorded)",
    # earlier exclusions: r4r cannot publish them at full quality
    "camera_no_pose": "a camera that sees the robot has no validated pose (r4r cannot place it)",
    "unit_excluded": "a robot unit or station whose cameras no validated mount fits",
    "not_published_upstream": "the episode has no intrinsics or video upstream",
    "export_refused": "the export's replay check refused the episode (a source value that "
    "cannot be replayed)",
    "excluded": "left out by the dataset's exclusion rule (see its notes)",
}


def table(reasons: dict[int, str], lengths: dict[int, int], notes: str) -> pa.Table:
    """One row per removed delivered episode, by delivered index."""

    episodes = sorted(reasons)
    return pa.table(
        {
            "source_episode_index": pa.array(episodes, pa.int64()),
            "length": pa.array([int(lengths.get(e, 0)) for e in episodes], pa.int64()),
            "fault_class": pa.array([reasons[e] for e in episodes], pa.string()),
            "description": pa.array(
                [CLASSES.get(reasons[e], reasons[e]) for e in episodes], pa.string()
            ),
            "rule_notes": pa.array([notes] * len(episodes), pa.string()),
        }
    )


def summary(removed: pa.Table, fps: float, total: int) -> dict:
    """Counts and hours, overall and per class; `share` of the delivered episodes (`total`)."""

    classes: dict[str, dict] = {}
    for name, length in zip(
        removed["fault_class"].to_pylist(), removed["length"].to_pylist(), strict=True
    ):
        entry = classes.setdefault(name, {"episodes": 0, "frames": 0})
        entry["episodes"] += 1
        entry["frames"] += int(length)
    for entry in classes.values():
        entry["hours"] = round(entry.pop("frames") / fps / 3600, 3)
    hours = round(sum(int(x) for x in removed["length"].to_pylist()) / fps / 3600, 3)
    return {
        "episodes": removed.num_rows,
        "hours": hours,
        "share": round(removed.num_rows / total, 5) if total else 0.0,
        "by_class": dict(sorted(classes.items(), key=lambda kv: -kv[1]["episodes"])),
        "file": FILE,
    }


def card_section(found: dict) -> str:
    """The card's "Removed episodes (r4r)" section from `summary`."""

    lines = [
        HEADING,
        "",
        f"{found['episodes']:,} delivered episodes ({found['hours']:.2f} h, "
        f"{100 * found['share']:.2f} %) are left out of this r4r export; the others are "
        "renumbered so that indices stay contiguous. Each one, with its delivered index and "
        f"class, is listed in `{found['file']}`.",
        "",
        "| class | episodes | hours | meaning |",
        "|---|---|---|---|",
    ]
    for name, entry in found["by_class"].items():
        meaning = CLASSES.get(name, name)
        lines.append(f"| `{name}` | {entry['episodes']:,} | {entry['hours']:.2f} | {meaning} |")
    return "\n".join(lines) + "\n"


def upsert_section(card: str, section: str) -> str:
    """`card` with its "Removed episodes (r4r)" section replaced by `section` (up to the next
    heading of the same or a higher level), or `section` appended when it has none."""

    pattern = re.compile(
        rf"^{re.escape(HEADING)}[ \t]*\n.*?(?=^#{{1,2}} |\Z)", re.MULTILINE | re.DOTALL
    )
    if pattern.search(card):
        return (
            pattern.sub(lambda _: section.rstrip("\n") + "\n\n", card, count=1).rstrip("\n") + "\n"
        )
    return card.rstrip("\n") + "\n\n" + section
