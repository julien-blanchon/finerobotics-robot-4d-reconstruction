"""Lens verdicts per published camera (docs/ego-spec.md, "Reliable values for every dataset").

`lens_verdicts.json` holds, per `repo -> root -> camera`, the four `camera.calibration` fields
`verification`, `verification_methods`, `error_px` and `references`, from the lens audit of
2026-12-02, updated by the fixes made since (a fixed camera carries its new verdict).
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

FIELDS = ("verification", "verification_methods", "error_px", "references")
VERDICTS = ("verified", "plausible", "suspect", "unknown")


@cache
def table() -> dict:
    return json.loads((Path(__file__).with_name("lens_verdicts.json")).read_text())


def verdict(repo: str, root: str, camera: str) -> dict | None:
    """The four fields for one camera (`root` with or without its `datasets/` prefix), or None."""
    roots = table()["cameras"].get(repo, {})
    found = roots.get(root.removeprefix("datasets/"), {}).get(camera)
    if found is None or "verification" not in found:
        return None
    if found["verification"] not in VERDICTS:
        raise ValueError(f"{repo}/{root}/{camera}: verification {found['verification']!r}")
    return {k: found[k] for k in FIELDS}


def apply(info: dict, repo: str, root: str) -> list[str]:
    """Every video feature of `info` (a root's meta/info.json) with a verdict gets the four
    fields merged into its `camera.calibration` (created when absent). Returns the cameras set."""
    done = []
    for key, feature in info["features"].items():
        if not key.startswith("observation.images."):
            continue
        camera = key.removeprefix("observation.images.")
        found = verdict(repo, root, camera)
        if found is None:
            continue
        block = feature.setdefault("info", {}) or {}
        feature["info"] = block
        block["camera.calibration"] = {**(block.get("camera.calibration") or {}), **found}
        done.append(camera)
    return done
