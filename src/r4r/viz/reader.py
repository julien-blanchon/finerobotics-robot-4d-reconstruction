"""Blind two-step reading of click targets: nothing drawn at any step.

Clicking a fingertip on a gridded crop and reading its pixel coordinates off numeric grid labels
gave misreads of 20-80 px (G1, 2026-11-17: the drawn tip was on the real one, the read click was
not). Here a reader names grid cells instead of reading numbers, in two passes:

1. `pass1`: each target's full frame, `WIDE` px wide, with a coarse grid of `COARSE` columns
   (letters A.. on the top and bottom margins) and rows (numbers on the left and right margins).
   The reader names the cell holding the tip (e.g. `F7`), or nothing when the tip is not visible.
2. `pass2`: a zoom centred on that cell, `ZOOM` coarse cells wide, with a fine grid of `FINE`
   cells per side (letters a.. and numbers on the margins), beside a small copy of the frame
   with the zoomed region outlined. The reader names the fine cell holding the tip (e.g. `k14`)
   and a confidence: `h` (sure), `m` (likely) or `l` (unsure: skipped).
3. `apply`: the click is the fine cell's centre in frame pixels, with its confidence.

Margins carry every label, so the image itself only has thin grid lines. Targets are those of a
click set (`r4r.viz.clicks`), any number of them (a target's own `dataset` overrides the
file's); the frame is decoded at the dataset's
resolution, the click is in its pixels.

    python -m r4r.viz.reader pass1 TARGETS.json DIR [--dataset ROOT]
    python -m r4r.viz.reader pass2 TARGETS.json DIR READ1.json [--dataset ROOT]
    python -m r4r.viz.reader apply TARGETS.json DIR READ2.json OUT.json
    python -m r4r.viz.reader check CLICKS.json DIR [--dataset ROOT] [--region PX]
    python -m r4r.viz.reader checked CLICKS.json DIR ANSWERS.json OUT.json
    python -m r4r.viz.reader identity CHECKED.json DIR [--dataset ROOT]
    python -m r4r.viz.reader identified CHECKED.json DIR ARMS.json OUT.json

`check` verifies clicks made earlier: the zoom is centred on each click, marked by a small circle,
still with nothing of the reconstruction drawn; judging whether a mark sits on a fingertip is
far more reliable than finding the tip from nothing, and it needs no arm identity (a blind
reader cannot tell a robot's left arm from its right in a top view without a drawing).
ANSWERS.json: `{key: "ok" | ["k14", "h"] | "off" | "skip"}`. `--region` sets the zoom's side in
frame pixels (default 3/16 of the frame width): wider for small frames (DROID's 320×180), where
the tip needs more context to be judged.

`identity` asks which of the robot's arms a checked click is on, from the whole frame with only
the click circled and a numbered caption (the target's arm label hidden): ARMS.json `{number:
"left" | "right" | "skip"}` (the robot's own sides, read by following the arm to its base);
`identified` writes `arm_seen`. Scores then use the click on the arm it was seen on.

READ1.json: `{key: "F7" | null}`; READ2.json: `{key: ["k14", "h"] | null}`. Sheets go to
`DIR/p1_<i>.png` and `DIR/p2_<i>.png` (four targets each, two by two); `DIR/regions.json` keeps
each zoom's origin and cell size for `apply`.
"""

from __future__ import annotations

import json
import string
import sys
from pathlib import Path

import cv2
import numpy as np

WIDE = 768  # pass-1 frame width on the sheet (px)
COARSE = 16  # pass-1 columns across the frame
ZOOM = 3  # pass-2 region side, in coarse cells
FINE = 24  # pass-2 cells per side
ZOOM_PX = 576  # pass-2 region side on the sheet (px)
MARGIN = 26  # label margin (px)
LINE = (0, 220, 255)


def _label(image: np.ndarray, text: str, centre: tuple[int, int], scale: float = 0.45) -> None:
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    origin = (int(centre[0] - w / 2), int(centre[1] + h / 2))
    cv2.putText(
        image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA
    )


def _gridded(image: np.ndarray, cols: int, rows: int, upper: bool, scale: float) -> np.ndarray:
    """`image` (already scaled) with `cols` × `rows` cells, thin lines, labels on margins:
    columns as letters (upper or lower case), rows as numbers from 1."""

    h, w = image.shape[:2]
    out = np.zeros((h + 2 * MARGIN, w + 2 * MARGIN, 3), np.uint8)
    out[MARGIN : MARGIN + h, MARGIN : MARGIN + w] = image
    letters = string.ascii_uppercase if upper else string.ascii_lowercase
    cw, ch = w / cols, h / rows
    for i in range(cols + 1):
        x = MARGIN + round(i * cw)
        cv2.line(out, (x, MARGIN), (x, MARGIN + h), LINE, 1)
    for j in range(rows + 1):
        y = MARGIN + round(j * ch)
        cv2.line(out, (MARGIN, y), (MARGIN + w, y), LINE, 1)
    for i in range(cols):
        x = MARGIN + int((i + 0.5) * cw)
        _label(out, letters[i], (x, MARGIN // 2), scale)
        _label(out, letters[i], (x, MARGIN + h + MARGIN // 2), scale)
    for j in range(rows):
        y = MARGIN + int((j + 0.5) * ch)
        _label(out, str(j + 1), (MARGIN // 2, y), scale)
        _label(out, str(j + 1), (MARGIN + w + MARGIN // 2, y), scale)
    return out


def _cell(name: str, upper: bool) -> tuple[int, int]:
    """`F7` -> (column 5, row 6), 0-based."""

    letters = string.ascii_uppercase if upper else string.ascii_lowercase
    return letters.index(name[0]), int(name[1:]) - 1


def _frames(targets: list[dict], dataset: str) -> list[np.ndarray]:
    """Each target's frame (BGR), from the target's own `dataset` when it names one."""

    from r4r.cli import dataset_root
    from r4r.data.lerobot import keyframes

    out = []
    for t in targets:
        root = dataset_root(t.get("dataset") or dataset)
        image = keyframes(root, t["episode"], [t["frame"]], [t["camera"]])[t["camera"]][0]
        out.append(cv2.cvtColor(image.permute(1, 2, 0).numpy(), cv2.COLOR_RGB2BGR))
    return out


def _caption(sheet: np.ndarray, text: str) -> np.ndarray:
    bar = np.zeros((22, sheet.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, sheet])


def _pairs(tiles: list[np.ndarray], out: Path, prefix: str) -> None:
    """Sheets of up to four tiles, two by two."""

    if not tiles:
        return
    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    blank = np.zeros((h, w, 3), np.uint8)
    padded = [
        cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, w - t.shape[1], cv2.BORDER_CONSTANT)
        for t in tiles
    ]
    for k in range(0, len(padded), 4):
        g = padded[k : k + 4] + [blank] * (4 - len(padded[k : k + 4]))
        sep = np.full((h, 8, 3), 255, np.uint8)
        rows = [np.hstack([g[0], sep, g[1]]), np.hstack([g[2], sep, g[3]])]
        line = np.full((8, rows[0].shape[1], 3), 255, np.uint8)
        cv2.imwrite(str(out / f"{prefix}_{k // 4:02d}.png"), np.vstack([rows[0], line, rows[1]]))


def _what(t: dict) -> str:
    # `what`: the target's point when it is not the fingertip (e.g. `gripper base`)
    return f"{t['key']}: {t['camera']}, {t['arm']} arm {t.get('what', 'tip')}"


def pass1(targets: list[dict], dataset: str, out: Path) -> None:
    tiles = []
    for t, image in zip(targets, _frames(targets, dataset), strict=True):
        h, w = image.shape[:2]
        scale = WIDE / w
        cell = w / COARSE
        rows = int(np.ceil(h / cell - 1e-6))
        big = cv2.resize(image, (WIDE, round(h * scale)), interpolation=cv2.INTER_CUBIC)
        pad = np.zeros((round(rows * cell * scale), WIDE, 3), np.uint8)
        pad[: big.shape[0]] = big[: pad.shape[0]]
        tiles.append(_caption(_gridded(pad, COARSE, rows, True, 0.45), _what(t)))
    _pairs(tiles, out, "p1")


def _zoom_tile(
    t: dict, image: np.ndarray, centre: tuple[float, float], mark: bool, region: float | None = None
) -> tuple[np.ndarray, dict]:
    """The fine-gridded zoom of `image` centred on `centre` (frame px) beside a thumbnail of
    the frame, and its region (origin, cell) for reading cells back; `mark`: a small open
    circle at the centre (the click under check)."""

    h, w = image.shape[:2]
    side = region or ZOOM * w / COARSE
    x0, y0 = centre[0] - side / 2, centre[1] - side / 2
    scale = ZOOM_PX / side
    # The region may leave the frame: pad with grey
    m = int(np.ceil(side))
    padded = cv2.copyMakeBorder(image, m, m, m, m, cv2.BORDER_CONSTANT, value=(60, 60, 60))
    warp = np.array([[scale, 0, -(x0 + m) * scale], [0, scale, -(y0 + m) * scale]])
    zoom = cv2.warpAffine(padded, warp, (ZOOM_PX, ZOOM_PX), flags=cv2.INTER_CUBIC)
    if mark:
        c = ZOOM_PX // 2
        cv2.circle(zoom, (c, c), 9, (255, 0, 255), 1, cv2.LINE_AA)
    grid = _gridded(zoom, FINE, FINE, False, 0.38)
    thumb_w = 256
    thumb = cv2.resize(image, (thumb_w, round(h * thumb_w / w)), interpolation=cv2.INTER_AREA)
    s = thumb_w / w
    corner = (int(x0 * s), int(y0 * s))
    cv2.rectangle(thumb, corner, (int((x0 + side) * s), int((y0 + side) * s)), (255, 255, 255), 1)
    column = np.zeros((grid.shape[0], thumb_w, 3), np.uint8)
    column[: thumb.shape[0]] = thumb[: grid.shape[0]]
    return _caption(np.hstack([grid, column]), _what(t)), {"x0": x0, "y0": y0, "cell": side / FINE}


def pass2(targets: list[dict], dataset: str, out: Path, read1: dict) -> None:
    chosen = [t for t in targets if read1.get(t["key"])]
    regions, tiles = {}, []
    for t, image in zip(chosen, _frames(chosen, dataset), strict=True):
        cell = image.shape[1] / COARSE
        col, row = _cell(read1[t["key"]], True)
        tile, regions[t["key"]] = _zoom_tile(
            t, image, ((col + 0.5) * cell, (row + 0.5) * cell), False
        )
        tiles.append(tile)
    _pairs(tiles, out, "p2")
    (out / "regions.json").write_text(json.dumps(regions, indent=1))


def check(targets: list[dict], dataset: str, out: Path, region: float | None = None) -> None:
    """Sheets to verify existing clicks: the zoom centred on each click with a small circle on
    it and nothing of the reconstruction drawn. The reader answers per target `ok` (the circle
    is on the tip), a fine cell and confidence (the tip is elsewhere in the zoom), or `skip`
    (no tip visible, or which tip is meant is not clear)."""

    chosen = [t for t in targets if t.get("click") is not None]
    regions, tiles = {}, []
    for t, image in zip(chosen, _frames(chosen, dataset), strict=True):
        tile, regions[t["key"]] = _zoom_tile(t, image, tuple(t["click"]), True, region)
        tiles.append(tile)
    _pairs(tiles, out, "ck")
    (out / "regions.json").write_text(json.dumps(regions, indent=1))


IDENTITY_WIDTH = 896  # identity sheet frame width (px)


def identity(targets: list[dict], dataset: str, out: Path) -> None:
    """Sheets for naming which arm each click is on: the whole frame at `IDENTITY_WIDTH`, a small
    circle at the (checked) click, nothing of the reconstruction drawn, and a caption with a
    number only (the target's arm label stays hidden). `DIR/identity.json` maps the numbers to
    the keys. Clicks marked `off` or `skip` in the check pass are left out."""

    kept = [t for t in targets if t.get("click") and t.get("check") not in ("off", "skip")]
    tiles, order = [], {}
    for i, (t, image) in enumerate(zip(kept, _frames(kept, dataset), strict=True)):
        h, w = image.shape[:2]
        scale = IDENTITY_WIDTH / w
        big = cv2.resize(image, (IDENTITY_WIDTH, round(h * scale)), interpolation=cv2.INTER_CUBIC)
        u, v = t.get("click_checked") or t["click"]
        centre = (round(u * scale), round(v * scale))
        cv2.circle(big, centre, 9, (255, 0, 255), 2, cv2.LINE_AA)
        tiles.append(_caption(big, f"#{i}: which arm of the robot is the circled tip on?"))
        order[str(i)] = t["key"]
    (out / "identity.json").write_text(json.dumps(order, indent=1))
    _pairs(tiles, out, "id")


def identified(targets: list[dict], out: Path, answers: dict) -> list[dict]:
    """The targets with `arm_seen` from the identity answers (`{number: "left" | "right" |
    "skip"}`, the robot's own left and right): `None` when skipped or not shown."""

    order = json.loads((out / "identity.json").read_text())
    seen = {order[k]: v for k, v in answers.items() if v in ("left", "right")}
    return [dict(t, arm_seen=seen.get(t["key"])) for t in targets]


def checked(targets: list[dict], out: Path, answers: dict) -> list[dict]:
    """The targets with `check` (`ok`, `moved`, `off`: not on a visible tip and the tip not
    found in the zoom, `skip`: not judged) and, when moved, the corrected click
    (`click_checked`, frame px) and its distance to the old click."""

    regions = json.loads((out / "regions.json").read_text())
    done = []
    for t in targets:
        answer = answers.get(t["key"])
        t = dict(t)
        if answer == "ok":
            t |= {"check": "ok", "click_checked": t["click"], "moved_px": 0.0}
        elif isinstance(answer, list) and t["key"] in regions and answer[1] in ("h", "m"):
            r = regions[t["key"]]
            col, row = _cell(answer[0], False)
            p = [r["x0"] + (col + 0.5) * r["cell"], r["y0"] + (row + 0.5) * r["cell"]]
            moved = float(np.hypot(p[0] - t["click"][0], p[1] - t["click"][1]))
            t |= {"check": "moved", "click_checked": [round(v, 1) for v in p], "moved_px": moved}
        elif answer == "off":
            t |= {"check": "off"}
        else:
            t |= {"check": "skip"}
        done.append(t)
    return done


def apply(targets: list[dict], out: Path, read2: dict) -> list[dict]:
    """The targets with `click` (fine-cell centre, frame px) and `confidence` from the
    reading; unsure (`l`) and unread targets get no click."""

    regions = json.loads((out / "regions.json").read_text())
    done = []
    for t in targets:
        read = read2.get(t["key"])
        t = dict(t, click=None, confidence=None)
        if read and t["key"] in regions and read[1] in ("h", "m"):
            r = regions[t["key"]]
            col, row = _cell(read[0], False)
            t["click"] = [
                round(r["x0"] + (col + 0.5) * r["cell"], 1),
                round(r["y0"] + (row + 0.5) * r["cell"], 1),
            ]
            t["confidence"] = read[1]
        elif read:
            t["confidence"] = read[1]
        done.append(t)
    return done


def main() -> None:
    from r4r.reconstruction import limit_threads

    limit_threads()
    args = sys.argv[1:]
    dataset = args[args.index("--dataset") + 1] if "--dataset" in args else None
    data = json.loads(Path(args[1]).read_text())
    dataset = dataset or data["dataset"]
    out = Path(args[2])
    out.mkdir(parents=True, exist_ok=True)
    targets = data["targets"]
    if args[0] == "pass1":
        pass1(targets, dataset, out)
    elif args[0] == "pass2":
        pass2(targets, dataset, out, json.loads(Path(args[3]).read_text()))
    elif args[0] == "check":
        region = float(args[args.index("--region") + 1]) if "--region" in args else None
        check(targets, dataset, out, region)
    elif args[0] == "checked":
        done = checked(targets, out, json.loads(Path(args[3]).read_text()))
        Path(args[4]).write_text(json.dumps(dict(data, targets=done), indent=1))
        print({k: sum(t.get("check") == k for t in done) for k in ("ok", "moved", "off", "skip")})
    elif args[0] == "identity":
        identity(targets, dataset, out)
    elif args[0] == "identified":
        done = identified(targets, out, json.loads(Path(args[3]).read_text()))
        Path(args[4]).write_text(json.dumps(dict(data, targets=done), indent=1))
        seen = [t["arm_seen"] for t in done if t.get("arm_seen")]
        same = sum(t.get("arm_seen") == t["arm"] for t in done)
        print(f"{len(seen)} identified, {same} on the target's own arm -> {args[4]}")
    elif args[0] == "apply":
        done = apply(targets, out, json.loads(Path(args[3]).read_text()))
        Path(args[4]).write_text(json.dumps(dict(data, targets=done), indent=1))
        n = sum(t["click"] is not None for t in done)
        print(f"{n} of {len(done)} targets read -> {args[4]}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
