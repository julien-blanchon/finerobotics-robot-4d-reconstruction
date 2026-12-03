"""Gen-HumanEgo (GenRobot DAS-Ego headset) upstream extraction: per recording, the camera
calibration and the full-rate VIO head pose from the upstream MCAP (genrobot2025/Gen-HumanEgo),
into compact rows for `ego/genego/` in the bucket (phase B of the finerobotics/gen-humanego port).

What one recording gives (`extract`), all times are header timestamps in ns (the root's
`publisher.camera<k>.header_ns` clock):

- `calib`: one row per `/robot0/sensor/camera<k>/camera_info[_resize]` message: width, height,
  `distortion_model` (`ds`: double sphere, `D = fx fy cx cy xi alpha`), `TBC` = body from camera
  (optical) `[x y z qx qy qz qw]`, frame id.
- `vio`: `/robot0/vio/eef_pose` (frame `world`: gravity-aligned z up, origin at the start pose),
  `xyz` + `xyzw`, the DAS-Ego body (IMU-centred FLU). Upstream convention (das-datakit
  `scripts/project_hand_keypoints_to_mp4.py`): `T_world_camera = T_vio @ R_BODY @ T_b_c`.
  (`relative_eef_pose` is decoded but not kept: it follows from `eef_pose`.)
- `validity`: `/robot0/frame_validity` per camera2 frame; `time_range_validity` as JSON.
- `scores`: `/robot0/handtracking/scores_debug` per frame, left/right `predScore` (the hand
  model's confidence; the root has none).
- `cams`: per image topic, the header timestamp of every frame (matched to the root rows).
- `hands` (only when asked: the root has no hands for the 15,286 episodes whose reference view is
  not camera2): `/robot0/handtracking/{left,right}` `isValid` and the 21 bones' `toGlobal`
  positions (world, MediaPipe order `<Side>Hand, Thumb0..3, Index0..3, Middle0..3, Ring0..3,
  Pinky0..3`) as float32.
"""

from __future__ import annotations

import json
import re
import struct
import time
from collections.abc import Iterable
from typing import Any

from r4r.ego.mcap_lite import Channel, Decoder, Message, State, records

UPSTREAM = "genrobot2025/Gen-HumanEgo"
UPSTREAM_REVISION = "3cca54aeba0d9af3ebf4995b035d23b41f9387da"
LICENSE = "cc-by-sa-4.0"

IMAGE = re.compile(r"^/robot0/sensor/(camera\d)/compressed$")
INFO = re.compile(r"^/robot0/sensor/(camera\d)/camera_info(_resize)?$")
HANDS = {"/robot0/handtracking/left": "left", "/robot0/handtracking/right": "right"}
SMALL = {
    "/robot0/vio/eef_pose",
    "/robot0/vio/relative_eef_pose",
    "/robot0/frame_validity",
    "/robot0/time_range_validity",
    "/robot0/handtracking/scores_debug",
}


def wanted(ch: Channel, hands: bool = False) -> bool:
    return (ch.topic in SMALL or bool(IMAGE.match(ch.topic) or INFO.match(ch.topic))
            or (hands and ch.topic in HANDS))  # fmt: skip


def _varint(b: bytes | memoryview, o: int) -> tuple[int, int]:
    out = shift = 0
    while True:
        x = b[o]
        o += 1
        out |= (x & 0x7F) << shift
        if x < 0x80:
            return out, o
        shift += 7


def _field(b: bytes | memoryview, number: int) -> bytes | int | None:
    """The first top-level field `number` of a protobuf message (bytes for length-delimited,
    int for varint/fixed), skipping the others without copying (image payloads)."""
    o, n = 0, len(b)
    while o < n:
        key, o = _varint(b, o)
        no, wire = key >> 3, key & 7
        if wire == 0:
            v, o = _varint(b, o)
        elif wire == 1:
            v = struct.unpack_from("<Q", b, o)[0]
            o += 8
        elif wire == 2:
            ln, o = _varint(b, o)
            v = bytes(b[o : o + ln]) if no == number else None
            o += ln
        elif wire == 5:
            v = struct.unpack_from("<I", b, o)[0]
            o += 4
        else:
            raise ValueError(f"protobuf wire type {wire}")
        if no == number:
            return v
    return None


class _ImageHeader:
    """Header timestamp of a foxglove CompressedImage without decoding the image: the
    field numbers of `header` and `header.timestamp` from the schema's descriptor."""

    def __init__(self, decoder: Decoder) -> None:
        self.decoder = decoder
        self.numbers: dict[int, tuple[int, int] | None] = {}

    def __call__(self, msg: Message) -> int | None:
        sid = msg.channel.schema_id
        if sid not in self.numbers:
            name = self.decoder.state.schemas[sid][0]
            cls = self.decoder.classes.get(sid)
            if cls is None:  # build the class from the descriptor (no image decoded)
                self.decoder.classes[sid] = cls = _class(self.decoder.state, sid)
            d = cls.DESCRIPTOR
            h = d.fields_by_name.get("header")
            ts = h.message_type.fields_by_name.get("timestamp") if h is not None else None
            self.numbers[sid] = (h.number, ts.number) if ts is not None else None
            if self.numbers[sid] is None:
                print(f"genego: {name} has no header.timestamp; log_time used", flush=True)
        nums = self.numbers[sid]
        if nums is None:
            return None
        head = _field(msg.data, nums[0])
        if not isinstance(head, bytes):
            return None
        ts = _field(head, nums[1])
        return ts if isinstance(ts, int) else None


def _class(state: State, sid: int) -> Any:
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    name, _, data = state.schemas[sid]
    pool = descriptor_pool.DescriptorPool()
    for fd in descriptor_pb2.FileDescriptorSet.FromString(data).file:
        pool.Add(fd)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName(name))


def _ts(header: Any, fallback: int) -> int:
    t = int(getattr(header, "timestamp", 0) or 0)
    return t if t else fallback


def extract(blocks: Iterable[bytes], hands: bool = False) -> dict[str, Any]:
    """One recording's MCAP byte stream to plain lists (see the module doc)."""
    t0 = time.monotonic()
    state = State()
    dec = Decoder(state)
    image_ts = _ImageHeader(dec)
    calib: list[dict] = []
    vio: dict[str, list] = {"t": [], "log": [], "pose": []}
    rel: dict[str, list] = {"t": [], "pose": []}
    validity: dict[str, list] = {"t": [], "valid": [], "frame": []}
    scores: dict[str, list] = {"t": [], "left": [], "right": [], "left_q": [], "right_q": []}
    cams: dict[str, dict[str, list]] = {}
    trv: list[str] = []
    hand: dict[str, dict[str, list]] = {s: {"t": [], "valid": [], "xyz": []} for s in ("left", "right")}
    from google.protobuf.json_format import MessageToDict

    for msg in records(blocks, lambda ch: wanted(ch, hands), state):
        topic = msg.channel.topic
        if m := IMAGE.match(topic):
            c = cams.setdefault(m.group(1), {"t": [], "log": []})
            c["t"].append(image_ts(msg) or msg.log_time)
            c["log"].append(msg.log_time)
            continue
        p = dec(Message(msg.channel, msg.log_time, msg.publish_time, bytes(msg.data)))
        if m := INFO.match(topic):
            calib.append({
                "camera": m.group(1), "variant": "resize" if m.group(2) else "native",
                "t": _ts(p.header, msg.log_time), "width": int(p.width), "height": int(p.height),
                "model": p.distortion_model, "D": [float(x) for x in p.D],
                "K": [float(x) for x in p.K], "TBC": [float(x) for x in MessageToDict(p).get("TBC", [])],
                "frame_id": p.frame_id,
            })  # fmt: skip
        elif topic == "/robot0/vio/eef_pose" or topic == "/robot0/vio/relative_eef_pose":
            q, x = p.pose.orientation, p.pose.position
            pose = [x.x, x.y, x.z, q.x, q.y, q.z, q.w]
            if topic.endswith("/eef_pose") and "relative" not in topic:
                if p.frame_id != "world":
                    raise ValueError(f"eef_pose frame {p.frame_id!r}, not world")
                vio["t"].append(_ts(p.header, msg.log_time))
                vio["log"].append(msg.log_time)
                vio["pose"].append(pose)
            else:
                rel["t"].append(_ts(p.header, msg.log_time))
                rel["pose"].append(pose)
        elif topic == "/robot0/frame_validity":
            validity["t"].append(int(p.timestamp_ns) or msg.log_time)
            validity["valid"].append(bool(p.is_valid))
            validity["frame"].append(int(p.frame_index))
        elif topic == "/robot0/handtracking/scores_debug":
            scores["t"].append(_ts(p.header, msg.log_time))
            for side in ("left", "right"):
                h = getattr(p, side)
                has = p.HasField(side)
                scores[side].append(float(h.pred_score) if has else float("nan"))
                scores[f"{side}_q"].append(float(h.pred_score_quality) if has else float("nan"))
        elif topic in HANDS:
            side = HANDS[topic]
            bones = list(p.bone_data)
            if len(bones) != 21 or not bones[0].bone_name.lower().endswith(f"{side}hand"):
                raise ValueError(f"{topic}: {len(bones)} bones, first {bones[0].bone_name if bones else None}")
            h = hand[side]
            h["t"].append(_ts(p.header, msg.log_time))
            h["valid"].append(bool(p.is_valid))
            h["xyz"].append([c for b in bones for c in (b.to_global.position.x, b.to_global.position.y,
                                                       b.to_global.position.z)])  # fmt: skip
        elif topic == "/robot0/time_range_validity":
            trv.append(json.dumps(MessageToDict(p), separators=(",", ":")))
    return {
        "calib": calib, "vio": vio, "rel": rel, "validity": validity, "scores": scores, "cams": cams,
        "hands": hand if hands else None, "time_range_validity": trv, "metadata": state.metadata, "bytes": state.bytes_read,
        "chunks": state.chunks, "seconds": time.monotonic() - t0,
    }  # fmt: skip


CAMERAS = tuple(f"camera{k}" for k in range(8))


def row(meta: dict[str, Any], out: dict[str, Any] | None, error: str = "") -> dict[str, Any]:
    """One recording as a row of the `ego/genego/x/` shard tables (flat lists, JSON for the rest)."""
    out = out or {}
    vio = out.get("vio", {})
    val, sc, cams = out.get("validity", {}), out.get("scores", {}), out.get("cams", {})
    flat = lambda rows: [float(v) for r in rows for v in r]  # noqa: E731
    r = {
        "recording_id": meta["recording_id"], "member": meta["member"], "sha256": meta["sha256"],
        "error": error, "bytes": int(out.get("bytes", 0)), "seconds": float(out.get("seconds", 0.0)),
        "chunks": int(out.get("chunks", 0)),
        "calib": json.dumps(out.get("calib", []), separators=(",", ":")),
        "vio_t": vio.get("t", []), "vio_pose": flat(vio.get("pose", [])),
        "val_t": val.get("t", []), "val_valid": val.get("valid", []), "val_frame": val.get("frame", []),
        "score_t": sc.get("t", []), "score_left": sc.get("left", []), "score_right": sc.get("right", []),
        "score_left_q": sc.get("left_q", []), "score_right_q": sc.get("right_q", []),
        "time_range_validity": json.dumps(out.get("time_range_validity", []), separators=(",", ":")),
        "metadata": json.dumps(out.get("metadata", []), separators=(",", ":")),
    }  # fmt: skip
    for c in CAMERAS:
        r[f"{c}_t"] = cams.get(c, {}).get("t", [])
    hands = out.get("hands") or {}
    for side in ("left", "right"):
        h = hands.get(side, {})
        r[f"hand_{side}_t"] = h.get("t", [])
        r[f"hand_{side}_valid"] = h.get("valid", [])
        r[f"hand_{side}_xyz"] = [float(v) for f in h.get("xyz", []) for v in f]
    return r


def schema() -> Any:
    import pyarrow as pa

    i64, f64, f32 = pa.list_(pa.int64()), pa.list_(pa.float64()), pa.list_(pa.float32())
    fields = [
        ("recording_id", pa.string()), ("member", pa.string()), ("sha256", pa.string()),
        ("error", pa.string()), ("bytes", pa.int64()), ("seconds", pa.float64()), ("chunks", pa.int64()),
        ("calib", pa.string()), ("vio_t", i64), ("vio_pose", f64), ("val_t", i64), ("val_valid", pa.list_(pa.bool_())), ("val_frame", pa.list_(pa.int32())),
        ("score_t", i64), ("score_left", f32), ("score_right", f32), ("score_left_q", f32), ("score_right_q", f32),
        ("time_range_validity", pa.string()), ("metadata", pa.string()),
    ] + [(f"{c}_t", i64) for c in CAMERAS] + [
        (f"hand_{side}_{k}", t) for side in ("left", "right")
        for k, t in (("t", i64), ("valid", pa.list_(pa.bool_())), ("xyz", f32))
    ]  # fmt: skip
    return pa.schema(fields)


# what the adapter reads of a phase-B row (the sidecar)
SIDECAR_COLUMNS = ("recording_id", "error", "calib", "vio_t", "vio_pose", "score_t", "score_left", "score_right",
                   "hand_left_t", "hand_left_valid", "hand_left_xyz", "hand_right_t", "hand_right_valid",
                   "hand_right_xyz")  # fmt: skip


def slim(table: Any, keep: dict[str, bool]) -> Any:
    """The rows of `table` (phase-B shard) whose recording is in `keep`, cut to SIDECAR_COLUMNS;
    `keep[id]` True = the root has its own hands for it, so the MCAP hands are emptied."""
    import pyarrow as pa
    import pyarrow.compute as pc

    table = table.select(list(SIDECAR_COLUMNS))
    table = table.filter(pc.is_in(table["recording_id"], pa.array(sorted(keep), pa.string())))
    drop = pa.array([keep[r] for r in table["recording_id"].to_pylist()], pa.bool_())
    for side in ("left", "right"):
        for k in ("t", "valid", "xyz"):
            name = f"hand_{side}_{k}"
            col = table[name]
            empty = pa.array([[]] * len(table), col.type) if len(table) else col
            i = table.schema.get_field_index(name)
            table = table.set_column(i, name, pc.if_else(drop, empty, col) if len(table) else col)
    return table
