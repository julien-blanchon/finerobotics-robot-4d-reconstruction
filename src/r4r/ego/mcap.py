"""A minimal MCAP reader: the JSON messages of chosen topics (HubEgo's native sensor files).

Records are `opcode u8, length u64, body`; chunks (opcode 6) hold records compressed with zstd
(the `zstandard` module, else the `zstd` command). Only Channel (4) and Message (5) records are
used; message bodies of other topics are never decoded.
"""

from __future__ import annotations

import json
import struct
import subprocess
from collections import defaultdict

MAGIC = b"\x89MCAP0\r\n"
CHANNEL, MESSAGE, CHUNK = 4, 5, 6


def _records(data: bytes):  # noqa: ANN202
    offset = 0
    while offset + 9 <= len(data):
        op = data[offset]
        (size,) = struct.unpack_from("<Q", data, offset + 1)
        yield op, data[offset + 9 : offset + 9 + size]
        offset += 9 + size


def _string(body: bytes, at: int) -> tuple[str, int]:
    (size,) = struct.unpack_from("<I", body, at)
    return body[at + 4 : at + 4 + size].decode(), at + 4 + size


def _zstd(data: bytes, size: int) -> bytes:
    try:
        import zstandard
    except ImportError:
        return subprocess.run(["zstd", "-dc"], input=data, capture_output=True, check=True).stdout
    return zstandard.ZstdDecompressor().decompress(data, max_output_size=size)


def messages(data: bytes, topics: set[str]) -> dict[str, list[dict]]:
    """`{topic: [message JSON, ...]}` in file order for `topics` of a whole MCAP file."""
    if data[:8] != MAGIC:
        raise ValueError("not an MCAP file")
    channels: dict[int, str] = {}
    out: dict[str, list[dict]] = defaultdict(list)

    def handle(op: int, body: bytes) -> None:
        if op == CHANNEL:
            (cid,) = struct.unpack_from("<H", body, 0)
            channels[cid] = _string(body, 4)[0]
        elif op == MESSAGE:
            topic = channels.get(struct.unpack_from("<H", body, 0)[0])
            if topic in topics:
                out[topic].append(json.loads(body[22:]))

    for op, body in _records(data[8:]):
        if op == CHUNK:
            compression, at = _string(body, 28)
            (size,) = struct.unpack_from("<Q", body, at)
            raw = body[at + 8 : at + 8 + size]
            if compression == "zstd":
                raw = _zstd(raw, struct.unpack_from("<Q", body, 16)[0])
            elif compression:
                raise ValueError(f"MCAP chunk compression {compression}")
            for inner_op, inner in _records(raw):
                handle(inner_op, inner)
        else:
            handle(op, body)
    return dict(out)
