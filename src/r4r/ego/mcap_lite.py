"""A small streaming MCAP reader (https://mcap.dev/spec) for the Gen-HumanEgo upstream recordings
(GenRobot DAS-Ego: zstd chunks, protobuf messages with their FileDescriptorSet in the schema).

The recordings interleave the six image streams with the small ones in ~1 MB chunks, so a
pose stream needs the whole file: `records()` parses the byte stream of one sequential read
(one CDN GET), decompresses each chunk and yields only the wanted channels' messages. No
`mcap` package (not in the job image); `zstandard` and `protobuf` are.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

MAGIC = b"\x89MCAP0\r\n"
OP_HEADER, OP_FOOTER, OP_SCHEMA, OP_CHANNEL, OP_MESSAGE, OP_CHUNK = 1, 2, 3, 4, 5, 6
OP_METADATA = 12


@dataclass
class Channel:
    id: int
    schema_id: int
    topic: str
    encoding: str


@dataclass
class Message:
    channel: Channel
    log_time: int
    publish_time: int
    data: bytes


@dataclass
class State:
    schemas: dict[int, tuple[str, str, bytes]] = field(default_factory=dict)
    channels: dict[int, Channel] = field(default_factory=dict)
    metadata: list[tuple[str, dict[str, str]]] = field(default_factory=list)
    bytes_read: int = 0
    chunks: int = 0


def _str(b: bytes | memoryview, o: int) -> tuple[str, int]:
    n = struct.unpack_from("<I", b, o)[0]
    return bytes(b[o + 4 : o + 4 + n]).decode(), o + 4 + n


def _bytes(b: bytes | memoryview, o: int) -> tuple[bytes, int]:
    n = struct.unpack_from("<I", b, o)[0]
    return bytes(b[o + 4 : o + 4 + n]), o + 4 + n


def _map(b: bytes | memoryview, o: int) -> tuple[dict[str, str], int]:
    n = struct.unpack_from("<I", b, o)[0]
    end, o, out = o + 4 + n, o + 4, {}
    while o < end:
        k, o = _str(b, o)
        v, o = _str(b, o)
        out[k] = v
    return out, end


def _inner(
    body: memoryview, state: State, want: Callable[[Channel], bool]
) -> Iterator[Message]:
    """Records of a decompressed chunk (schemas, channels, messages)."""
    o, n = 0, len(body)
    while o < n:
        op, ln = struct.unpack_from("<BQ", body, o)
        rec = body[o + 9 : o + 9 + ln]
        o += 9 + ln
        if op == OP_MESSAGE:
            cid = struct.unpack_from("<H", rec, 0)[0]
            ch = state.channels.get(cid)
            if ch is not None and want(ch):
                log_time, publish_time = struct.unpack_from("<QQ", rec, 6)
                yield Message(ch, log_time, publish_time, bytes(rec[22:]))
        else:
            _meta_record(op, rec, state)


def _meta_record(op: int, rec: memoryview | bytes, state: State) -> None:
    if op == OP_SCHEMA:
        sid = struct.unpack_from("<H", rec, 0)[0]
        name, p = _str(rec, 2)
        enc, p = _str(rec, p)
        data, p = _bytes(rec, p)
        state.schemas[sid] = (name, enc, data)
    elif op == OP_CHANNEL:
        cid, sid = struct.unpack_from("<HH", rec, 0)
        topic, p = _str(rec, 4)
        enc, p = _str(rec, p)
        state.channels[cid] = Channel(cid, sid, topic, enc)
    elif op == OP_METADATA:
        name, p = _str(rec, 0)
        meta, p = _map(rec, p)
        state.metadata.append((name, meta))


def records(
    blocks: Iterable[bytes], want: Callable[[Channel], bool], state: State | None = None
) -> Iterator[Message]:
    """Messages of the wanted channels from the byte blocks of one MCAP file, in file order.
    Stops at the footer (the summary section is not needed: channels are in the data section)."""
    import zstandard

    state = state if state is not None else State()
    dctx = zstandard.ZstdDecompressor()
    buf = bytearray()
    pos = 0  # parse position in buf
    started = False
    it = iter(blocks)

    def need(k: int) -> bool:
        nonlocal buf, pos
        while len(buf) - pos < k:
            try:
                b = next(it)
            except StopIteration:
                return False
            state.bytes_read += len(b)
            if pos > (1 << 24):
                del buf[:pos]
                pos = 0
            buf += b
        return True

    if not need(8) or bytes(buf[:8]) != MAGIC:
        raise ValueError("not an MCAP file")
    pos = 8
    while need(9):
        op, ln = struct.unpack_from("<BQ", buf, pos)
        if op == OP_FOOTER:
            return
        if not need(9 + ln):
            raise EOFError(f"MCAP truncated in a record (op {op}, {ln} bytes)")
        rec = bytes(buf[pos + 9 : pos + 9 + ln])  # a copy: buf grows while records are used
        if op == OP_CHUNK:
            state.chunks += 1
            # message_start_time, message_end_time, uncompressed_size, uncompressed_crc
            usize = struct.unpack_from("<Q", rec, 16)[0]
            comp, p = _str(rec, 28)
            n = struct.unpack_from("<Q", rec, p)[0]
            raw = rec[p + 8 : p + 8 + n]
            if comp == "zstd":
                body = dctx.decompress(raw, max_output_size=usize)
            elif comp == "":
                body = bytes(raw)
            else:
                raise ValueError(f"MCAP chunk compression {comp!r} not supported")
            yield from _inner(memoryview(body), state, want)
        elif op == OP_MESSAGE:
            cid = struct.unpack_from("<H", rec, 0)[0]
            ch = state.channels.get(cid)
            if ch is not None and want(ch):
                log_time, publish_time = struct.unpack_from("<QQ", rec, 6)
                yield Message(ch, log_time, publish_time, rec[22:])
        else:
            if op == OP_HEADER:
                started = True
            _meta_record(op, rec, state)
        pos += 9 + ln
    if not started:
        raise ValueError("MCAP without a header record")


class Decoder:
    """protobuf messages decoded with the FileDescriptorSet each schema carries."""

    def __init__(self, state: State) -> None:
        self.state = state
        self.classes: dict[int, Any] = {}

    def __call__(self, msg: Message) -> Any:
        sid = msg.channel.schema_id
        cls = self.classes.get(sid)
        if cls is None:
            from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

            name, enc, data = self.state.schemas[sid]
            if enc != "protobuf":
                raise ValueError(f"schema {name}: encoding {enc!r}")
            fds = descriptor_pb2.FileDescriptorSet.FromString(data)
            pool = descriptor_pool.DescriptorPool()
            for fd in fds.file:
                pool.Add(fd)
            cls = message_factory.GetMessageClass(pool.FindMessageTypeByName(name))
            self.classes[sid] = cls
        return cls.FromString(msg.data)
