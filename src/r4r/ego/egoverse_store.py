"""EgoVerse's own episode store (Cloudflare R2 bucket `rldb`, read only): head poses and per-episode K.

Access (user decision 2026-12-02): EgoVerse's public read-only AWS keys, published in
https://github.com/GaTech-RL2/EgoVerse's README, read the public R2 secret
(`r2/rldb/public/credentials`, AWS Secrets Manager us-east-2) as their `setup_secret.sh` does. The
keys come from the environment (`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`, HF job secrets) or
the `egoverse` profile of `EGOVERSE_CREDENTIALS`; no key value is ever logged or written.

Episode `<uid>` lives at `processed_v3/<aria|scale|mecka/freeform|mecka/flagship>/<uid>.zarr`
(zarr v3: plain or sharded chunks, bytes + zstd). Only the root `zarr.json` (attributes:
`total_frames`, `intrinsics` 3×4 K at the zarr raster, image shape), `obs_head_pose` [T, 7]
(`x y z qw qx qy qz`, world_from_camera, OpenCV camera, z-up world) and, for Aria,
`obs_rgb_timestamps_ns` (recording cuts) are read. SigV4 is done here (no boto3); zstd through
the system libzstd.

`fetch` writes one parquet per shard under `R4R_EGOVERSE_POSES` (default
`/bucket/ego/evpose`): uid, prefix, total_frames, k (fx fy cx cy at the zarr raster), width,
height, embodiment, head (float32 [T*7]), cuts (frame i where frame i+1 follows after > 50 ms).
"""

from __future__ import annotations

import configparser
import ctypes
import ctypes.util
import datetime
import functools
import hashlib
import hmac
import json
import os
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

BUCKET = "rldb"
SECRET = "r2/rldb/public/credentials"
CUT_NS = 50_000_000
DTYPES = {"float64": "<f8", "float32": "<f4", "int64": "<i8", "int32": "<i4"}


def _sign(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def sigv4(method: str, url: str, region: str, service: str, access: str, secret: str,
          body: bytes = b"", headers: dict | None = None, now: datetime.datetime | None = None) -> dict:
    """Headers of an AWS Signature V4 request (query and path canonicalised as S3 expects)."""
    headers = dict(headers or {})
    u = urllib.parse.urlsplit(url)
    now = now or datetime.datetime.now(datetime.UTC)
    amz, day = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    payload = hashlib.sha256(body).hexdigest()
    headers.update({"host": u.netloc, "x-amz-date": amz, "x-amz-content-sha256": payload})
    query = sorted(urllib.parse.parse_qsl(u.query, keep_blank_values=True))
    canonical_query = "&".join(
        f"{urllib.parse.quote(k, safe='-_.~')}={urllib.parse.quote(v, safe='-_.~')}" for k, v in query
    )
    lower = {k.lower(): str(v).strip() for k, v in headers.items()}
    signed = ";".join(sorted(lower))
    canonical = "\n".join([
        method, urllib.parse.quote(u.path or "/", safe="/-_.~"), canonical_query,
        "".join(f"{k}:{lower[k]}\n" for k in sorted(lower)), signed, payload,
    ])  # fmt: skip
    scope = f"{day}/{region}/{service}/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    key = _sign(_sign(_sign(_sign(("AWS4" + secret).encode(), day), region), service), "aws4_request")
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    headers["Authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={access}/{scope}, SignedHeaders={signed}, Signature={signature}"
    )
    return headers


def aws_keys() -> tuple[str, str, str]:
    if os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"):
        return (os.environ["AWS_ACCESS_KEY_ID"], os.environ["AWS_SECRET_ACCESS_KEY"],
                os.environ.get("AWS_DEFAULT_REGION", "us-east-2"))  # fmt: skip
    parser = configparser.ConfigParser()
    parser.read(os.environ.get("EGOVERSE_CREDENTIALS", "/tmp/blanchon1/egoverse-s3/credentials"))
    section = parser["egoverse"]
    return section["aws_access_key_id"], section["aws_secret_access_key"], section.get("region", "us-east-2")


class Store:
    """Read-only GETs on the `rldb` bucket (R2 S3 API), counted."""

    def __init__(self, rate: float = 0.0) -> None:
        """`rate`: at most this many GETs per second from this store (0: unthrottled)."""
        import threading

        import httpx  # huggingface_hub's own HTTP client: no extra dependency in the job bundle

        self._rate = rate
        self._lock = threading.Lock()
        self._next = 0.0

        self._session = httpx.Client(timeout=120, limits=httpx.Limits(max_connections=32))
        access, secret, region = aws_keys()
        url = f"https://secretsmanager.{region}.amazonaws.com/"
        body = json.dumps({"SecretId": SECRET}).encode()
        headers = sigv4("POST", url, region, "secretsmanager", access, secret, body=body, headers={
            "content-type": "application/x-amz-json-1.1", "x-amz-target": "secretsmanager.GetSecretValue"})  # fmt: skip
        r = self._session.post(url, content=body, headers=headers)
        if r.status_code != 200:
            raise RuntimeError(f"secretsmanager: HTTP {r.status_code}")
        s = json.loads(r.json()["SecretString"])
        # the secret's session_token is refused by R2 (InvalidArgument); the key pair alone signs
        self._key, self._secret = s["access_key_id"], s["secret_access_key"]
        self.endpoint = s["endpoint_url"].rstrip("/")
        self.requests = 0
        self.bytes = 0

    def _get(self, key: str, query: str = "") -> bytes | None:
        import time

        url = f"{self.endpoint}/{BUCKET}/{urllib.parse.quote(key, safe='/-_.~')}" + (f"?{query}" if query else "")
        for attempt in range(8):
            if self._rate:
                with self._lock:
                    now = time.monotonic()
                    wait = self._next - now
                    self._next = max(now, self._next) + 1.0 / self._rate
                if wait > 0:
                    time.sleep(wait)
            headers = sigv4("GET", url, "auto", "s3", self._key, self._secret)
            try:
                r = self._session.get(url, headers=headers)
            except Exception:  # noqa: BLE001 - network: again
                time.sleep(2**attempt)
                continue
            self.requests += 1
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(2**attempt, 60))
                continue
            if r.status_code != 200:
                raise RuntimeError(f"{key}: HTTP {r.status_code}")
            self.bytes += len(r.content)
            return r.content
        raise RuntimeError(f"{key}: retries exhausted")

    def get(self, key: str) -> bytes:
        out = self._get(key)
        if out is None:
            raise FileNotFoundError(key)
        return out

    def list_prefixes(self, prefix: str) -> list[str]:
        """Sub-prefixes of `prefix` (delimiter `/`), all pages."""
        ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
        out, token = [], None
        while True:
            q = {"list-type": "2", "prefix": prefix, "delimiter": "/", "max-keys": "1000"}
            if token:
                q["continuation-token"] = token
            root = ET.fromstring(self._get("", urllib.parse.urlencode(q)) or b"<x/>")
            out += [e.text for e in root.findall("s:CommonPrefixes/s:Prefix", ns)]
            nxt = root.find("s:NextContinuationToken", ns)
            if nxt is None:
                return out
            token = nxt.text


@functools.cache
def _zstd():  # noqa: ANN202
    lib = ctypes.CDLL(ctypes.util.find_library("zstd") or "libzstd.so.1")
    lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    lib.ZSTD_isError.restype = ctypes.c_uint
    return lib


def zstd_decompress(data: bytes) -> bytes:
    lib = _zstd()
    size = lib.ZSTD_getFrameContentSize(data, len(data))
    if size >= 2**63:
        raise ValueError("zstd frame without a content size")
    buf = ctypes.create_string_buffer(size)
    got = lib.ZSTD_decompress(buf, size, data, len(data))
    if lib.ZSTD_isError(got):
        raise ValueError("zstd error")
    return buf.raw[:got]


def _decode(raw: bytes, codecs: list[str], dtype: np.dtype, shape: list[int]) -> np.ndarray:
    if "zstd" in codecs:
        raw = zstd_decompress(raw)
    return np.frombuffer(raw, dtype).reshape(shape)


def decode_array(meta: dict, chunk: callable) -> np.ndarray:
    """A whole zarr v3 array from its `zarr.json` and `chunk(key) -> bytes | None` (key `c/i/j`).

    Plain chunks (bytes [+ zstd]) or `sharding_indexed` with the index at the end
    (`count × (offset, nbytes)` little-endian u64 + crc32c; offset 2^64-1: empty inner chunk).
    """
    shape = meta["shape"]
    dtype = np.dtype(DTYPES[meta["data_type"]])
    outer = meta["chunk_grid"]["configuration"]["chunk_shape"]
    n_outer = [-(-s // c) for s, c in zip(shape, outer, strict=True)]
    out = np.full([n * c for n, c in zip(n_outer, outer, strict=True)], meta["fill_value"], dtype)
    codec = meta["codecs"][0]
    sharded = codec["name"] == "sharding_indexed"
    if sharded:
        assert codec["configuration"]["index_location"] == "end", codec
        inner = codec["configuration"]["chunk_shape"]
        names = [c["name"] for c in codec["configuration"]["codecs"]]
    else:
        names = [c["name"] for c in meta["codecs"]]
    assert names in (["bytes", "zstd"], ["bytes"]), names
    for o in np.ndindex(*n_outer):
        where = tuple(slice(j * c, (j + 1) * c) for j, c in zip(o, outer, strict=True))
        raw = chunk("c/" + "/".join(str(j) for j in o))
        if raw is None:
            continue
        if not sharded:
            out[where] = _decode(raw, names, dtype, outer)
            continue
        n_inner = [-(-c // i) for c, i in zip(outer, inner, strict=True)]
        count = int(np.prod(n_inner))
        index = np.frombuffer(raw[-(count * 16 + 4) : -4], "<u8").reshape(count, 2)
        block = np.full([n * c for n, c in zip(n_inner, inner, strict=True)], meta["fill_value"], dtype)
        for k, (offset, size) in enumerate(index):
            if offset == 2**64 - 1:
                continue
            at = np.unravel_index(k, n_inner)
            block[tuple(slice(j * c, (j + 1) * c) for j, c in zip(at, inner, strict=True))] = _decode(
                raw[offset : offset + size], names, dtype, inner
            )
        out[where] = block[tuple(slice(0, c) for c in outer)]
    return out[tuple(slice(0, s) for s in shape)]


def read_array(store: Store, key: str) -> np.ndarray | None:
    raw = store._get(key + "/zarr.json")
    if raw is None:
        return None
    return decode_array(json.loads(raw), lambda c: store._get(f"{key}/{c}"))


def episode(store: Store, prefix: str) -> dict:
    """One episode's pose record (`prefix` = `processed_v3/<dir>/<uid>.zarr`)."""
    attrs = json.loads(store.get(prefix + "/zarr.json"))["attributes"]
    total = int(attrs["total_frames"])
    head = read_array(store, prefix + "/obs_head_pose")
    if head is None:
        raise FileNotFoundError(f"{prefix}: no obs_head_pose")
    head = head[:total]
    cuts: list[int] = []
    if "/aria/" in prefix:
        ts = read_array(store, prefix + "/obs_rgb_timestamps_ns")
        if ts is not None:
            cuts = np.flatnonzero(np.diff(ts[:total].astype(np.int64)) > CUT_NS).astype(int).tolist()
    k = next(iter((attrs.get("intrinsics") or {}).values()), None)
    h, w = (attrs.get("features", {}).get("images.front_1", {}).get("shape") or [0, 0])[:2]
    return {
        "uid": prefix.rsplit("/", 1)[-1].removesuffix(".zarr"),
        "prefix": prefix,
        "total_frames": total,
        "k": None if k is None else [float(k[0][0]), float(k[1][1]), float(k[0][2]), float(k[1][2])],
        "width": int(w),
        "height": int(h),
        "embodiment": str(attrs.get("embodiment", "")),
        "head": head.astype(np.float32).ravel().tolist(),
        "cuts": cuts,
    }


# -- reading the fetched poses (adapters) ---------------------------------------------------


def poses_dir() -> Path:
    return Path(os.environ.get("R4R_EGOVERSE_POSES", "/bucket/ego/evpose"))


@functools.cache
def _index() -> dict[str, str]:
    import pyarrow.parquet as pq

    out: dict[str, str] = {}
    for path in sorted(poses_dir().glob("*.parquet")):
        for uid in pq.read_table(path, columns=["uid"])["uid"].to_pylist():
            out.setdefault(uid, str(path))
    return out


def lookup(uid: str) -> dict | None:
    """The fetched record of `uid` (head as float64 [T, 7]), None when EgoVerse has none."""
    import pyarrow.parquet as pq

    path = _index().get(uid)
    if path is None:
        return None
    rows = pq.read_table(path, filters=[("uid", "=", uid)]).to_pylist()
    if not rows:
        return None
    row = rows[0]
    row["head"] = np.asarray(row["head"], np.float64).reshape(-1, 7)
    return row
