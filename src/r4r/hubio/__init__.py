"""Shared Hub / bucket I/O for the r4r egocentric pipelines (export ego-d, lens ego-lens,
SOMA-X ego-somax), from what each of them re-learned on large roots (2026-12-02/03).
docs/hubio-migration.md maps each pipeline's helpers to this API.

- `quota`: request counter (/api vs resolver vs data plane), process-wide 429 pause with jitter,
  `call()` retry for idempotent calls.
- `reads`: resolve + CDN fetch / byte ranges / parquet footers (0 /api), batched bucket
  downloads, bounded `stream()`, cached listings that refuse short listings.
- `writes`: `BucketWriter` (one API call per N files, verified), exists / delete in batches.
- `push`: pre-upload, commit by hash 1000 files per commit with parent_commit, meta and deletes
  last, resumable by content, several roots in one push.
- `disk`: pod disk watchdog (exit 3 above a limit), FUSE mount guard.
- `threads`: thread caps from the cgroup CPU quota.
- `catalog`: catalog writes under the flock, json + gz from one serialisation, round-trip checks.
- `strict`: strict JSON by parsing.
- `work`: scaled timeouts, resumable step log, one-pass lookups."""

from __future__ import annotations

from r4r.hubio.catalog import catalog_lock, update_catalog
from r4r.hubio.disk import DiskWatchdog, assert_not_mount, disk_used
from r4r.hubio.push import Held, RootPush, preupload, push_roots, uploaded_op
from r4r.hubio.quota import call, install, log_counts
from r4r.hubio.reads import (
    BucketListing,
    RangeFile,
    bucket_download,
    fetch,
    footer_schema,
    repo_tree,
    stream,
)
from r4r.hubio.strict import strict_dumps, strict_loads, strict_ok
from r4r.hubio.threads import cap_threads, cpu_quota
from r4r.hubio.work import Steps, episode_files, scaled_timeout
from r4r.hubio.writes import BucketWriter, bucket_exists

__all__ = [
    "BucketListing", "BucketWriter", "DiskWatchdog", "Held", "RangeFile", "RootPush", "Steps",
    "assert_not_mount", "bucket_download", "bucket_exists", "call", "cap_threads", "catalog_lock",
    "cpu_quota", "disk_used", "episode_files", "fetch", "footer_schema", "install", "log_counts",
    "preupload", "push_roots", "repo_tree", "scaled_timeout", "stream", "strict_dumps", "strict_loads",
    "strict_ok", "update_catalog", "uploaded_op",
]  # fmt: skip
