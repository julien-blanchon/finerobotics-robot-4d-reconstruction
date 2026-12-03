# Migrating the ego pipelines to `r4r.hubio`

`src/r4r/hubio/` (branch `ego-io`, based on `ego-d` 3c6acfea) collects the Hub and bucket I/O
fixes that the export (`ego-d`), lens (`ego-lens`) and SOMA-X (`ego-somax`) pipelines each wrote
after failing on large roots (2026-12-02/03). Nothing running uses it yet. Adopt it per pipeline,
between campaigns, with a new bundle. Never swap the code under a running supervisor or job.

## The lessons and where each one lives

| lesson | module | API |
|---|---|---|
| The API quota is 3000 req / 5 min, shared by all our jobs | `quota` | `install()` counts every `huggingface_hub` request by class (api / resolve / other), and a 429 pauses every thread in the process (`PAUSE`, with jitter). `call(fn)` retries idempotent calls. `log_counts()` prints one line per job. |
| No `hf_hub_download` per xet file (each one costs an /api call) | `reads` | `fetch()` (resolve HEAD, then one streamed CDN GET), `RangeFile`, `footer_schema()` (one 256 KiB range). These make 0 /api calls, and resolver HEADs are spaced (`HUBIO_RESOLVE_INTERVAL`). |
| Cached and complete listings | `reads` | `repo_tree()` caches on disk when the revision is a sha. `BucketListing(expect=, min_count=)` raises on an empty or short listing. |
| Never read or write through the bucket FUSE mount (its cache counts toward the 50 GB pod disk) | `reads`, `writes`, `disk` | `bucket_download()` makes one call per 1000 files. `stream()` keeps at most 2 batches on disk. `BucketWriter` makes one `batch_bucket_files` call per N files or T seconds, verifies with one paths-info call, then deletes the local files. `assert_not_mount()` refuses mount paths. |
| Disk watchdog | `disk` | `DiskWatchdog(limit_gb=42)` measures `/work`, `/venv`, `/tmp` and the dirs in `HUBIO_MOUNT_CACHE`, logs every minute, and exits 3 above the limit. |
| Push | `push` | `preupload()` and `shard()` (for parallel pre-upload jobs), `uploaded_op()`, `push_roots(repo, [RootPush...])`. One commit chain carries every root of the repo: 1000 files per commit, each with `parent_commit`, and meta plus deletes in the last commit. A 429 on a commit is retried with the same parent. Any other failure restarts from the new head. Resume compares content per root prefix (LFS sha256 or git blob id). Any other change since the pin raises `Held`. |
| Timeouts and O(N²) | `work` | `scaled_timeout(units, per_unit_s)` with `hf_timeout()`, the `Steps` resumable log, and `episode_files()` / `first_index()` (one pass). |
| Thread oversubscription (pods see 64 CPUs but get a quota of 8) | `threads` | `cpu_quota()` reads cgroup `cpu.max`. `cap_threads()` caps BLAS, OpenMP, arrow, torch and tokio/xet. In shell: `eval "$(python -m r4r.hubio.threads)"`. |
| Catalog writes | `catalog` | `update_catalog(mutate)` runs under the `catalog_lock()` flock on `/tmp/blanchon1/merge/catalog.lock` (the same lock as `flock(1)`). It re-reads json and gz inside the lock and requires them to agree. It writes both from one compact serialisation (`(',',':')`, ASCII, strict, no newline) after a byte round-trip check, in one batch call, only if their hashes are unchanged, then reads them back. |
| Strict JSON | `strict` | `strict_loads()` / `strict_ok()` parse the text (never search it for "NaN"). `strict_dumps()` names the offending path. |

## Helper-by-helper map

### Export (`ego-d`: `jupiter/hf/ego_export.py`, `ego_campaign.py`, `ego_catalog.py`)

| current | replace with | note |
|---|---|---|
| `_hub_retry` | `quota.call` | `_hub_retry` retried every error, including 404 and 412. `call` retries only 429, 5xx and connection errors. |
| `_commit_429` | built into `push.push_roots` | |
| `_uploaded_op` | `push.uploaded_op` | identical |
| `job_preupload` inner loop | `push.preupload(repo, ops, batch=128)` | Launching the jobs (`_preupload`) stays in the pipeline. Use `push.shard` for the split. |
| `push()` commit loop, resume (`moved_files` + `_lfs_ids`) | `push.push_roots(repo, [RootPush(prefix, adds, pin, deletes)])` | The `pre-ego` branch, the `v3.0` tag move and `_root_operations` stay in the pipeline. Two changes: resume is stricter, because any change under the root since the pin holds the push. And a retry after the meta commit now matches the git files instead of refusing. |
| `_list_parts`, `_meta_files` | `reads.BucketListing(bucket, prefix, expect=names)` | |
| `_download_parts`, `finalize(fetch=…)` batches | `reads.bucket_download`, `reads.stream(…, reads.bucket_fetcher(bucket))` | |
| `_MetaStore.put` (one batch per file) | `writes.BucketWriter(every_files=…)` with the manifest as `put(bytes, …)` | |
| `_drop_lost_pieces` (reads parts through the mount) | `BucketListing` plus `bucket_download` of the json halves | |
| `_retype_staged` (`mountio.copy` both ways) | the somax `_retype_api` pattern: `stream` + `BucketWriter` | |
| `_disk_used`, `_disk_watchdog` | `disk.disk_used`, `disk.DiskWatchdog(...).start()` | Set `HUBIO_MOUNT_CACHE` if the mount cache dir is known. |
| `_resolve_get`, `footer_schema` | `reads.footer_schema` (shared `quota.PAUSE`) | |
| `root_check` `hf_hub_download` of info and stats | `reads.fetch` | |
| `strict_ok`, `strict_json` | `strict.strict_ok`, `strict.strict_loads` | The old `strict_ok` skipped parsing when the text had no "NaN" substring. That was harmless, and it is gone now. |
| `episode_files` | `work.episode_files` | identical |
| `ego_catalog.py` (fcntl lock + two `hf buckets cp`) | `catalog.update_catalog(mutate)` | Writes json and gz in one call. |
| `catalog_write` / `flock … catalog_repin_dead.py` | unchanged (external tool), same lock file | |
| `ego_entry.sh` thread exports | `eval "$(python -m r4r.hubio.threads)"` | |

### SOMA-X (`ego-somax`: `jupiter/hf/ego_somax.py`, `somax_campaign.py`)

| current | replace with |
|---|---|
| `_fetch`, `_fetch_all` | `reads.fetch`, or `reads.stream(paths, reads.repo_fetcher(repo, rev))` |
| `_from_bucket` | `reads.bucket_download` (or `stream` for bounded disk) |
| `_in_bucket` | `writes.bucket_exists` |
| `_to_bucket`, `job_convert` `flush()` (`BATCH_FILES`/`BATCH_SECONDS`) | `writes.BucketWriter(every_files=4, every_s=120)`, which also verifies |
| `_retype_api` | `stream` (bucket fetcher) → `retype_file` → `BucketWriter(delete_local=True)` |
| `push`, `already_pushed`, `file_ids`, `local_id` | `push.push_roots` (same content rule, per prefix; `repo_tree` caches the pin listing) |
| `commits_since` (commit-title scan) | not needed: the content check covers it |
| `_init` torch threads, `ego_entry.sh` caps | `threads.cap_threads()` |
| `somax_campaign.retryable` / `run(retry=)` 429 pause (330 s × attempt) | `quota.call` (Retry-After aware, jittered). Pausing the whole repo stays in the driver. |
| `_catalog` | `catalog.update_catalog` |
| root-check "NaN" record check (12f769c3) | `strict.strict_ok` |

### Lens (`ego-lens`: `jupiter/hf/ego_export.py`, `src/r4r/ego/stereo_rows.py`)

| current | replace with |
|---|---|
| `stereo_rows.RangeFile`, `RESOLVE_INTERVAL` | `reads.RangeFile`, `HUBIO_RESOLVE_INTERVAL` (or set `reads.RESOLVE_INTERVAL`) |
| kpatch download through `RangeFile` (block 2**25) | `reads.fetch` (one streamed GET) |
| `_hub_retry`, `_ids`, `_ids_chunked` | `quota.call`, `reads.repo_tree` (one listing per revision, cached) |
| `_uploaded_op`, kpatch `--preupload` upload loop | `push.uploaded_op`, `push.preupload` |
| `kpatch_commit`, `_commit_on_head` | `push.push_roots` (`RootPush(path, ops, expect)`). Data then meta in one call, or as two calls as today. |
| `footer_schema`, `root_check` | `reads.footer_schema` |
| `strict_ok`, `strict_json` | `strict.*` |
| `after_kpatch.sh` / `after2.sh` catalog step (`flock -w 3600`) | `catalog.update_catalog`, or keep the scripts: the lock is the same |

## Order of adoption

1. Read-only helpers first, in any pipeline (they cannot corrupt a repo): `quota.install()` and
   `log_counts()` in every job entry point, `reads.*` in place of `hf_hub_download` and footer reads,
   `strict.*`, `threads.cap_threads()`.
2. Bucket I/O in jobs: `BucketWriter`, `bucket_download`, `stream`, `DiskWatchdog`. Validate on
   one trial run with `assert_not_mount` around any remaining `/bucket/...` path.
3. Push: `push_roots` on a trial repo first. Then try one real root while no other writer holds
   the repo. Check that the commit chain and the resume match today's behaviour with
   `push_roots(..., dry_run=True)`. The dry run reports the batches and the skipped files, and
   makes no commit.
4. Catalog: switch `ego_catalog.py` / `_catalog` to `update_catalog` while nothing else writes the
   catalog.

## Tests and limits

- `tests/hubio/test_push.py`, `tests/hubio/test_io.py`: 25 focused tests with a mocked Hub (no network).
  Run them with `PYTHONPATH=src:. python -m pytest tests/hubio`.
- `tests/hubio/smoke_large_root.py` is a read-only test against a real root. On 2026-12-03,
  `finerobotics/human-1m-100k` was at main `ec4b146a`, root `datasets/22310db8-stereo-1200p`. The run listed the
  first data chunk (1000 files, a second listing came from the cache), read 50 footers in 6 s, and streamed
  50 files (4.06 GB) at 135 MB/s in batches of 10, with a peak disk of 0.83 GB and nothing left on disk. It
  made 3 /api calls, 100 resolver HEADs and no 429s.
- The FUSE mount's cache directory in HF Jobs pods is not known here. Until it is, `DiskWatchdog` cannot
  see it, so the protection is to not use the mount (`assert_not_mount`).
- `catalog_lock` is a flock on node-local `/tmp`, so it serialises writers on one login node only.
- `quota` counts requests sent through `huggingface_hub`'s client and the `reads` helpers. Transfers by
  hf_xet (Rust) are not counted; their /api token calls are.
