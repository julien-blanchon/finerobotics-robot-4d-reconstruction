"""Pushing many roots of one repo: pre-uploaded LFS, commits by hash, resumable by content.

What went wrong (2026-12-02/03): one finalize job hashed then uploaded 4.85 TB serially through the
mount (2.5 h, no commit); 20 commit-mode kpatch parts fought on 409/412 (204 retries); a push cut
short by a timeout had to be redone by hand; a retry after a meta commit refused its own files.

- `preupload()`: upload adds to the repo's LFS/xet storage without committing, `batch` per call;
  returns {path in repo: [sha256, size]}. Run it in parallel jobs over `shard()`s of the items.
- `uploaded_op()`: an add already in the repo's storage, committed by hash (the Hub refuses a
  pointer to a missing object, so a lost upload fails the commit instead of corrupting main).
- `push_roots()`: all roots of a repo in ONE chain of commits on `revision`, each naming its parent:
  data adds `per_commit` (1000) at a time, then every root's meta adds and deletes in the last
  commit. Resumable: for each root, every path changed under its prefix between the root's `pin`
  and the head must be one this push writes, with the same content (LFS sha256 / git blob id), or
  one it deletes, now gone: those are skipped; ANY other change holds the push (`Held`). A 429 on
  a commit is retried with the same parent (refused before it applied); another error restarts
  the push from the new head (`attempts`), which then skips what the earlier commits wrote."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from r4r.hubio import quota
from r4r.hubio.reads import file_id, repo_tree

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


class Held(RuntimeError):
    """Main changed since the pin in a way this push did not write: never overwritten."""


@dataclass
class RootPush:
    """One root's changes, computed against `pin` (the commit the export read)."""

    prefix: str
    adds: list[Any]  # CommitOperationAdd (local file, bytes, or `uploaded_op`)
    pin: str
    deletes: list[str] = field(default_factory=list)


def uploaded_op(path_in_repo: str, sha256: str, size: int) -> Any:
    """An LFS add whose bytes are already in the repo's storage (`preupload`), committed by hash."""
    from huggingface_hub import CommitOperationAdd
    from huggingface_hub.lfs import UploadInfo

    op = CommitOperationAdd(path_in_repo, b"")
    op.upload_info = UploadInfo(sha256=bytes.fromhex(sha256), size=int(size), sample=b"")
    op._upload_mode, op._is_uploaded = "lfs", True
    return op


def shard(items: Sequence[Any], part: int, parts: int) -> list[Any]:
    """Part `part` of `parts` of `items` (sorted first: every job computes the same split)."""
    return sorted(items)[part::parts]


def preupload(repo: str, ops: list[Any], batch: int = 128, hub: Any = None, repo_type: str = "dataset",
              log: Callable[[str], None] = print) -> dict[str, list]:  # fmt: skip
    """Upload `ops` (local-file adds) to the repo's storage, `batch` per call (few API calls per
    GB), no commit; {path in repo: [sha256 hex, size]}. Re-uploading a stored object is a no-op."""
    from huggingface_hub import HfApi

    hub = hub or HfApi()
    done: dict[str, list] = {}
    began, total = time.monotonic(), 0
    for k in range(0, len(ops), batch):
        chunk = ops[k : k + batch]
        quota.call(lambda chunk=chunk: hub.preupload_lfs_files(repo, additions=chunk, repo_type=repo_type),
                   f"preupload {k}")  # fmt: skip
        for op in chunk:
            if op._upload_mode != "lfs" or not op._is_uploaded:
                raise RuntimeError(
                    f"{op.path_in_repo}: upload mode {op._upload_mode}, uploaded {op._is_uploaded}"
                )
            done[op.path_in_repo] = [op.upload_info.sha256.hex(), op.upload_info.size]
            total += op.upload_info.size
        elapsed = max(time.monotonic() - began, 1e-9)
        log(
            f"preupload {len(done)}/{len(ops)}, {total / 1e9:.1f} GB, {total / 1e6 / elapsed:.0f} MB/s"
        )
    return done


def _git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _content(op: Any) -> bytes | None:
    src = op.path_or_fileobj
    if isinstance(src, bytes):
        return src
    if isinstance(src, (str, Path)) and Path(src).is_file():
        return Path(src).read_bytes()
    return None


def same_content(op: Any, on_main: str) -> bool:
    """Whether the add `op` writes exactly what main holds (`file_id` form)."""
    if on_main.startswith("sha256:"):
        return (
            getattr(op, "upload_info", None) is not None
            and op.upload_info.sha256.hex() == on_main[7:]
        )
    data = _content(op)  # a small git file (meta/info.json, stats.json)
    return data is not None and on_main == f"git:{_git_blob(data)}"


def resume_check(repo: str, root: RootPush, head: str, hub: Any = None, cache: Path | None = None,
                 repo_type: str = "dataset") -> tuple[set[str], set[str]]:  # fmt: skip
    """(adds already on `head` as this push writes them, deletes already done) for `root`; raises
    `Held` when any other path under the root's prefix changed between its pin and `head`."""
    if root.pin == head:
        return set(), set()
    prefix = root.prefix.strip("/")
    before = {
        e["path"]: file_id(e) for e in repo_tree(repo, root.pin, prefix, cache, hub, repo_type)
    }
    now = {e["path"]: file_id(e) for e in repo_tree(repo, head, prefix, cache, hub, repo_type)}
    changed = sorted(p for p in before.keys() | now.keys() if before.get(p) != now.get(p))
    adds = {op.path_in_repo: op for op in root.adds}
    deletes = set(root.deletes)
    skip, gone, other = set(), set(), []
    for p in changed:
        if p in adds and p in now and same_content(adds[p], now[p]):
            skip.add(p)
        elif p in deletes and p not in now:
            gone.add(p)
        else:
            other.append(p)
    if other:
        raise Held(f"{repo}: {len(other)} paths under {prefix or '/'} changed since {root.pin[:8]} "
                   f"that this push does not write as main has them ({other[:3]}): held")  # fmt: skip
    return skip, gone


def default_is_meta(path: str) -> bool:
    return "/meta/" in f"/{path}"


def plan_commits(data: list[Any], last: list[Any], per_commit: int = 1000) -> list[list[Any]]:
    """`data` in chunks of `per_commit`, then `last` (meta adds + deletes) as the final commit."""
    batches = [data[k : k + per_commit] for k in range(0, len(data), per_commit)]
    if last:
        batches.append(last)
    return batches


def _commit_429(
    hub: Any, repo: str, sleep: Callable[[float], object] | None = None, **kwargs: Any
) -> Any:
    sleep = sleep or time.sleep
    for attempt in range(10):
        quota.PAUSE.wait(sleep)
        try:
            return hub.create_commit(repo, **kwargs)
        except Exception as error:
            if quota.status_of(error) != 429 or attempt == 9:
                raise
            headers = getattr(getattr(error, "response", None), "headers", {}) or {}
            print(
                f"commit: 429, again in {quota.PAUSE.hit(quota.retry_after(headers)):.0f} s",
                flush=True,
            )
    raise AssertionError("unreachable")


def _check_roots(roots: list[RootPush]) -> None:
    prefixes = [r.prefix.strip("/") for r in roots]
    for i, a in enumerate(prefixes):
        for b in prefixes[i + 1 :]:
            if a == b or not a or not b or a.startswith(b + "/") or b.startswith(a + "/"):
                raise ValueError(f"overlapping roots in one push: {a!r} {b!r}")
    for r in roots:
        p = r.prefix.strip("/")
        if bad := [
            x
            for x in [*(op.path_in_repo for op in r.adds), *r.deletes]
            if p and not x.startswith(p + "/")
        ]:
            raise ValueError(f"{p}: writes outside the root ({bad[:3]})")


def push_roots(repo: str, roots: list[RootPush], message: str, description: str = "", per_commit: int = 1000,
         hub: Any = None, cache: Path | None = None, revision: str = "main", repo_type: str = "dataset",
         is_meta: Callable[[str], bool] = default_is_meta, attempts: int = 3, dry_run: bool = False,
         sleep: Callable[[float], object] | None = None) -> dict:  # fmt: skip
    """Every root of `repo` in one chain of commits (module doc). Returns {before, after, commits,
    files, deleted, skipped, push_s}; `after` is the new head (move tags yourself)."""
    from huggingface_hub import CommitOperationDelete, HfApi

    _check_roots(roots)
    hub = hub or HfApi()
    sleep = sleep or time.sleep
    began = time.monotonic()
    commits: list[str] = []
    first_head = None
    for attempt in range(attempts):
        head = quota.call(
            lambda: hub.repo_info(repo, repo_type=repo_type, revision=revision).sha, "head"
        )
        first_head = first_head or head
        data, meta, deletes, skipped = [], [], [], 0
        for root in roots:
            skip, gone = resume_check(repo, root, head, hub, cache, repo_type)
            if skip or gone:
                print(
                    f"{root.prefix}: {len(skip)} adds and {len(gone)} deletes already on {revision}: skipped",
                    flush=True,
                )
            skipped += len(skip) + len(gone)
            for op in root.adds:
                if op.path_in_repo not in skip:
                    (meta if is_meta(op.path_in_repo) else data).append(op)
            deletes += [CommitOperationDelete(p) for p in root.deletes if p not in gone]
        batches = plan_commits(data, meta + deletes, per_commit)
        if dry_run:
            return {
                "repo": repo,
                "before": head,
                "batches": [len(b) for b in batches],
                "skipped": skipped,
            }
        parent = head
        try:
            for k, batch in enumerate(batches):
                info = _commit_429(hub, repo, sleep=sleep, repo_type=repo_type, operations=batch, revision=revision,
                                   parent_commit=parent, commit_message=f"{message} ({k + 1}/{len(batches)})",
                                   commit_description=description[:4000])  # fmt: skip
                commits.append(info.oid)
                parent = info.oid
                print(f"commit {k + 1}/{len(batches)}: {len(batch)} files {info.oid}", flush=True)
        except Exception as error:
            if attempt == attempts - 1 or quota.status_of(error) in (400, 401, 403, 404):
                raise
            print(
                f"push {repo}: {type(error).__name__}: {str(error)[:200]}; resuming from the new head",
                flush=True,
            )
            sleep(30 * (attempt + 1))
            continue
        return {"repo": repo, "roots": [r.prefix for r in roots], "before": first_head, "after": parent,
                "commits": commits, "files": len(data) + len(meta), "deleted": len(deletes), "skipped": skipped,
                "push_s": round(time.monotonic() - began, 1)}  # fmt: skip
    raise AssertionError("unreachable")
