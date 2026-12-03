"""The shared Hub API quota: 3000 requests / 5 min for every job and agent on the org's token.

What went wrong (2026-12-02/03): ~190 convert jobs each calling `hf_hub_download` (one /api
xet-token call per xet file) kept the quota at 0 for hours; 64 footer threads hit 429 together
and crashed a guard; ~57 kpatch jobs did the same to the lens pass; bucket syncs failed silently.

- `install()`: counts every request `huggingface_hub` sends, by class (`api`, `resolve`, `other`),
  and turns every 429 it sees into a process-wide pause (`PAUSE`), so all threads back off
  together. Idempotent; called by every helper of this package.
- `PAUSE`: a shared "nobody calls before t" clock; `hit(delay)` adds jitter (so several jobs that
  were throttled together do not come back in the same second).
- `call(fn, what)`: `fn()` again after 429s (waiting out Retry-After / RateLimit `t=`) and transient
  errors (5xx, connection resets) with jittered exponential backoff; anything else is raised.
- `counts()` / `log_counts()`: the per-process counter, printed as one line (log it per job)."""

from __future__ import annotations

import random
import re
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

DEFAULT_429_S = 60.0  # no Retry-After / RateLimit header
JITTER = 0.25  # up to +25 % on every pause
TRIES = 10


class Pause:
    """A process-wide "no Hub call before `until`" (monotonic clock), shared by all threads."""

    def __init__(self) -> None:
        self.until = 0.0
        self.lock = threading.Lock()
        self.hits = 0

    def hit(self, delay: float) -> float:
        """Push the pause to at least `delay` (+ jitter) from now; returns the jittered delay."""
        jittered = delay * (1 + random.uniform(0, JITTER)) + 1
        with self.lock:
            self.until = max(self.until, time.monotonic() + jittered)
            self.hits += 1
        return jittered

    def wait(self, sleep: Callable[[float], object] | None = None) -> float:
        """Sleep until the pause is over; returns the seconds slept."""
        sleep = sleep or time.sleep
        left = self.until - time.monotonic()
        if left > 0:
            sleep(left)
            return left
        return 0.0


PAUSE = Pause()
_COUNTS: dict[str, int] = {"api": 0, "resolve": 0, "other": 0, "429": 0}
_COUNT_LOCK = threading.Lock()
_STARTED = time.monotonic()
_INSTALLED = [False]


def classify(url: str) -> str:
    """`api` (counts against the 3000 / 5 min), `resolve` (the resolver: its own shared limit),
    or `other` (CDN, xet CAS, buckets' data plane)."""
    if "/api/" in url:
        return "api"
    if "/resolve/" in url:
        return "resolve"
    return "other"


def count(kind: str, n: int = 1) -> None:
    with _COUNT_LOCK:
        _COUNTS[kind] = _COUNTS.get(kind, 0) + n


def counts() -> dict[str, float]:
    with _COUNT_LOCK:
        out: dict[str, float] = dict(_COUNTS)
    minutes = max((time.monotonic() - _STARTED) / 60, 1e-9)
    out["api_per_min"] = round(out["api"] / minutes, 2)
    return out


def log_counts(prefix: str = "hubio") -> str:
    """One line with this process's Hub request counts (print it per job, e.g. every few minutes
    and at exit: the shared quota is everyone's)."""
    c = counts()
    line = (f"{prefix}: api calls {c['api']} ({c['api_per_min']}/min), resolve {c['resolve']}, "
            f"other {c['other']}, 429 {c['429']}")  # fmt: skip
    print(line, flush=True)
    return line


def retry_after(headers: dict | object) -> float:
    """Seconds to wait from a 429's headers: Retry-After, else RateLimit `t=`, else 60."""
    get = getattr(headers, "get", None)
    after = get("Retry-After") if get else None
    if after and str(after).strip().isdigit():
        return float(after)
    m = re.search(r"t=(\d+)", (get("RateLimit") if get else "") or "")
    return float(m.group(1)) if m else DEFAULT_429_S


def _on_request(request) -> None:  # noqa: ANN001
    PAUSE.wait()
    count(classify(str(request.url)))


def _on_response(response) -> None:  # noqa: ANN001
    if response.status_code == 429:
        count("429")
        PAUSE.hit(retry_after(response.headers))


def install() -> None:
    """Count and pause every `huggingface_hub` request (its shared httpx client). Idempotent."""
    if _INSTALLED[0]:
        return
    import httpx
    from huggingface_hub import set_client_factory
    from huggingface_hub.utils._http import hf_request_event_hook

    def factory() -> httpx.Client:
        return httpx.Client(event_hooks={"request": [hf_request_event_hook, _on_request],
                                         "response": [_on_response]},
                            follow_redirects=True, timeout=None)  # fmt: skip

    set_client_factory(factory)
    _INSTALLED[0] = True


def status_of(error: BaseException) -> int | None:
    """The HTTP status behind `error` (huggingface_hub / httpx errors), else None."""
    response = getattr(error, "response", None)
    code = getattr(response, "status_code", None)
    if isinstance(code, int):
        return code
    m = re.search(r"\b(429|5\d\d)\b", str(error)[:300])
    return int(m.group(1)) if m else None


def transient(error: BaseException) -> bool:
    """429, 5xx, or a connection-level failure (reset, timeout): worth another try."""
    code = status_of(error)
    if code is not None:
        return code == 429 or code >= 500
    name = type(error).__name__
    return isinstance(error, (ConnectionError, TimeoutError)) or any(
        k in name for k in ("Timeout", "ConnectError", "RemoteProtocol", "ReadError", "NetworkError"))  # fmt: skip


def call[T](fn: Callable[[], T], what: str = "hub call", tries: int = TRIES,
         sleep: Callable[[float], object] | None = None) -> T:  # fmt: skip
    """`fn()` again after a 429 (everyone waits: `PAUSE`) or a transient error (jittered
    exponential backoff, 5 s .. 5 min); any other error is raised at once. Only for idempotent
    calls (a commit is safe to repeat on 429: refused before it applied, same parent)."""
    install()
    sleep = sleep or time.sleep
    for attempt in range(tries):
        PAUSE.wait(sleep)
        try:
            return fn()
        except Exception as error:
            if not transient(error) or attempt == tries - 1:
                raise
            if status_of(error) == 429:
                headers = getattr(getattr(error, "response", None), "headers", {}) or {}
                delay = PAUSE.hit(retry_after(headers))
            else:
                delay = min(300.0, 5.0 * 2**attempt) * (1 + random.uniform(0, JITTER))
            print(f"{what}: {type(error).__name__}: {str(error)[:160]}; again in {delay:.0f} s "
                  f"({attempt + 1}/{tries})", flush=True)  # fmt: skip
            sleep(max(0.0, delay - max(0.0, PAUSE.until - time.monotonic())))
    raise AssertionError("unreachable")
