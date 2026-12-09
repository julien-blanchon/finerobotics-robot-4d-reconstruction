"""Thread pools sized to the pod's CPU quota, not to the CPUs it can see.

HF Jobs pods see 64 CPUs (`os.cpu_count`, affinity) but have a quota of 8 (cgroup `cpu.max`):
BLAS / OpenMP / arrow / tokio (hf_xet) pools sized from 64 oversubscribe it (the SOMA-X fit ran
2-4x slower than its bench in production, 2026-12-03).

- `cpu_quota()`: the cgroup quota (v2 `cpu.max`, v1 `cpu.cfs_quota_us`), else the affinity.
- `thread_env(n)`: the env vars to export before Python starts (entry scripts:
  `eval "$(python -m r4r.hubio.threads)"`).
- `cap_threads(n)`: sets those vars (setdefault, unless `force`) and caps the pools already
  loaded in this process (pyarrow, torch, threadpoolctl when available). Call it first thing:
  OpenMP/BLAS read their env var once, at load."""

from __future__ import annotations

import contextlib
import math
import os
import sys
from pathlib import Path

CGROUP = Path("/sys/fs/cgroup")
VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS", "POLARS_MAX_THREADS")  # fmt: skip


def cpu_quota(cgroup: Path = CGROUP) -> int:
    """CPUs this process may use: ceil(quota / period) of the cgroup, else its affinity."""
    with contextlib.suppress(OSError, ValueError):
        quota, period = (cgroup / "cpu.max").read_text().split()[:2]
        if quota != "max":
            return max(1, math.ceil(int(quota) / int(period)))
    with contextlib.suppress(OSError, ValueError):
        quota = int((cgroup / "cpu" / "cpu.cfs_quota_us").read_text())
        period = int((cgroup / "cpu" / "cpu.cfs_period_us").read_text())
        if quota > 0:
            return max(1, math.ceil(quota / period))
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def thread_env(n: int | None = None, xet: int = 2) -> dict[str, str]:
    """Env vars capping every native pool to `n` threads (default: the quota) and tokio (hf_xet)
    to `xet` workers."""
    n = n or cpu_quota()
    return {**dict.fromkeys(VARS, str(n)), "TOKIO_WORKER_THREADS": str(xet)}


def cap_threads(n: int | None = None, xet: int = 2, force: bool = False) -> dict[str, str]:
    """Set the env (`thread_env`) and cap pools already loaded; returns the values in effect."""
    env = thread_env(n, xet)
    for k, v in env.items():
        if force:
            os.environ[k] = v
        else:
            os.environ.setdefault(k, v)
    n = int(os.environ["OMP_NUM_THREADS"])
    if "pyarrow" in sys.modules:
        import pyarrow

        pyarrow.set_cpu_count(n)
        pyarrow.set_io_thread_count(max(n, 8))  # I/O threads mostly wait on the network
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(n)
    if "numpy" in sys.modules:
        with contextlib.suppress(ImportError):
            from threadpoolctl import threadpool_limits

            threadpool_limits(n)
    return {k: os.environ[k] for k in env}


if __name__ == "__main__":
    for key, value in thread_env(int(sys.argv[1]) if len(sys.argv) > 1 else None).items():
        print(f"export {key}={value}")
