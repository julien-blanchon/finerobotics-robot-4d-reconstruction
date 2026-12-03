"""Strict JSON (what the viewer accepts): no NaN / Infinity, checked by parsing, never by a
substring search ("NaN" inside a string value is fine: the 2026-12-02 SOMA-X redo's records
said "... are NaN" and a substring check failed a good root)."""

from __future__ import annotations

import json
import math
from typing import Any


def _refuse(constant: str) -> None:
    raise ValueError(f"non-JSON constant {constant}")


def strict_loads(text: str | bytes) -> Any:
    """`json.loads` refusing NaN / Infinity / -Infinity (raises ValueError)."""
    return json.loads(text, parse_constant=_refuse)


def strict_ok(text: str | bytes) -> bool:
    try:
        strict_loads(text)
    except ValueError:
        return False
    return True


def strict_dumps(value: Any, **kwargs: Any) -> str:
    """`json.dumps` refusing non-finite floats (raises ValueError with the first offending path)."""
    try:
        return json.dumps(value, allow_nan=False, **kwargs)
    except ValueError:
        bad = nonfinite(value)
        raise ValueError(f"non-finite floats at {bad[:5]}") from None


def nonfinite(value: Any, path: str = "$") -> list[str]:
    """JSON paths of every non-finite float in `value`."""
    if isinstance(value, float):
        return [] if math.isfinite(value) else [path]
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in nonfinite(v, f"{path}.{k}")]
    if isinstance(value, (list, tuple)):
        return [p for i, v in enumerate(value) for p in nonfinite(v, f"{path}[{i}]")]
    return []
