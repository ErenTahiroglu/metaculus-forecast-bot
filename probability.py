"""Probability post-processing shared by the bot, the gateway and the external bridge.

Two different operations, deliberately separate:
- normalization (our own model output): any finite non-negative vector is
  rescaled and floored; see floor_and_normalize(..., strict_sum=None);
- validation (a candidate from someone else): the vector must already be a
  distribution (sum within strict_sum of 1), otherwise it is rejected, not repaired.
"""
from __future__ import annotations

import math

MAX_OPTIONS = 100


def _check_number(p) -> float:
    if p is None or isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p):
        raise ValueError(f"invalid probability {p!r}")
    if p < 0:
        raise ValueError(f"negative probability {p!r}")
    return float(p)


def floor_and_normalize(probs, floor: float, strict_sum: float | None = None) -> list[float]:
    """Probabilities summing to 1 with every entry >= floor: p_i = floor + (1 - n*floor) * q_i / sum(q)."""
    probs = list(probs)
    n = len(probs)
    if n < 2 or n > MAX_OPTIONS:
        raise ValueError(f"need 2..{MAX_OPTIONS} options, got {n}")
    if not 0 <= floor * n < 1:
        raise ValueError("floor too large for the number of options")
    q = [_check_number(p) for p in probs]
    if strict_sum is not None and any(x > 1 for x in q):
        raise ValueError("probability above 1")
    try:
        total = math.fsum(q)
    except OverflowError:
        raise ValueError("sum overflowed")
    if not math.isfinite(total):
        raise ValueError("sum overflowed")
    if strict_sum is not None and abs(total - 1) > strict_sum:
        raise ValueError(f"probabilities sum to {total:.4f}, not 1")
    if total <= 0:
        if strict_sum is not None:
            raise ValueError("all probabilities are zero")
        q, total = [1.0] * n, float(n)
    return [floor + (1 - n * floor) * x / total for x in q]


def clip_binary(p, lo: float = 0.03, hi: float = 0.97) -> float:
    x = _check_number(p)
    if x > 1:
        raise ValueError(f"probability above 1: {p!r}")
    return min(max(x, lo), hi)
