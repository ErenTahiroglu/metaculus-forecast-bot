"""Probability post-processing shared by the bot and the external bridge."""
from __future__ import annotations

import math


def floor_and_normalize(probs: list[float], floor: float) -> list[float]:
    """Return probabilities that sum to 1 with every entry >= floor.

    Floor-then-normalize (the previous method) can push entries back below the
    floor: [0.9, 0.1, 0] with floor 0.01 gave 0.0099 for the last option. This
    mixes the clean distribution with the floor instead:
    p_i = floor + (1 - n*floor) * q_i / sum(q), which keeps the guarantee exactly.
    """
    n = len(probs)
    if n == 0:
        raise ValueError("no probabilities")
    if not 0 <= floor * n < 1:
        raise ValueError("floor too large for the number of options")
    q = []
    for p in probs:
        if p is None or isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or p < 0:
            raise ValueError(f"invalid probability {p!r}")
        q.append(float(p))
    total = sum(q)
    if total <= 0:
        q, total = [1.0] * n, float(n)
    return [floor + (1 - n * floor) * x / total for x in q]


def clip_binary(p: float, lo: float = 0.03, hi: float = 0.97) -> float:
    if p is None or isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError(f"invalid probability {p!r}")
    return min(max(float(p), lo), hi)
