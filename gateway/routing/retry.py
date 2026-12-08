"""Exponential backoff with full jitter (AWS Architecture Blog, "Exponential Backoff and Jitter")."""

from __future__ import annotations

import random


def backoff_s(attempt: int, base_ms: float, max_ms: float, rng: random.Random | None = None) -> float:
    """Delay before retry number `attempt` (1 = first retry): uniform in [0, min(max, base * 2^(attempt-1))].

    Full jitter spreads retries from many clients evenly, so a recovering backend isn't hit by a
    synchronized wave of retries at exactly base, 2*base, 4*base...
    """
    if attempt < 1:
        return 0.0
    cap = min(max_ms, base_ms * (2 ** (attempt - 1)))
    return (rng or random).uniform(0, cap) / 1000.0
