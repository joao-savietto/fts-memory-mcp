"""Plasticity — Hebbian reinforcement and temporal forgetting curves.

Implements two complementary mechanisms inspired by neuroscience:

* Reinforcement (Hebbian learning):  "cells that fire together wire together" --
  glyphs retrieved often get their magnitude boosted, sharpening recall over time.

* Temporal decay (Ebbinghaus curve):  unused memories fade exponentially; glyph
  magnitudes below a configurable threshold are pruned cleanly.

Together these create a self-organizing memory that continually focuses on
what matters while shedding noise.
"""

from __future__ import annotations

import math


def reinforce(magnitude: float, boost: float = 0.1) -> float:
    """Apply Hebbian reinforcement — boost magnitude after retrieval.

    Args:
        magnitude: current glyph magnitude in ``[0, inf)``, typically 1.0.
        boost: additive increment per access (``0 < boost <= 1``).

    Returns:
        New capped magnitude (max ``2.0`` to prevent runaway growth).
    """
    return min(magnitude + boost, 2.0)


def decay(
    magnitude: float,
    last_accessed_epoch: float,
    hours_since_access: float | None = None,
    rate_day: float = 0.05,
) -> float:
    """Apply exponential temporal decay (Ebbinghaus forgetting curve).

    Implements ``m(t) = m0 * exp(-lambda * t/24h)`` where ``t`` is hours since
    the glyph was last accessed and ``rate_day`` is the daily decay constant.

    Args:
        magnitude: current magnitude.
        last_accessed_epoch: POSIX timestamp of most recent access (ignored if
            ``hours_since_access`` is provided).
        hours_since_access: explicit override for time elapsed since last access.
        rate_day: decay constant per day; a value of 0.05 means approx. 23 %
            decay after one full day of no accesses.

    Returns:
        Post-decay magnitude (minimum zero).
    """
    if hours_since_access is None:
        now = _utc_now_epoch()
        hours_since_access = (now - last_accessed_epoch) / 3600.0

    return max(magnitude * math.exp(-rate_day * hours_since_access / 24.0), 0.0)


def should_prune(magnitude: float, threshold: float = 0.15) -> bool:
    """Return ``True`` if a glyph's magnitude is below the pruning threshold."""
    return magnitude < threshold


def _utc_now_epoch() -> float:
    import time as _time

    return _time.time()
