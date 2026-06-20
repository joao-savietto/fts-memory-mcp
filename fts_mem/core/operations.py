"""Vector operations for holographic memory.

Provides normalisation, superposition (bundling), and dot product
used across substrate, plasticity, and retrieval modules.
"""

from __future__ import annotations

import numpy as np


def _v(v) -> np.ndarray:
    """Convert a Python list to flat complex64 numpy array."""
    if isinstance(v, np.ndarray):
        return v if v.dtype == np.complex64 else v.astype(np.complex64)
    return np.array(v, dtype=np.complex64)


def normalize(vec: list[complex]) -> list[complex]:
    """Project each element of ``vec`` onto the unit circle in C."""
    arr = _v(vec) + 1e-24
    mags = np.abs(arr)
    mags[mags < 1e-8] = 1.0
    return (arr / mags).tolist()


def superposition(vecs: list[list[complex]]) -> list[complex]:
    """Add a collection of hypervectors (real-valued bundling).

    The result is *not* on the unit circle — use :func:`normalize` after
    if a valid FHRR vector is needed for binding.
    """
    if not vecs:
        return [0j] * 1024
    stack = np.stack([_v(v) for v in vecs], axis=0)
    return (np.sum(stack, axis=0)).tolist()


def dot_product(a: list[complex], b: list[complex]) -> complex:
    """Complex dot product (no conjugation)."""
    va = _v(a)
    vb = _v(b)
    return complex(np.sum(va * vb))
