"""HRR binding and unbinding via FFT-based circular convolution.

Binding folds two hypervectors together so the result is related to both
but looks like noise compared to either operand alone (non-commutative).

Unbinding recovers one operand, given the bound result and the other operand.
"""

from __future__ import annotations

import numpy as np


def _v(v) -> np.ndarray:
    """Convert a Python list of complex/float into flat complex64 numpy array."""
    if isinstance(v, np.ndarray):
        return v if v.dtype == np.complex64 else v.astype(np.complex64)
    return np.array(v, dtype=np.complex64)


def bind(a: list[complex], b: list[complex]) -> list[complex]:
    """Circular convolution via FFT (bind/a.b).

    bind(a, b) = IFFT(FFT(a) * FFT(b))

    The result has the same length as the inputs.  Binding is
    approximately non-commutative: ``bind(a,b) != bind(b,a)``.
    """
    fa = np.fft.fft(_v(a))
    fb = np.fft.fft(_v(b))
    result = np.fft.ifft(fa * fb)
    return result.tolist()


def unbind(ab: list[complex], a: list[complex]) -> list[complex]:
    """Inverse circular convolution (unbind).

    Given ``ab = bind(a, b)``, returns an approximation of ``b``.
    Computed as IFFT(FFT(ab) / FFT(a)) per-dimension.
    """
    fab = np.fft.fft(_v(ab))
    fa = np.fft.fft(_v(a))
    denom = np.abs(fa)
    denom[denom < 1e-6] = 1e-6  # guard underflow
    result_fft = fab * np.conj(fa) / (denom**2 + 1e-10)
    return np.fft.ifft(result_fft).tolist()


def cosine_similarity(a: list[complex], b: list[complex]) -> float:
    """Cosine similarity between two complex hypervectors.

    For complex vectors returns ``cos(θ)`` where ``θ`` is the phase angle
    between them, normalised by magnitude. Range: ``[-1, 1]``.
    """
    va = _v(a)
    vb = _v(b)
    dot_real = np.sum(va * np.conj(vb)).real
    mag_a = np.linalg.norm(va)
    mag_b = np.linalg.norm(vb)
    if mag_a < 1e-10 or mag_b < 1e-10:
        return 0.0
    return float(dot_real / (mag_a * mag_b))
