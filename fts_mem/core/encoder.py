"""Deterministic text-to-hypervector encoder using shared slot vectors."""

from __future__ import annotations

import hashlib
import math


def encode_text(text, dim=None, seed_offset=""):
    """Encode text into its D-dimensional hypervector representation.

    Shared slot vectors guarantee that two strings containing the same
    character or bigram will accumulate constructive signal in the same
    dimensions.  Long inputs are truncated to a configurable limit
    (default 8192 chars, overridable via HOLO_MEM_MAX_CONTENT env var).
    """
    from fts_mem.core.config import get_config, MAX_CONTENT_LENGTH

    d = dim or get_config().dimensions
    limit = get_config().max_content  # respects HOLO_MEM_MAX_CONTENT env var
    content = text[:limit]

    fp = hashlib.sha256(("holoenc_v1" + seed_offset).encode()).hexdigest()[:8]

    acc_r = [0.0] * d
    acc_i = [0.0] * d

    n_hits = max(4, (d + 7) // 10)  # dims touched by each feature slot

    def _add_slot(features, scale):
        """Add a fixed slot vector for features to every dimension."""
        raw = hashlib.sha256((f"slot:{fp}:{features}").encode()).digest()

        for k in range(n_hits):
            idx = (raw[k % len(raw)] ^ (k << 13)) % d
            sign = 1 if raw[(k + 3) % len(raw)] & 0x80 else -1
            mag = ((raw[(k * 5 + 2) % len(raw)]) / 255.0) * 3.0

            acc_r[idx] += sign * mag * scale
            acc_i[idx] -= sign * mag * scale * 0.7

    for ch in set(content):
        _add_slot(f"ch:{ch}", 0.6)

    bis: list[str] = []
    for j in range(len(content) - 1):
        b = content[j : j + 2]  # bigrams from this text
        if b not in bis:  # unique bigrams only
            bis.append(b)

    for b in bis:
        _add_slot(f"bi:{b}", 0.4)

    result = []
    for i in range(d):
        r_m, i_m = acc_r[i], acc_i[i]  # real & imag accumulators
        if r_m == 0 and i_m == 0:
            alt = hashlib.sha256(f"deg:{fp}:{i}".encode()).digest()
            ang = int.from_bytes(alt[:4], "little") / (2**32) * 2.0 * math.pi
            result.append(complex(math.cos(ang), math.sin(ang)))
        else:
            mag = math.sqrt(r_m**2 + i_m**2)
            r_n = max(-1.0, min(1.0, r_m / mag))
            i_n = max(-1.0, min(1.0, i_m / mag))
            result.append(complex(r_n, i_n))

    return result
