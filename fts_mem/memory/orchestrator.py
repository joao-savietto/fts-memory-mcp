"""High-level FTS memory API.

FTSMemory coordinates storage, retrieval and decay - the public
surface that MCP tools and the CLI both call into.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

from fts_mem.distiller import Distiller, DistilledFact
from fts_mem.memory.storage import Storage


@dataclass
class RecallResult:
    """One hit from a recall operation."""

    glyph_id: str
    content: str
    fact_type: str
    region: str
    similarity: float
    magnitude: float
    access_count: int
    created_at: float
    last_accessed: float


class FTSMemory:
    """Unified FTS memory interface.

    - **remember**  : store a fact via SQLite; optionally uses an
      LLM-powered distiller to break raw text into multiple structured facts.
    - **recall**    : FTS5 full-text search with hybrid BM25 ranking
      (text relevance + Hebbian magnitude boost + temporal recency).
    - **forget**    : delete a specific glyph
    - **decay**     : exponential temporal forgetting curve
    - **stats**     : dimension / region / glyph counts

    Retrieval uses SQLite FTS5 full-text search instead of hypervector
    cosine similarity.  This provides much better recall quality at scale
    (hundreds to thousands of facts) while keeping the same API surface.
    """

    def __init__(self, dimensions=0, db_path=None, distiller: Distiller | None = None):
        self.storage = Storage(db_path or ".fts_mem.db", dimensions)
        self.dimensions = dimensions
        self._distiller = distiller

    def _get_distiller(self) -> Distiller:
        if self._distiller is None:
            self._distiller = Distiller()
        return self._distiller

    # ── remember ──────────────────────────────────────

    def remember(
        self, content, fact_type="default", region="default", use_distiller=False
    ):
        """Store *content* as a fact.

        If *use_distiller* is ``True``, an LLM-powered distiller breaks the
        text into distinct facts; each is stored individually. Returns a list
        of :class:`RecallResult` (one per non-duplicate fact).  Without
        distillation, returns a single-element list for backward compatibility.
        """
        if use_distiller:
            return self._remember_distilled(content, fact_type, region)
        r = self._store_fact(
            content=content, fact_type=fact_type, region=region
        )
        return [r] if r is not None else []

    def _remember_distilled(
        self, text: str, fact_type: str, region: str
    ) -> list[RecallResult]:
        distiller = self._get_distiller()
        if distiller.enabled:
            raw_facts = distiller.distill(text)
        else:
            raw_facts = [DistilledFact(content=text, fact_type=fact_type)]

        results: list[RecallResult] = []
        for df in raw_facts:
            r = self._store_fact(
                content=df.content,
                fact_type=df.fact_type,
                region=region,
            )
            if r is not None:
                results.append(r)
        return results

    def _store_fact(
        self, content: str, fact_type: str, region: str
    ) -> RecallResult | None:
        gid = hashlib.sha256(
            f"{region}:{fact_type}:{content}".encode()
        ).hexdigest()[:16]

        if self.storage.fact_exists(gid):
            return None

        # Store text directly — no vector encoding needed with FTS5
        self.storage.store_fact(gid, region, fact_type, content)
        self.storage.set_glyph(gid)
        return RecallResult(
            glyph_id=gid,
            content=content,
            fact_type=fact_type,
            region=region,
            similarity=1.0,
            magnitude=1.0,
            access_count=0,
            created_at=time.time(),
            last_accessed=time.time(),
        )

    # ── recall ──────────────────────────────────────

    def recall(self, query, top_k=3, region="default", threshold=0.05):
        """Find stored facts most similar to *query*.

        Uses FTS5 full-text search with hybrid scoring:
        BM25 text relevance + Hebbian magnitude boost + recency bonus.

        If region-scoped search returns no results, falls back to
        searching all regions.
        """
        # First try region-scoped search
        hits = self.storage.recall_facts(query, region=region, top_k=top_k * 10)

        # If no hits in the specified region, search all regions
        if not hits:
            hits = self.storage.recall_facts(query, region=None, top_k=top_k * 10)

        # Convert storage dicts to RecallResult objects
        results: list[RecallResult] = []
        for h in hits:
            # Normalize score to [0, 1] range for backward compatibility
            # with the old similarity field
            sim = min(1.0, max(0.0, h["score"] / (h["score"] + 5.0)))
            if sim >= threshold:
                results.append(
                    RecallResult(
                        glyph_id=h["glyph_id"],
                        content=h["content"],
                        fact_type=h["fact_type"],
                        region=h["region"],
                        similarity=round(sim, 4),
                        magnitude=h["magnitude"],
                        access_count=h["access_count"],
                        created_at=h["created_at"],
                        last_accessed=h["last_accessed"],
                    )
                )

        results.sort(key=lambda r: (-r.similarity, -r.last_accessed))
        return results[:top_k]

    # ── forget / decay ──────────────────────────────

    def forget(self, gid):
        return self.storage.forget(gid)

    def decay(self, threshold=0.15):
        import math as _m

        now = time.time()
        for f in self.storage.list_all_facts():
            hours_since = (now - f["last_accessed"]) / 3600
            new_mag = f["magnitude"] * _m.exp(-0.05 * hours_since / 24)
            if new_mag < threshold:
                self.forget(f["glyph_id"])
            elif new_mag != f["magnitude"]:
                self.storage.set_glyph_magnitude(
                    f["glyph_id"], round(new_mag, 4)
                )

    def list_facts(self, region=None, max_items=50):
        facts = self.storage.list_all_facts()
        if region:
            facts = [f for f in facts if f["region"] == region]
        return facts[:max_items]

    def stats(self) -> dict:
        return self.storage.get_stats()

    # ── cleanup ─────────────────────────────────────

    def close(self):
        """Close the underlying storage."""
        self.storage.close()

    def __del__(self):
        try:
            self.close()
        except AttributeError:
            pass
